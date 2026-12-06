"""Burun simülasyonu — yerel FastAPI arka ucu (Kişi D).

Çalıştırma (backend/ klasöründe):
    .venv\\Scripts\\python app.py                      # 127.0.0.1:8000 (varsayılan, test günü)
    .venv\\Scripts\\python app.py --host 192.168.x.y   # yalnız geliştirme: takım hotspot IP'si
    .venv\\Scripts\\python -m uvicorn app:app          # aynı şey, 127.0.0.1:8000

Uçlar: GET /api/health, POST /api/check, POST /api/reconstruct, POST /api/purge,
GET /outputs/{id}/model.glb | model.json. frontend/dist varsa "/" adresinden sunulur.
"""
from __future__ import annotations

import argparse
import ipaddress
import json
import logging
import mimetypes
import os
import shutil
import sys
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Body, FastAPI, File, Form, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from pipeline import config, io, landmarks, qc, runner
from pipeline import pose
from pipeline.context import Context, View
from saved_models import SavedModelError, SavedModels

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("burun.app")

mimetypes.add_type("model/gltf-binary", ".glb")
mimetypes.add_type("model/gltf+json", ".gltf")

MAX_UPLOAD_BYTES =int(os.environ.get("BURUN_MAX_UPLOAD_MB", "600")) * 1024 * 1024
_work_lock = threading.Lock()  # reconstruct ve purge aynı anda çalışmasın

for d in (config.OUTPUT_ROOT, config.UPLOAD_ROOT, config.SAVED_ROOT):
    d.mkdir(parents=True, exist_ok=True)

saved = SavedModels(config.SAVED_ROOT)  # kendi kısa kilidi var; _work_lock'u beklemez


# --- Hata biçimi -------------------------------------------------------------

class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str, **extra):
        self.status, self.code, self.message, self.extra = status, code, message, extra


def _err(status: int, code: str, message: str, **extra) -> JSONResponse:
    # Ön yüz (C) mesajı `detail` alanından okur; `error` geriye uyumluluk için.
    return JSONResponse(status_code=status, content={"detail": message, "error": message, "code": code, **extra})


def _texts(warnings: list) -> list[str]:
    """Ön yüz uyarıları düz metin listesi olarak bekler; kodlar `warning_details`'ta kalır."""
    return [w["message"] if isinstance(w, dict) else str(w) for w in warnings or []]


PREVIEW_MAX_SIDE = 1280  # ön yüzün küçük resmi ve fotoğraf karşılaştırması için yeterli


def _preview_data_url(rgb) -> str | None:
    """EXIF'i düzeltilmiş görüntünün JPEG kopyası (data URL). Chrome/Edge HEIC açamadığı için ön yüz bunu kullanır."""
    import base64
    from io import BytesIO

    from PIL import Image

    try:
        small, _ = io.resize_max_side(rgb, PREVIEW_MAX_SIDE)
        buf = BytesIO()
        Image.fromarray(small).save(buf, format="JPEG", quality=82)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        log.warning("önizleme üretilemedi", exc_info=True)
        return None


def _client_shape(d: dict) -> dict:
    """warnings → düz metin; ayrıntı warning_details'a."""
    if "warnings" in d:
        d["warning_details"] = d["warnings"]
        d["warnings"] = _texts(d["warnings"])
    return d


# --- Temizlik ----------------------------------------------------------------

def purge_all(include_saved: bool = False) -> dict:
    """outputs/ ve workspace/uploads/ altındaki HER ŞEYİ siler (klasörlerin kendisi kalır).

    include_saved: yüklü modelleri (workspace/saved/) de siler. Açılış temizliği bunu yapmaz,
    "Verileri sil" (/api/purge) yapar.
    """
    deleted, failed = 0, []
    roots = (config.OUTPUT_ROOT, config.UPLOAD_ROOT) + ((config.SAVED_ROOT,) if include_saved else ())
    for root in roots:
        root = root.resolve()
        # Güvenlik: yalnız beklenen klasörler, repo içinde
        if config.REPO_ROOT.resolve() not in root.parents or root.name not in ("outputs", "uploads", "saved"):
            failed.append(str(root))
            continue
        if not root.exists():
            root.mkdir(parents=True, exist_ok=True)
            continue
        for child in root.iterdir():
            try:
                if child.is_dir() and not child.is_symlink():
                    shutil.rmtree(child)
                else:
                    child.unlink()
                deleted += 1
            except Exception as exc:
                log.warning("silinemedi: %s (%s)", child.name, exc)
                failed.append(child.name)
    return {"deleted": deleted, "failed": failed}


@asynccontextmanager
async def lifespan(app: FastAPI):
    res = purge_all()
    log.info("açılış temizliği: %d öğe silindi, %d başarısız", res["deleted"], len(res["failed"]))
    t0 = time.perf_counter()
    ok = landmarks.available()  # ısınma: modeli şimdi yükle
    log.info("Pose Landmarker %s", "hazır" if pose.available() else "YOK (profil tarafı bulunamaz)")
    log.info("Face Landmarker %s (%.0f ms)", "hazır" if ok else "YOK", (time.perf_counter() - t0) * 1000)
    if not config.TEMPLATE_GLB.exists():
        log.warning("assets/flame_base.glb yok: /api/reconstruct yer tutucu kafa döner")

    def _warmup_texture() -> None:
        try:
            from pipeline import texture
            texture.warmup_texture_models()
            log.info("Doku UV önbelleği ve segmenter ısındı")
        except Exception as exc:
            log.warning("Doku ön-yükleme atlandı: %s", exc)

    threading.Thread(target=_warmup_texture, name="texture-warmup", daemon=True).start()
    yield


app = FastAPI(title="Burun simülasyonu API", version=config.APP_VERSION, lifespan=lifespan)


async def _catch_all(request: Request, call_next):
    """Beklenmeyen hatayı CORS'un İÇİNDE JSON'a çevirir (yoksa 500'de CORS başlığı olmaz)."""
    try:
        return await call_next(request)
    except Exception:
        log.exception("beklenmeyen hata: %s", request.url.path)
        return _err(500, "internal", "Beklenmeyen bir sorun oldu. Lütfen tekrar deneyin.")


# Sıra önemli: önce eklenen içte kalır. _catch_all CORS'un içinde olmalı.
from starlette.middleware.base import BaseHTTPMiddleware  # noqa: E402

app.add_middleware(BaseHTTPMiddleware, dispatch=_catch_all)

# Ön yüz geliştirme sunucusu (Vite :5173) farklı köken: yalnız yerel ve özel ağ adreslerine izin.
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=(
        r"^https?://(localhost|127\.0\.0\.1|\[::1\]|10(\.\d{1,3}){3}|192\.168(\.\d{1,3}){2}"
        r"|172\.(1[6-9]|2\d|3[01])(\.\d{1,3}){2})(:\d+)?$"
    ),
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)


@app.middleware("http")
async def no_cache_outputs(request: Request, call_next):
    response = await call_next(request)
    if request.url.path.startswith(("/outputs/", "/saved/", "/api/")):
        response.headers["Cache-Control"] = "no-store"  # yüz verisi tarayıcı önbelleğinde kalmasın
    return response


@app.exception_handler(ApiError)
async def api_error_handler(request: Request, exc: ApiError):
    return _err(exc.status, exc.code, exc.message, **exc.extra)


@app.exception_handler(Exception)
async def unhandled_handler(request: Request, exc: Exception):
    log.exception("beklenmeyen hata: %s", request.url.path)
    return _err(500, "internal", "Beklenmeyen bir sorun oldu. Lütfen tekrar deneyin.")


# --- Yardımcılar -------------------------------------------------------------

def _save_upload(upload: UploadFile, dst_dir: Path, index: int) -> View:
    """Yüklemeyi diske akıtır. Yol istemci adından KURULMAZ: NN.ext (ext izinli listeden)."""
    name = upload.filename or f"dosya-{index}"
    kind = io.file_kind(name)
    ext = Path(name).suffix.lower()
    if kind is None:
        # Uzantısız/yanlış uzantılı dosya: görüntü olarak açılabiliyorsa kabul et
        ext, kind = ".bin", "unknown"
    dst = dst_dir / f"{index:02d}{ext}"
    size = 0
    with open(dst, "wb") as f:
        while chunk := upload.file.read(1024 * 1024):
            size += len(chunk)
            if size > MAX_UPLOAD_BYTES:
                raise ApiError(400, "too_large", f"“{name}” çok büyük (en çok {MAX_UPLOAD_BYTES // 2**20} MB).")
            f.write(chunk)
    if kind == "unknown":
        try:
            io.load_image(dst)
            kind = "image"
        except Exception:
            raise ApiError(400, "unsupported",
                           f"“{name}” desteklenmeyen bir dosya. Fotoğraf (HEIC, JPG, PNG, WEBP) ya da video (MOV, MP4) yükleyin.")
    return View(index=index, filename=name[:200], path=dst, kind=kind)


def _parse_slots(raw: str | None, n: int) -> list[str | None]:
    """Elle yuvalar. Kabul edilen biçimler:
    - manual_slots (C'nin ön yüzü): JSON nesne {"0": "front", "2": "left_45"} (anahtar = dosya sırası)
    - JSON liste ["front", null, ...] ya da virgüllü metin "front,,left_45"
    """
    if not raw:
        return [None] * n
    try:
        vals = json.loads(raw)
    except ValueError:
        vals = [s.strip() or None for s in raw.split(",")]
    if isinstance(vals, dict):
        try:
            vals = {int(k): v for k, v in vals.items()}
        except (TypeError, ValueError):
            raise ApiError(400, "bad_slot", "Elle yuva bilgisi okunamadı.")
        vals = [vals.get(i) for i in range(n)]
    if not isinstance(vals, list):
        raise ApiError(400, "bad_slot", "Elle yuva bilgisi okunamadı.")
    out: list[str | None] = []
    for i in range(n):
        s = config.normalize_slot(vals[i] if i < len(vals) else None)
        if s is not None and s not in config.SLOTS:
            raise ApiError(400, "bad_slot", f"Bilinmeyen yuva: {s}. Geçerli yuvalar: {', '.join(config.SLOTS)}")
        out.append(s)
    return out


# --- Uçlar -------------------------------------------------------------------

@app.get("/api/health")
def health():
    return {
        "ok": True,
        "app_version": config.APP_VERSION,
        "safe_mode": config.SAFE_MODE,
        "landmarker": landmarks.available(),
        "landmarker_error": landmarks.load_error(),
        "pose": pose.available(),
        "pose_error": pose.load_error(),
        "template_glb": config.TEMPLATE_GLB.exists(),
        "frontend_dist": config.FRONTEND_DIST.is_dir(),
        "slots": [{"id": s, "label": config.SLOT_LABELS_TR[s]} for s in config.SLOTS],
    }


@app.post("/api/check")
def check(file: UploadFile = File(...), slot: str | None = Form(None)):
    """Tek dosya: yuva tahmini, yaw, uyarılar. Dosya iş bitince silinir."""
    slot = config.normalize_slot(slot)
    if slot is not None and slot not in config.SLOTS:
        raise ApiError(400, "bad_slot", f"Bilinmeyen yuva: {slot}")
    t0 = time.perf_counter()
    tmp_dir = config.UPLOAD_ROOT / f"check-{uuid.uuid4().hex}"
    tmp_dir.mkdir(parents=True)
    try:
        view = _save_upload(file, tmp_dir, 0)
        t_save = time.perf_counter()
        if view.kind == "image":
            try:
                rgb = io.load_image(view.path)
            except Exception:
                raise ApiError(400, "unreadable", f"“{view.filename}” açılamadı. Dosya bozuk ya da desteklenmiyor olabilir.")
            t_dec = time.perf_counter()
            res = qc.analyze_image(rgb, slot_hint=slot)
            res.pop("_face", None)
            res["f35"] = io.read_f35(view.path)
            res["preview"] = _preview_data_url(rgb)
            video = None
        else:
            t_dec = time.perf_counter()
            try:
                video = qc.analyze_video(view.path, fps=2.0, max_frames=60)
            except Exception:
                log.exception("video okunamadı")
                raise ApiError(400, "unreadable", f"“{view.filename}” videosu açılamadı.")
            res = {"width": video.pop("width"), "height": video.pop("height"),
                   "face_found": video["with_face"] > 0, "face_count": None,
                   "slot_guess": "video", "yaw": None, "pitch": None, "roll": None,
                   "blocking": False, "error": None, "warnings": video.pop("warnings"), "metrics": {}}
        t_end = time.perf_counter()
        return _client_shape({
            "filename": view.filename,
            "kind": view.kind,
            "slot_hint": slot,
            **res,
            "slot": res.get("slot_guess"),  # C'nin okuduğu ad; slot_guess ile aynı
            "slot_label": config.SLOT_LABELS_TR.get(res.get("slot_guess") or "", None),
            "video": video,
            "timings_ms": {
                "upload": round((t_save - t0) * 1000, 1),
                "decode": round((t_dec - t_save) * 1000, 1),
                "analyze": round((t_end - t_dec) * 1000, 1),
                "total": round((t_end - t0) * 1000, 1),
            },
        })
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@app.post("/api/reconstruct")
def reconstruct(
    files: list[UploadFile] = File(...),
    manual_slots: str | None = Form(None),
    slots: str | None = Form(None),
    safe_mode: bool | None = Form(None),
):
    """Tüm dosyalar (herhangi sırada) → outputs/{id}/model.glb + model.json.

    manual_slots (C): {"dosya sırası": "yuva"}; slots: eski liste biçimi.
    """
    if not files:
        raise ApiError(400, "no_files", "Hiç dosya gelmedi.")
    manual = _parse_slots(manual_slots or slots, len(files))
    model_id = uuid.uuid4().hex
    ctx = Context(
        model_id=model_id,
        out_dir=config.OUTPUT_ROOT / model_id,
        work_dir=config.UPLOAD_ROOT / model_id,
        safe_mode=config.SAFE_MODE if safe_mode is None else bool(safe_mode),
    )
    with _work_lock:
        ctx.work_dir.mkdir(parents=True)
        ctx.out_dir.mkdir(parents=True)
        try:
            t0 = time.perf_counter()
            views = []
            for i, (up, s) in enumerate(zip(files, manual)):
                v = _save_upload(up, ctx.work_dir, i)
                if s:
                    v.slot, v.slot_source = s, "manual"
                views.append(v)
            upload_ms = round((time.perf_counter() - t0) * 1000, 1)
            try:
                result = runner.run(views, ctx)
            except runner.BlockingError as exc:
                shutil.rmtree(ctx.out_dir, ignore_errors=True)
                raise ApiError(400, "no_front_face", str(exc), blocking=True,
                               warnings=_texts(ctx.warnings), warning_details=ctx.warnings)
            ms = {"upload": upload_ms, **result["stage_times_ms"]}
            result["stage_times_ms"] = ms
            # C'nin beklediği: saniye, kendi etiket anahtarlarıyla (check = yükleme + girdi)
            sec = {"check": ms.get("upload", 0) + ms.get("input", 0)}
            for k in ("landmarks", "geometry", "texture", "export"):
                sec[k] = ms.get(k, 0)
            sec["total"] = upload_ms + result["total_ms"]
            result["stage_times"] = {k: round(v / 1000.0, 3) for k, v in sec.items()}
            for v in result["views"]:
                _client_shape(v)
            # Yüklü modeller: kopya hatası modeli bozmaz, yalnız saved=False döner
            result["saved"] = saved.save_from_output(model_id, ctx.out_dir, config.APP_VERSION)
            log.info("model %s: %s, %.0f ms, %d uyarı, kayıt %s", model_id[:8], result["geometry_source"],
                     result["total_ms"], len(result["warnings"]), "var" if result["saved"] else "yok")
            return _client_shape(result)
        except ApiError:
            shutil.rmtree(ctx.out_dir, ignore_errors=True)
            raise
        finally:
            runner.cleanup_work_dir(ctx)


@app.post("/api/purge")
def purge():
    with _work_lock:
        res = purge_all(include_saved=True)
    return {"ok": not res["failed"], **res}


# --- Yüklü modeller ----------------------------------------------------------
# Bu uçlar _work_lock'u kullanmaz: model oluşturulurken otomatik kayıt beklememeli.

THUMB_READ_LIMIT = 300 * 1024 + 1  # sınırın bir bayt fazlası okunur; büyükse depo reddeder


def _saved_call(fn, *args):
    try:
        return fn(*args)
    except SavedModelError as exc:
        raise ApiError(exc.status, exc.code, exc.message)


@app.get("/api/models")
def list_models():
    return {"models": saved.list()}


@app.put("/api/models/{model_id}")
def update_model(model_id: str, payload: dict = Body(...)):
    return _saved_call(saved.update, model_id, payload)


@app.put("/api/models/{model_id}/thumb")
def upload_thumb(model_id: str, file: UploadFile = File(...)):
    _saved_call(saved.set_thumb, model_id, file.file.read(THUMB_READ_LIMIT))
    return {"ok": True}


@app.delete("/api/models/{model_id}")
def delete_model(model_id: str):
    _saved_call(saved.delete, model_id)
    return {"ok": True}


# Üretilen modeller: /outputs/{id}/model.glb. StaticFiles klasör listelemez (html=False).
app.mount("/outputs", StaticFiles(directory=config.OUTPUT_ROOT), name="outputs")
# Yüklü modeller: /saved/{id}/model.glb, model.json, thumb.jpg
app.mount("/saved", StaticFiles(directory=config.SAVED_ROOT), name="saved")

# Ön yüz derlemesi (C): frontend/dist varsa aynı adresten. En sonda olmalı (/ her şeyi yakalar).
if config.FRONTEND_DIST.is_dir():
    app.mount("/", StaticFiles(directory=config.FRONTEND_DIST, html=True), name="frontend")
    log.info("ön yüz sunuluyor: %s", config.FRONTEND_DIST)


# --- Başlatıcı ---------------------------------------------------------------

def validate_host(host: str) -> str:
    """Yalnız loopback ya da özel ağ (hotspot) IP'si. 0.0.0.0, :: ve genel IP reddedilir."""
    if host.strip().lower() == "localhost":
        return "127.0.0.1"
    try:
        ip = ipaddress.ip_address(host.strip())
    except ValueError:
        raise SystemExit(f"Geçersiz adres: {host!r}. Yalnız IP yazın (örn. 127.0.0.1 ya da 192.168.43.10).")
    if ip.is_unspecified:  # 0.0.0.0 / :: — Python bunu 'private' sayar, önce bu kontrol
        raise SystemExit("0.0.0.0 / :: yasak: tüm ağlara açılır (PLAN 13. bölüm). Hotspot IP'nizi yazın.")
    if not (ip.is_loopback or ip.is_private) or ip.is_multicast:
        raise SystemExit(f"{ip} genel bir adres; yalnız 127.0.0.1 ya da hotspot'taki özel IP kullanılabilir.")
    return str(ip)


def main(argv: list[str] | None = None) -> None:
    import uvicorn

    p = argparse.ArgumentParser(description="Burun simülasyonu yerel API")
    p.add_argument("--host", default=os.environ.get("BURUN_HOST", "127.0.0.1"),
                   help="Dinlenecek IP (varsayılan 127.0.0.1; geliştirmede hotspot IP'si). Ortam: BURUN_HOST")
    p.add_argument("--port", type=int, default=int(os.environ.get("BURUN_PORT", "8000")))
    p.add_argument("--safe-mode", action="store_true", default=config.SAFE_MODE,
                   help="Güvenli mod: siluet ve video kapalı. Ortam: BURUN_SAFE_MODE=1")
    a = p.parse_args(argv)
    host = validate_host(a.host)
    config.SAFE_MODE = a.safe_mode
    if host != "127.0.0.1":
        log.warning("Sunucu %s adresinde: YALNIZ geliştirme ve takım hotspot'u için. Test günü 127.0.0.1!", host)
    uvicorn.run(app, host=host, port=a.port)


if __name__ == "__main__":
    main(sys.argv[1:])
