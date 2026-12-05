"""Değerlendirme aracı (D): gerçek fotoğraflarla burun doğruluğu; yalnız SAYISAL özet yazar.

Gizlilik (planın 3. altın kuralı): fotoğraflar, ekran görüntüleri ve modeller hiçbir buluta, AI
asistanına ve repoya girmez. Bu araç yalnız toplu skaler değer yazar (mm, derece, sayım, süre,
atlanma nedeni); nokta, beta, köşe ya da kontur dizisi basmaz, kaydetmez. Paylaşılacak olan yalnız
bu sayısal çıktıdır.

Yöntem (docs/A-geometri.md "Adil karşılaştırma"):
1. Hakem: akışa HİÇ girmeyen bir profil fotoğrafı (oturtmaya da girmez).
   - Dosya adında "hakem" geçen fotoğraf hakemdir.
   - Yoksa her ±90 fotoğrafı sırayla hakem olur, öbürleri girdidir ("tek profille" katlar).
   - Hiç profil yoksa skor sütunları boş kalır; Tablo 1 ve kapı sütunları yine yazılır.
2. Hakem kamerası BURUN_NOSE=0 modeliyle (oturtmanın kendisi) bir kez bulunur ve tüm ayarlarda
   sabit kalır (nose.py gibi küçült → silhouette.observe → fit_profile_camera, öncül (90, 10)).
   Her model için yeniden hizalamak yanıltıcı: ICP başka bir yerel çözüme düşüyor.
3. Her ayarın köşeleri bu kamerayla izdüşürülür, fotoğrafla AYNI yoldan (maske → satır başına en
   öndeki piksel) kontur çıkarılır. Burun bandında (fotoğraftaki kök → uç, uçtan %10 aşağı) satır
   satır yatay fark: ortalama |fark|, %95, işaretli ortalama (+ = fotoğraf daha önde). Bant satırları
   yalnız fotoğraftan gelir; ayarlar arasında değişmez.
4. Kemer: burun sırtının kök–uç kirişinden en büyük işaretli sapması (+ = dışbükey/kemer). Uç ve kök
   fotoğrafta silhouette.image_nose_points ile bulunur (kök pencere kenarına düşerse çentiğin dibi);
   model aynı satırlar arasında ölçülür. Ayrıca bant 'biçim': satırlara düz çizgi çıkarılınca |fark|
   (hakem kamerasının kayma/eğim hatasından bağımsız; sentetikte asıl ayırt eden sütun).
5. Hakemin burun dışı hatası (fit_profile_camera'nın rms'i, mm) > 2,5 mm ise kat "güvenilmez".
NOT: refine_nose raporundaki profile_mm_before/after ayarlar arasında karşılaştırılamaz (kullanılan
görünümlere göre değişir); burada puan olarak kullanılmaz, yalnız bilgi.

Tarama kipi: klasörde tarama/scan.obj + tarama/lmk.pp varsa (NoW doğrulama biçimi) profil hakemi yerine
gerçek 3B taramayla karşılaştırılır (eval_tarama.py; Tablo 2T).

Kullanım (repo kökünden; veri ekibin makinesinde kalır):
  backend/.venv/Scripts/python.exe backend/tools/eval_faces.py data/kisi1 data/kisi2
  ... --kamera-siniri        MAX_CAM_MM 2,0 ve 3,0 ayarlarını da ekle
  ... --tam                  tüm fotoğrafları runner.run ile de çalıştır (Tablo 3: süre)
  ... --debug                hakem bindirmesi workspace/debug/eval/ altına (yalnız insan gözü için)
Çıktı: stdout + workspace/eval/<zaman>/ (sonuc.json, tablo1.csv, tablo2.csv, tablo3.csv; gitignore'da).
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import shutil
import sys
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
from pipeline import config, io, nose, qc, silhouette  # noqa: E402
from pipeline.context import Context, Geometry, View  # noqa: E402

EVAL_ROOT = ROOT / "workspace" / "eval"
DEBUG_ROOT = ROOT / "workspace" / "debug" / "eval"
REF_PRIOR = (90.0, 10.0)
BAND_TIP_EXT = 0.10    # bant uçtan bu kadar (kök–uç boyunun oranı) aşağı uzar: uç düşüklüğü görünsün
NOSE_SKIP_EXT = 0.60   # burun dışı hata için uçtan bu kadar aşağısı da burun sayılır (kolumella, subnazale)
ENV_KEYS = ("BURUN_NOSE", "BURUN_NOSE_EDGES", "BURUN_NOSE_FREE",
            "BURUN_NOSE_V2", "BURUN_NOSE_CONTOUR", "BURUN_NOSE_EDGE_DP", "BURUN_NOSE_PROFILE_CAM")

# Ayar adı → (ortam anahtarları, MAX_CAM_MM ya da None)
SETTINGS = [
    ("BURUN_NOSE=0", {"BURUN_NOSE": "0"}, None),
    ("varsayılan", {}, None),
    ("BURUN_NOSE_EDGES=0", {"BURUN_NOSE_EDGES": "0"}, None),
    ("BURUN_NOSE_FREE=0", {"BURUN_NOSE_FREE": "0"}, None),
    # Ayberk/Claude: burun ince ayarı v2 (ayrıntı: docs/burun-v2.md)
    ("V2 (hepsi)", {"BURUN_NOSE_V2": "1"}, None),
    ("V2 FREE=0", {"BURUN_NOSE_V2": "1", "BURUN_NOSE_FREE": "0"}, None),
    ("kontur=kenar", {"BURUN_NOSE_CONTOUR": "edge"}, None),
    ("kontur+DP", {"BURUN_NOSE_CONTOUR": "edge", "BURUN_NOSE_EDGE_DP": "1"}, None),
    ("profil kamerası=oturtma", {"BURUN_NOSE_PROFILE_CAM": "fit"}, None),
]
SETTINGS_CAM = [("MAX_CAM_MM=2.0", {}, 2.0), ("MAX_CAM_MM=3.0", {}, 3.0)]


# ------------------------------------------------------------------ girdi hazırlığı (runner ile aynı)

def folder_views(folder: Path) -> list[View]:
    """Klasördeki fotoğraf ve videolar; app.py _save_upload gibi tür dosya adından (yuva yok = otomatik)."""
    out = []
    for p in sorted(folder.iterdir()):
        if not p.is_file():
            continue
        kind = io.file_kind(p.name)
        if kind is None:
            continue
        out.append(View(index=len(out), filename=p.name, path=p, kind=kind))
    return out


def prepare_views(views: list[View]) -> list[View]:
    """runner.run 1) Girdi + 2) Noktalar ve yuvalar adımlarının geometriyle ilgili kısmı.

    runner.py değiştirilmedi; aşağıdaki satırlar şunlara karşılık gelir:
    - görüntü okuma: runner.py `with timer.stage("input")` (io.load_image; açılamayan atlanır)
    - fotoğraf: runner.py `if v.kind == "image": res = qc.analyze_image(...)` bloğu (yaw, noktalar,
      slot_guess, roller: landmarks + texture, ±90 yuvasına silhouette)
    - video: runner.py `elif v.kind == "video":` bloğu (qc.analyze_video keep_images + runner._frame_views)
    - ön fotoğraf yoksa video ön karesine texture rolü (geometriyi etkilemez, tutarlılık için)
    """
    from pipeline import runner

    kept = []
    for v in views:
        if v.kind != "image":
            kept.append(v)
            continue
        try:
            v.image = io.load_image(v.path)
            kept.append(v)
        except Exception as exc:
            v.qc = {"error": f"açılamadı: {type(exc).__name__}"}
    views = kept
    frame_views: list[View] = []
    for v in views:
        if v.kind == "image":
            res = qc.analyze_image(v.image, slot_hint=v.slot)
            face = res.pop("_face", None)
            v.qc = res
            v.qc["f35"] = io.read_f35(v.path)
            v.yaw = res.get("yaw")
            if face is not None:
                v.landmarks, v.transform = face.landmarks, face.transform
                v.pitch, v.roll = face.pitch, face.roll
            if v.slot is None and res.get("slot_guess"):
                v.slot, v.slot_source = res["slot_guess"], "auto"
            v.roles = (["landmarks"] if res.get("face_found") else []) + ["texture"]
            if v.slot in ("right_90", "left_90"):
                v.roles.append("silhouette")
        elif v.kind == "video":
            v.slot, v.slot_source = "video", v.slot_source or "auto"
            try:
                res = qc.analyze_video(v.path, keep_images=True)
                selected = res.pop("selected", [])
                v.qc = res
                v.frames = [{k: val for k, val in e.items() if not k.startswith("_")} for e in selected]
                frame_views.extend(runner._frame_views(v, selected, start=len(views) + len(frame_views)))
            except Exception as exc:
                v.qc = {"error": f"video okunamadı: {type(exc).__name__}"}
    if not any(v.kind == "image" and v.slot == "front" and v.qc.get("face_found") for v in views):
        for fv in frame_views:
            if fv.slot == "front" and "texture" not in fv.roles:
                fv.roles.append("texture")
    views.extend(frame_views)
    return views


# ------------------------------------------------------------------ katlar (hakem seçimi)

@dataclass
class Fold:
    label: str
    referee: View | None
    inputs: list[View]
    note: str = ""


def make_folds(views: list[View]) -> list[Fold]:
    imgs = [v for v in views if v.kind == "image" and v.image is not None]
    named = [v for v in imgs if "hakem" in v.filename.lower()]
    if named:
        # kimlikle karşılaştır: View dataclass'ının == işlemi numpy dizilerinde belirsiz
        return [Fold(f"hakem={r.filename}", r, [v for v in views if all(v is not n for n in named)], "hakem dosyası")
                for r in named]
    profs = [v for v in imgs if str(v.slot or "").endswith("_90")]
    folds = []
    for r in profs:
        rest = [v for v in views if v is not r]
        n_prof = sum(1 for v in rest if "silhouette" in (v.roles or []))
        note = "tek profille" if n_prof == 1 else ("profilsiz girdi" if n_prof == 0 else f"{n_prof} profille")
        folds.append(Fold(f"hakem={r.filename}", r, rest, note))
    if not folds:
        folds.append(Fold("hakem yok", None, list(views), "profil fotoğrafı yok: skor sütunları boş"))
    return folds


# ------------------------------------------------------------------ ayar ortamı

@contextmanager
def setting_env(env: dict, max_cam: float | None):
    """Ayarın ortam anahtarları + nose.MAX_CAM_MM; çıkışta eski hâline döner."""
    old = {k: os.environ.get(k) for k in ENV_KEYS}
    old_cam = nose.MAX_CAM_MM
    try:
        for k in ENV_KEYS:
            os.environ.pop(k, None)
        os.environ.update(env)
        if max_cam is not None:
            nose.MAX_CAM_MM = max_cam
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        nose.MAX_CAM_MM = old_cam


# ------------------------------------------------------------------ hakem ve puan

@dataclass
class Referee:
    obs: silhouette.ProfileObs | None = None
    cam: silhouette.ProfileCamera | None = None
    rgb_small: np.ndarray | None = None
    rows: tuple[float, float] | None = None       # burun bandı satırları (fotoğraftan)
    nose_skip: tuple[float, float] | None = None  # burun dışı hata için atlanan satırlar
    cam_mm: float | None = None
    yaw: float | None = None
    pitch: float | None = None
    reason: str | None = None                     # kullanılamıyorsa neden
    tip: np.ndarray | None = None                 # fotoğrafta uç ve kök (yalnız bellekte)
    nas: np.ndarray | None = None
    photo: dict = field(default_factory=dict)     # fotoğraf kemeri vb.


def _small(img: np.ndarray) -> np.ndarray:
    """nose.py profil döngüsündeki küçültme (PROFILE_MAX_SIDE)."""
    k = nose.PROFILE_MAX_SIDE / max(img.shape[:2])
    if k < 1:
        import cv2

        img = cv2.resize(img, (round(img.shape[1] * k), round(img.shape[0] * k)), interpolation=cv2.INTER_AREA)
    return img


def observe_referee(view: View) -> Referee:
    ref = Referee()
    try:
        ref.rgb_small = _small(view.image)
        obs = silhouette.observe("hakem", ref.rgb_small)
        fr = (obs.contour[:, 1] >= obs.face_rows[0]) & (obs.contour[:, 1] <= obs.face_rows[1])
        border = float(obs.border[fr].mean()) if fr.any() else 1.0
        if border > nose.MAX_BORDER:
            ref.reason = f"kadraj dışı (%{100 * border:.0f} kenarda)"
            return ref
        ref.obs = obs
        tip, nas, ref.photo["kok_yedek"] = nose_points(obs)
        ref.tip, ref.nas = tip, nas
        L = tip[1] - nas[1]
        ref.rows = (float(nas[1]), float(tip[1] + BAND_TIP_EXT * L))
        ref.nose_skip = (float(nas[1] - 0.05 * L), float(tip[1] + NOSE_SKIP_EXT * L))
    except Exception as exc:
        ref.reason = f"{type(exc).__name__}: {exc}"
    return ref


def fit_referee_camera(ref: Referee, verts: np.ndarray, faces: np.ndarray, f35: float,
                       prior=REF_PRIOR) -> silhouette.ProfileCamera:
    """nose.py ile aynı çağrı (bantlar, çapalar, f35, öncül)."""
    nose_idx, face_idx, an = nose._static()
    nb, fb = nose._bands(verts, nose_idx, face_idx)
    return silhouette.fit_profile_camera(ref.obs, verts, faces, nb, fb, an["pronasale"], an["nasion"],
                                         float(verts[an["glabella"], 1]), f35=f35, yaw_prior=prior)


def model_contour_img(verts: np.ndarray, faces: np.ndarray, cam, wh, direction) -> np.ndarray:
    """Köşeleri hakem kamerasıyla görüntüye izdüşür (benzerlik dahil), fotoğrafla aynı yoldan kontur."""
    pc = verts @ cam.R.T + cam.t
    p = cam.f * pc[:, :2] / pc[:, 2:3] + np.array([cam.cx, cam.cy])
    s, r2, T = cam.sim
    p = s * p @ r2.T + T
    m = silhouette.render_mask(p, pc[:, 2], faces, wh)
    return silhouette.front_contour(m, direction)


def _row_x(contour: np.ndarray) -> dict[int, float]:
    return {int(y): float(x) for x, y in contour}


def _front_normal(a: np.ndarray, b: np.ndarray, direction: int) -> np.ndarray:
    """a→b doğrusuna dik birim vektör, yüzün baktığı yöne çevrilmiş."""
    u = b - a
    n = np.array([u[1], -u[0]]) / np.linalg.norm(u)
    return -n if n[0] * direction < 0 else n


def nose_points(obs: silhouette.ProfileObs) -> tuple[np.ndarray, np.ndarray, bool]:
    """Fotoğrafta uç ve kök: silhouette.image_nose_points. Kök arama penceresinin üst kenarına düşerse
    (konturda belirgin kök çentiği yok, alın geriye kaçıyor; sentetik FLAME başlarında görüldü) kök =
    o kenar noktası → uç kirişinin en gerisindeki kontur noktası (çentiğin dibi). Döner (uç, kök, yedek_mi)."""
    tip, nas = silhouette.image_nose_points(obs)
    h = obs.face_rows[1] - obs.face_rows[0]
    if nas[1] > tip[1] - 0.35 * h + 2:
        return tip, nas, False
    keep = ~obs.border & (obs.skin if obs.skin is not None else True)
    c = obs.contour[keep]
    seg = c[(c[:, 1] > nas[1]) & (c[:, 1] < tip[1])]
    if len(seg) < 3:
        return tip, nas, False
    return tip, seg[np.argmin((seg - nas) @ _front_normal(nas, tip, obs.direction))], True


def _chord_dev_mm(contour: np.ndarray, tip: np.ndarray, nas: np.ndarray, direction: int, mmpp: float) -> float:
    """Kök–uç kirişinden en büyük işaretli sapma (mm; + = dışbükey/kemer, − = çökük)."""
    seg = contour[(contour[:, 1] > nas[1]) & (contour[:, 1] < tip[1])]
    if len(seg) < 3:
        raise ValueError("burun sırtı çok kısa")
    dev = (seg - nas) @ _front_normal(nas, tip, direction)
    return float(dev[np.argmax(np.abs(dev))] * mmpp)


def photo_hump_mm(obs: silhouette.ProfileObs, tip, nas, mmpp: float) -> float:
    keep = ~obs.border & (obs.skin if obs.skin is not None else True)
    return _chord_dev_mm(obs.contour[keep], tip, nas, obs.direction, mmpp)


def model_hump_mm(contour: np.ndarray, ref: "Referee", mmpp: float) -> float:
    """Modelde kemer: fotoğrafın kök ve uç SATIRLARINDAKİ model kontur noktaları arasındaki kiriş. Böylece
    ikisi aynı satır aralığında ölçülür ve fark yalnız sırtın eğrisinden gelir (modelde ayrı bulucu,
    çentik ile pencere kenarı arasında gidip gelip uç noktalarını kaydırıyordu)."""
    rows = contour[:, 1]

    def at(y):
        k = np.argmin(np.abs(rows - y))
        if abs(rows[k] - y) > 1.5:
            raise ValueError("model konturunda kök/uç satırı yok")
        return contour[k]

    return _chord_dev_mm(contour, at(ref.tip[1]), at(ref.nas[1]), ref.obs.direction, mmpp)


def _detrended(y, v) -> float | None:
    y, v = np.asarray(y, float), np.asarray(v, float)
    if len(v) < 3:
        return None
    A = np.stack([y - y.mean(), np.ones_like(y)], 1)
    r = v - A @ np.linalg.lstsq(A, v, rcond=None)[0]
    return round(float(np.abs(r).mean()), 2)


def score(verts: np.ndarray, faces: np.ndarray, ref: Referee, cam=None) -> dict:
    """Bir köşe kümesinin hakeme karşı puanı (yalnız skaler). cam verilmezse sabit hakem kamerası."""
    cam = cam or ref.cam
    obs = ref.obs
    mc = model_contour_img(verts, faces, cam, obs.wh, obs.direction)
    mrow = _row_x(mc)
    ok = ~obs.border & (obs.skin if obs.skin is not None else True)
    img = obs.contour[ok]
    d = obs.direction
    band, band_y, off = [], [], []
    for x, y in img:
        xm = mrow.get(int(y))
        if xm is None:
            continue
        diff = (x - xm) * d * cam.mm_per_px
        if ref.rows[0] <= y <= ref.rows[1]:
            band.append(diff)
            band_y.append(y)
        elif obs.face_rows[0] <= y <= obs.face_rows[1] and not (ref.nose_skip[0] <= y <= ref.nose_skip[1]):
            off.append(diff)
    band, off = np.asarray(band), np.asarray(off)
    out = {"bant_satir": int(len(band))}
    if len(band):
        out.update(bant_ort=round(float(np.abs(band).mean()), 2), bant_p95=round(float(np.percentile(np.abs(band), 95)), 2),
                   bant_isaretli=round(float(band.mean()), 2),
                   # biçim farkı: satırlara düz çizgi oturtulup çıkarılınca |fark| (hakem kamerasının kayma +
                   # eğim hatasına duyarsız; burnun eğrisini karşılaştırır)
                   bant_bicim=_detrended(band_y, band))
    if len(off):
        out["burun_disi_ort"] = round(float(np.abs(off).mean()), 2)
    try:
        hm = model_hump_mm(mc, ref, cam.mm_per_px)
        out["kemer_model"] = round(hm, 2)
        if ref.photo.get("kemer_foto") is not None:
            out["kemer_fark"] = round(hm - ref.photo["kemer_foto"], 2)
    except Exception as exc:
        out["kemer_hata"] = f"{type(exc).__name__}: {exc}"
    return out


# ------------------------------------------------------------------ bir kişi

def _gate_summary(rep: dict | None) -> dict:
    if rep is None:
        return {"uygulandi": False, "neden": "ince ayar kapalı"}
    profs = rep.get("profiles", [])
    sil = [p for p in profs if p.get("kind") != "kenar"]
    edg = [p for p in profs if p.get("kind") == "kenar"]
    free = rep.get("free") or {}
    return {
        "uygulandi": bool(rep.get("applied")),
        "modlar": bool(rep.get("modes_applied")),
        "serbest": free.get("applied"),
        "neden": rep.get("reason"),
        "serbest_neden": free.get("reason"),
        "profil_kabul": sum(1 for p in sil if "skip" not in p),
        "profil_red": sum(1 for p in sil if "skip" in p),
        "kenar_gorunum": sum(1 for p in edg if "skip" not in p),
        "alpha_norm": rep.get("alpha_norm"),
        "max_disp_mm": rep.get("max_disp_mm"),
        "akis_profil_mm": f"{rep.get('profile_mm_before')}→{rep.get('profile_mm_after')}"
        if rep.get("profile_mm_before") is not None else None,
        "ms": rep.get("ms"),
    }


def evaluate_person(name: str, views: list[View], settings, tmp: Path, extra_rows=None, debug: bool = False) -> dict:
    """Kişinin tüm katları × ayarları. extra_rows(fold_info) → [(etiket, köşeler, kamera|None)] (sentetik kahin)."""
    from pipeline import fit
    from pipeline.flame import get_flame

    faces = get_flame().faces_np
    res = {"kisi": name, "katlar": [], "fotograflar": {}, "sure_ms": {}}
    for v in views:
        q = v.qc or {}
        res["fotograflar"][v.index] = {
            "dosya": v.filename, "tur": v.kind, "yuva": v.slot, "yaw": q.get("yaw"), "pitch": q.get("pitch"),
            "yuz": q.get("face_found"), "roller": ",".join(v.roles or []), "profil": [], "kenar": [],
            "hata": q.get("error")}
    for fold in make_folds(views):
        fr = {"kat": fold.label, "not": fold.note, "satirlar": []}
        res["katlar"].append(fr)
        if not any(v.kind in ("image", "frame") and v.slot == "front" and v.qc.get("face_found") for v in fold.inputs):
            fr["atlandi"] = "girdide yüzü bulunan ön fotoğraf yok (akış burada durur)"
            continue
        ctx = Context(model_id=f"eval-{uuid.uuid4().hex[:8]}", out_dir=tmp / "out", work_dir=tmp / "work")
        ctx.out_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        g = fit.fit_geometry(fold.inputs, ctx)
        fr["fit_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        if g is None:
            fr["atlandi"] = f"oturtma yok: {ctx.debug.get('fit')}"
            continue
        g.glb_path = None   # refine_nose GLB'yi yeniden yazmasın
        verts0 = np.asarray(g.vertices, np.float64)
        f35 = float(g.metrics.get("fit", {}).get("f35") or 26.0)

        ref = None
        if fold.referee is not None:
            ref = observe_referee(fold.referee)
            if ref.obs is not None:
                try:
                    t1 = time.perf_counter()
                    ref.cam = fit_referee_camera(ref, verts0, faces, f35)
                    fr["hakem_ms"] = round((time.perf_counter() - t1) * 1000, 1)
                    ref.cam_mm = round(ref.cam.rms_px * ref.cam.mm_per_px, 2)
                    ref.yaw, ref.pitch = ref.cam.yaw, ref.cam.pitch
                except Exception as exc:
                    ref.reason = f"hakem kamerası: {type(exc).__name__}: {exc}"
                    ref.cam = None
            if ref.cam is not None:
                try:
                    ref.photo["kemer_foto"] = round(photo_hump_mm(ref.obs, ref.tip, ref.nas, ref.cam.mm_per_px), 2)
                except Exception as exc:
                    ref.reason = f"fotoğraf kemeri: {type(exc).__name__}: {exc}"
            fr["hakem"] = {"dosya": fold.referee.filename, "cam_mm": ref.cam_mm, "yaw": ref.yaw, "pitch": ref.pitch,
                           "guvenilir": None if ref.cam_mm is None else ref.cam_mm <= nose.MAX_CAM_MM,
                           "neden": ref.reason, "kemer_foto": ref.photo.get("kemer_foto"), "kok_yedek": ref.photo.get("kok_yedek"),
                           "bant_px": None if ref.rows is None else round(ref.rows[1] - ref.rows[0], 1)}
            res["fotograflar"][fold.referee.index]["profil"].append(
                f"{fold.label}: hakem " + (f"{ref.cam_mm} mm" if ref.cam_mm is not None else f"({ref.reason})"))
        usable = ref is not None and ref.cam is not None

        variants = {}
        for sname, env, mc in settings:
            with setting_env(env, mc):
                gg = copy.deepcopy(g)
                t1 = time.perf_counter()
                gg = nose.refine_nose(gg, fold.inputs, ctx)
                ms = round((time.perf_counter() - t1) * 1000, 1)
            rep = gg.metrics.get("nose")
            row = {"ayar": sname, **_gate_summary(rep), "refine_ms": ms}
            vv = np.asarray(gg.vertices, np.float64)
            variants[sname] = vv
            if usable:
                row.update(score(vv, faces, ref))
            fr["satirlar"].append(row)
            if sname == "varsayılan" and rep:
                by_vid = {f"{v.slot or 'view'}#{v.index}": v.index for v in fold.inputs}
                for p in rep.get("profiles", []):
                    i = by_vid.get(p.get("view"))
                    if i is None or i not in res["fotograflar"]:
                        continue
                    if p.get("kind") == "kenar":
                        res["fotograflar"][i]["kenar"].append(p.get("points") if "skip" not in p else f"hata: {p['skip']}")
                    else:
                        res["fotograflar"][i]["profil"].append(
                            f"{fold.label}: " + (f"red ({p['skip']})" if "skip" in p else f"kabul {p.get('cam_mm')} mm"))
        if usable and extra_rows is not None:
            for label, vv, cam in extra_rows({"fit_verts": verts0, "referee": ref, "fold": fold, "f35": f35,
                                              "faces": faces}):
                row = {"ayar": label, "kahin": True}
                try:
                    row.update(score(vv, faces, ref, cam))
                    if cam is not None:
                        row["kamera_mm"] = round(cam.rms_px * cam.mm_per_px, 2)
                except Exception as exc:
                    row["neden"] = f"{type(exc).__name__}: {exc}"
                fr["satirlar"].append(row)
        if debug and usable:
            write_overlay(name, fold, ref, variants, faces)
        shutil.rmtree(tmp / "out", ignore_errors=True)
    return res


def write_overlay(name: str, fold: Fold, ref: Referee, variants: dict, faces) -> None:
    """Yalnız --debug: hakem görüntüsü + fotoğraf konturu (kırmızı) + ayar konturları. İnsan gözü için."""
    import cv2

    DEBUG_ROOT.mkdir(parents=True, exist_ok=True)
    vis = ref.rgb_small[..., ::-1].copy()
    for x, y in ref.obs.contour.astype(int):
        cv2.circle(vis, (x, y), 1, (0, 0, 255), -1)
    cols = [(255, 120, 0), (0, 200, 0), (255, 0, 255), (0, 200, 200), (128, 128, 0), (0, 128, 255)]
    for (sname, vv), col in zip(variants.items(), cols):
        for x, y in model_contour_img(vv, faces, ref.cam, ref.obs.wh, ref.obs.direction).astype(int):
            cv2.circle(vis, (x, y), 1, col, -1)
        cv2.putText(vis, sname, (10, 30 + 30 * cols.index(col)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2)
    for yy in ref.rows:
        cv2.line(vis, (0, int(yy)), (vis.shape[1] - 1, int(yy)), (0, 0, 0), 1)
    safe = "".join(ch if ch.isalnum() else "_" for ch in f"{name}_{fold.label}")[:80]
    cv2.imwrite(str(DEBUG_ROOT / f"{safe}.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 92])


# ------------------------------------------------------------------ --tam: runner.run süresi

def run_full(name: str, folder: Path, tmp: Path) -> dict:
    """app.py /api/reconstruct gibi: dosyalar work_dir'e NN.ext kopyalanır, yuva otomatik, runner.run."""
    from pipeline import runner

    ctx = Context(model_id=f"eval-{uuid.uuid4().hex[:8]}", out_dir=tmp / "tam_out", work_dir=tmp / "tam_work")
    out = {"kisi": name}
    try:
        ctx.work_dir.mkdir(parents=True, exist_ok=True)
        ctx.out_dir.mkdir(parents=True, exist_ok=True)
        views = []
        for v in folder_views(folder):
            dst = ctx.work_dir / f"{len(views):02d}{v.path.suffix.lower()}"
            shutil.copyfile(v.path, dst)
            views.append(View(index=len(views), filename=v.filename, path=dst, kind=v.kind))
        out["dosya"] = len(views)
        t0 = time.perf_counter()
        try:
            r = runner.run(views, ctx)
            out.update(stage_times_ms=r.get("stage_times_ms"), total_ms=r.get("total_ms"),
                       geometry_source=r.get("geometry_source"), textured=r.get("textured"),
                       uyari=len(r.get("warnings") or []))
            nm = (r.get("metrics") or {}).get("nose") or {}
            out["burun_uygulandi"] = nm.get("applied")
        except runner.BlockingError as exc:
            out["engel"] = str(exc)
        out["duvar_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        out["5dk_icinde"] = out["duvar_ms"] <= 300_000
    finally:
        shutil.rmtree(ctx.work_dir, ignore_errors=True)
        shutil.rmtree(ctx.out_dir, ignore_errors=True)
    return out


# ------------------------------------------------------------------ tablolar

def _f(x, w=6):
    if x is None:
        return "—".rjust(w)
    if isinstance(x, bool):
        return ("evet" if x else "hayır").rjust(w)
    if isinstance(x, float):
        return f"{x:.2f}".rjust(w)
    return str(x).rjust(w)


def table1_rows(results: list[dict]) -> list[dict]:
    rows = []
    for r in results:
        for i, p in r["fotograflar"].items():
            rows.append({"kisi": r["kisi"], "dosya": p["dosya"], "tur": p["tur"], "yuva": p["yuva"], "yaw": p["yaw"],
                         "pitch": p["pitch"], "yuz": p["yuz"], "roller": p["roller"],
                         "profil": " | ".join(p["profil"]) or None,
                         "kenar_nokta": ",".join(str(k) for k in p["kenar"]) or None, "hata": p.get("hata")})
    return rows


T2_COLS = ["kisi", "kat", "not", "ayar", "bant_ort", "bant_p95", "bant_isaretli", "bant_bicim", "kemer_model", "kemer_fark",
           "hakem_cam_mm", "guvenilir", "burun_disi_ort", "uygulandi", "modlar", "serbest", "profil_kabul",
           "profil_red", "kenar_gorunum", "neden", "serbest_neden", "akis_profil_mm", "refine_ms"]


def table2_rows(results: list[dict]) -> list[dict]:
    rows = []
    for r in results:
        for k in r["katlar"]:
            h = k.get("hakem") or {}
            if k.get("atlandi"):
                rows.append({"kisi": r["kisi"], "kat": k["kat"], "not": k["not"], "neden": k["atlandi"]})
                continue
            for s in k["satirlar"]:
                rows.append({"kisi": r["kisi"], "kat": k["kat"], "not": k["not"], "hakem_cam_mm": h.get("cam_mm"),
                             "guvenilir": h.get("guvenilir"), "kemer_foto": h.get("kemer_foto"), **s})
    return rows


def print_tables(results: list[dict], full: list[dict]) -> None:
    print("\n=== Tablo 1: her fotoğraf ===")
    print(f"{'kişi':10} {'dosya':28} {'tür':5} {'yuva':9} {'yaw':>6} {'pitch':>6} {'yüz':>5}  {'roller':28} profil / kenar")
    for r in table1_rows(results):
        extra = r["profil"] or ""
        if r["kenar_nokta"]:
            extra += f" kenar={r['kenar_nokta']}"
        if r["hata"]:
            extra += f" HATA {r['hata']}"
        print(f"{r['kisi'][:10]:10} {r['dosya'][:28]:28} {r['tur'][:5]:5} {str(r['yuva'])[:9]:9} {_f(r['yaw'])} "
              f"{_f(r['pitch'])} {_f(r['yuz'], 5)}  {r['roller'][:28]:28} {extra}")

    print("\n=== Tablo 2: kişi × ayar (mm; hakem kamerası sabit, BURUN_NOSE=0 modeliyle bulundu) ===")
    for r in results:
        for k in r["katlar"]:
            h = k.get("hakem") or {}
            print(f"\n[{r['kisi']}] {k['kat']} ({k['not']})")
            if k.get("atlandi"):
                print(f"  atlandı: {k['atlandi']}")
                continue
            if h:
                g = "" if h.get("guvenilir") in (None, True) else "  ** GÜVENİLMEZ (> %.1f mm) **" % nose.MAX_CAM_MM
                print(f"  hakem: burun dışı hata {_f(h.get('cam_mm'), 0)} mm, yaw {_f(h.get('yaw'), 0)}°, "
                      f"pitch {_f(h.get('pitch'), 0)}°, fotoğraf kemeri {_f(h.get('kemer_foto'), 0)} mm, "
                      f"bant {_f(h.get('bant_px'), 0)} px" + (" (kök: yedek bulucu)" if h.get("kok_yedek") else "") + g + (f", neden: {h['neden']}" if h.get("neden") else ""))
            print(f"  {'ayar':34} {'|fark|':>6} {'%95':>6} {'işaret':>6} {'biçim':>6} {'kemer':>6} {'k.fark':>6} {'dışı':>6} "
                  f"{'uyg.':>5} {'mod':>5} {'serb':>5} {'p+/-':>5} {'kenar':>5} {'ms':>7}  neden")
            for s in k["satirlar"]:
                why = "; ".join(x for x in (s.get("neden"), s.get("serbest_neden"),
                                            s.get("kemer_hata") and f"kemer: {s['kemer_hata']}") if x)
                pr = f"{s.get('profil_kabul', '')}/{s.get('profil_red', '')}" if "profil_kabul" in s else "—"
                print(f"  {s['ayar'][:34]:34} {_f(s.get('bant_ort'))} {_f(s.get('bant_p95'))} {_f(s.get('bant_isaretli'))} {_f(s.get('bant_bicim'))} "
                      f"{_f(s.get('kemer_model'))} {_f(s.get('kemer_fark'))} {_f(s.get('burun_disi_ort'))} "
                      f"{_f(s.get('uygulandi'), 5)} {_f(s.get('modlar'), 5)} {_f(s.get('serbest'), 5)} {pr:>5} "
                      f"{_f(s.get('kenar_gorunum'), 5)} {_f(s.get('refine_ms'), 7)}  {why}")

    import eval_tarama

    eval_tarama.print_table(results)

    print("\n=== Tablo 3: süre ===")
    for r in results:
        T = r.get("tarama") or {}
        if T.get("satirlar"):
            ms = [s.get("refine_ms") for s in T["satirlar"] if s.get("refine_ms") is not None]
            print(f"  [{r['kisi']}] tarama: oturtma {_f(T.get('fit_ms'), 0)} ms, hizalama {_f(T.get('hiza_ms'), 0)} ms, "
                  f"refine_nose ayar başına {', '.join(f'{m:.0f}' for m in ms)} ms")
        for k in r["katlar"]:
            ms = [s.get("refine_ms") for s in k["satirlar"] if s.get("refine_ms") is not None]
            print(f"  [{r['kisi']}] {k['kat']}: oturtma {_f(k.get('fit_ms'), 0)} ms, hakem kamerası "
                  f"{_f(k.get('hakem_ms'), 0)} ms, refine_nose ayar başına {', '.join(f'{m:.0f}' for m in ms)} ms")
    if not full:
        print("  (runner.run süresi için --tam)")
    for f in full:
        if f.get("engel"):
            print(f"  [{f['kisi']}] runner.run ENGEL: {f['engel']} (duvar {f['duvar_ms']:.0f} ms)")
            continue
        st = ", ".join(f"{k} {v:.0f}" for k, v in (f.get("stage_times_ms") or {}).items())
        print(f"  [{f['kisi']}] runner.run {f['dosya']} dosya: toplam {f.get('total_ms', 0):.0f} ms "
              f"({'5 dk içinde' if f['5dk_icinde'] else '5 DAKİKAYI AŞIYOR'}); aşamalar ms: {st}; "
              f"geometri {f.get('geometry_source')}, dokulu {f.get('textured')}, burun uygulandı {f.get('burun_uygulandi')}")


def write_outputs(results: list[dict], full: list[dict], extra: dict | None = None) -> Path:
    d = EVAL_ROOT / datetime.now().strftime("%Y%m%d-%H%M%S")
    d.mkdir(parents=True, exist_ok=True)
    (d / "sonuc.json").write_text(json.dumps({"kisiler": results, "tam": full, **(extra or {})}, ensure_ascii=False,
                                             indent=1, default=str), encoding="utf-8")

    def wcsv(name, rows, cols=None):
        cols = cols or sorted({k for r in rows for k in r})
        with open(d / name, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)

    wcsv("tablo1.csv", table1_rows(results), ["kisi", "dosya", "tur", "yuva", "yaw", "pitch", "yuz", "roller",
                                              "profil", "kenar_nokta", "hata"])
    wcsv("tablo2.csv", table2_rows(results), T2_COLS + ["kemer_foto", "kahin", "kamera_mm", "alpha_norm", "max_disp_mm"])
    import eval_tarama

    tt = eval_tarama.table_rows(results)
    if tt:
        wcsv("tablo2t.csv", tt, eval_tarama.TT_COLS + ["burun_nokta", "sirt_ort", "kahin", "alpha_norm", "max_disp_mm"])
    t3 = [{"kisi": f["kisi"], "dosya": f.get("dosya"), "total_ms": f.get("total_ms"), "duvar_ms": f.get("duvar_ms"),
           "engel": f.get("engel"), **{f"ms_{k}": v for k, v in (f.get("stage_times_ms") or {}).items()}} for f in full]
    if t3:
        wcsv("tablo3.csv", t3)
    return d


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Gerçek fotoğraflarla burun doğruluğu (yalnız sayı).")
    ap.add_argument("klasorler", nargs="+", help="kişi klasörleri, ör. data/kisi1 data/kisi2")
    ap.add_argument("--kamera-siniri", action="store_true", help="MAX_CAM_MM 2,0 ve 3,0 ayarlarını da ekle")
    ap.add_argument("--tam", action="store_true", help="runner.run ile uçtan uca süre (Tablo 3)")
    ap.add_argument("--debug", action="store_true", help="bindirmeler workspace/debug/eval/ (yalnız insan gözü)")
    args = ap.parse_args()
    settings = SETTINGS + (SETTINGS_CAM if args.kamera_siniri else [])
    tmp = EVAL_ROOT / f"_tmp-{uuid.uuid4().hex[:8]}"
    results, full = [], []
    try:
        import glob

        # PowerShell/cmd joker karakteri açmaz: "data/now/*" burada açılır
        folders = [q for a in args.klasorler for q in (sorted(glob.glob(a)) or [a]) if Path(q).is_dir()]
        for f in folders:
            folder = Path(f)
            name = folder.name
            print(f"[{name}] hazırlanıyor…", flush=True)
            views = prepare_views(folder_views(folder))
            scan_dir = folder / "tarama"
            if (scan_dir / "scan.obj").exists() and (scan_dir / "lmk.pp").exists():
                import eval_tarama  # gerçek tarama: profil hakemine gerek yok

                results.append(eval_tarama.evaluate_scan(name, views, scan_dir, settings, tmp))
            else:
                results.append(evaluate_person(name, views, settings, tmp, debug=args.debug))
            for v in views:
                v.image = None
            if args.tam:
                print(f"[{name}] runner.run…", flush=True)
                full.append(run_full(name, folder, tmp))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print_tables(results, full)
    d = write_outputs(results, full)
    print(f"\nsayısal çıktı: {d.relative_to(ROOT)}  (yalnız sayılar; paylaşılabilir)")


if __name__ == "__main__":
    main()
