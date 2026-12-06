"""/api/reconstruct akışı: girdi → noktalar → geometri (A) → doku (B) → dışa aktarma.

Her aşama süre ölçer ve hata yakalar; hata olursa kullanıcıya Türkçe uyarı eklenir ve
bir sonraki aşama geri düşüşle devam eder. Tek engelleyici durum: ön fotoğrafta yüz yok.
"""
from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path
import time
import traceback
from contextlib import contextmanager
from datetime import datetime, timezone

import json

# A/B modülleri (texture, export) ağır bağımlılık getirir (open3d, trimesh); aşama içinde
# geç içe aktarılır ki eksik paket sunucuyu düşürmesin, yalnız o aşama geri düşsün.
from . import config, fallback, fit, io, landmarks, nose, pose, qc
from .context import Context, Geometry, View

log = logging.getLogger("burun.runner")


class BlockingError(Exception):
    """Kullanıcının düzeltmesi gereken durum (HTTP 422)."""


class StageTimer:
    def __init__(self, ctx: Context):
        self.ctx = ctx
        self.times: dict[str, float] = {}
        self.failed: list[str] = []

    @contextmanager
    def stage(self, name: str, user_message: str | None = None):
        """Süre ölçer; BlockingError dışındaki hataları yutar ve uyarı ekler."""
        t0 = time.perf_counter()
        try:
            yield
        except BlockingError:
            raise
        except Exception as exc:
            self.failed.append(name)
            self.ctx.debug.setdefault("errors", {})[name] = f"{type(exc).__name__}: {exc}"
            log.error("aşama %s hata verdi:\n%s", name, traceback.format_exc())
            if user_message:
                self.ctx.warnings.append(qc.warn(f"stage_{name}", user_message))
        finally:
            self.times[name] = round((time.perf_counter() - t0) * 1000.0, 1)


def _frame_views(video: View, selected: list[dict], start: int) -> list[View]:
    """analyze_video(keep_images=True) seçimlerinden "frame" View'ları üretir."""
    out: list[View] = []
    for k, e in enumerate(selected):
        img = e.get("_image")
        if img is None:
            continue
        face = e.get("_face")
        yaw = e.get("yaw")
        fv = View(index=start + k, filename=f"{video.filename} @ {e['t']:.1f} sn", path=video.path,
                  kind="frame", image=img, yaw=yaw, parent_index=video.index, frame_t=e["t"],
                  slot_source="video")
        fv.qc = {"face_found": face is not None, "yaw": yaw, "width": int(img.shape[1]),
                 "height": int(img.shape[0]), "sharpness": e.get("sharpness"), "warnings": []}
        if face is not None:
            fv.landmarks, fv.transform, fv.pitch, fv.roll = face.landmarks, face.transform, face.pitch, face.roll
            fv.slot = qc.slot_from_yaw(yaw)[0]
            fv.roles.append("landmarks")
            if abs(yaw) >= config.YAW_DIAGONAL_MAX:
                fv.roles.append("silhouette")
            elif abs(yaw) >= config.YAW_FRONT_MAX:
                fv.roles.append("texture")
        else:  # yüzsüz profil adayı: taraf son yaw'dan; Pose varsa onunla doğrula
            side = e["side"]
            try:
                prof = pose.profile_side(img)
            except Exception:
                prof = None
            if prof is not None:
                fv.qc["pose"] = prof
                if prof["is_profile"]:
                    side = prof["side"]
            fv.slot = f"{side}_90"
            fv.roles.append("silhouette")
        out.append(fv)
    return out


def _public_view(v: View) -> dict:
    q = {k: val for k, val in v.qc.items() if not k.startswith("_")}
    d = {
        "index": v.index, "filename": v.filename, "kind": v.kind,
        "slot": v.slot, "slot_label": config.SLOT_LABELS_TR.get(v.slot or "", None),
        "slot_source": v.slot_source, "yaw": q.get("yaw"),
        "width": q.get("width"), "height": q.get("height"),
        "face_found": q.get("face_found"), "warnings": q.get("warnings", []),
        "f35": q.get("f35"),
        "roles": v.roles,
        "pose": q.get("pose"),  # yüzsüz profilde burun/kulak pikselleri ve taraf (A için)
    }
    if v.kind == "video":
        d["frames"] = v.frames
        d["video"] = {k: q.get(k) for k in ("sampled", "with_face", "yaw_min", "yaw_max", "profile_candidates")}
    if v.kind == "frame":
        d["parent_index"], d["t"] = v.parent_index, v.frame_t
    return d


def _template_geometry(geometry: Geometry, ctx: Context) -> Geometry:
    """Fit yoksa doku için assets/flame_base.obj köşelerini (5023) verir; kaynak "template" kalır.

    Yalnız doku/dışa aktarma için: çapalar ve kameralar boş kalır (B kamerayı solvePnP ile bulur).
    """
    from .uv_cache import DEFAULT_BASE_OBJ, load_obj_geometry

    if not DEFAULT_BASE_OBJ.exists():
        return geometry
    verts, faces = load_obj_geometry(DEFAULT_BASE_OBJ)
    if verts.shape != (5023, 3):
        ctx.debug["texture_template"] = f"flame_base.obj beklenmeyen boyut: {verts.shape}"
        return geometry
    geometry.vertices, geometry.faces = verts, faces
    geometry.source = "template"
    ctx.debug["texture_template"] = "fit yok: doku için şablon köşeleri kullanıldı"
    return geometry


def run(views: list[View], ctx: Context) -> dict:
    t_all = time.perf_counter()
    timer = StageTimer(ctx)
    geometry = Geometry()
    export_meta: dict = {}  # B'nin model.json'undaki axes/topology; yeniden yazarken korunur
    tex = None
    try:
        # 1) Girdi ---------------------------------------------------------
        with timer.stage("input", "Bazı dosyalar açılamadı."):
            for v in views:
                if v.kind != "image":
                    continue
                try:
                    v.image = io.load_image(v.path)
                except Exception as exc:
                    ctx.debug.setdefault("unreadable", []).append(v.index)
                    log.warning("dosya %d açılamadı: %s", v.index, exc)
                    ctx.warnings.append(qc.warn(
                        "unreadable", f"“{v.filename}” açılamadı; bu dosya atlandı."))
            views[:] = [v for v in views if v.kind == "video" or v.image is not None]

        # 2) Noktalar ve yuvalar ---------------------------------------------
        with timer.stage("landmarks", "Yüz noktaları bulunamadı; genel şablon kullanılacak."):
            detector = landmarks.available()
            if not detector:
                ctx.warnings.append(qc.warn(
                    "qc_unavailable", "Yüz kontrolü şu an çalışmıyor; fotoğraflar kontrol edilmeden kullanıldı."))
            frame_views: list[View] = []
            # Güvenli mod videoyu kapatır; ama fotoğraf hiç yoksa video tek kaynak, kapatmak
            # "ön fotoğraf bulunamadı" hatasına düşürür. O durumda kareler kullanılır.
            if ctx.safe_mode and not any(v.kind == "image" for v in views):
                ctx.allow_frames = True
                ctx.debug["safe_mode_video"] = "yalnız video: güvenli modda kareler kullanıldı (siluet kapalı)"
            for v in views:
                if v.kind == "image":
                    res = qc.analyze_image(v.image, slot_hint=v.slot)
                    face = res.pop("_face", None)
                    v.qc = res
                    v.qc["f35"] = io.read_f35(v.path)  # EXIF 35 mm odak (B/A kamera tahmini)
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
                    if ctx.safe_mode and not ctx.allow_frames:
                        v.qc = {"skipped": "safe_mode"}
                        continue
                    try:
                        res = qc.analyze_video(v.path, keep_images=True)
                        selected = res.pop("selected", [])
                        v.qc = res
                        v.frames = [{k: val for k, val in e.items() if not k.startswith("_")} for e in selected]
                        frame_views.extend(_frame_views(v, selected, start=len(views) + len(frame_views)))
                    except Exception as exc:
                        log.warning("video %d okunamadı: %s", v.index, exc)
                        ctx.warnings.append(qc.warn(
                            "video_unreadable", f"“{v.filename}” videosu okunamadı; video olmadan devam edildi."))
            # Ön fotoğraf yoksa (yalnız video) videonun ön karesi dokuya da girsin; yoksa yüzün
            # önü yalnız 45° karelerden boyanır. Ön fotoğraf varsa o daha net, kare yalnız noktalar için.
            if not any(v.kind == "image" and v.slot == "front" and v.qc.get("face_found") for v in views):
                for fv in frame_views:
                    if fv.slot == "front" and "texture" not in fv.roles:
                        fv.roles.append("texture")
            views.extend(frame_views)  # seçilen video kareleri A ve B'ye fotoğraf gibi gider
            ctx.debug["video_frames"] = len(frame_views)

            if detector:
                # Ön fotoğraf yoksa videonun yüzlü ön karesi de yeter (yalnız video gelen set için).
                fronts = [v for v in views if v.kind in ("image", "frame") and v.slot == "front" and v.qc.get("face_found")]
                if not fronts:
                    any_face = any(v.qc.get("face_found") for v in views if v.kind in ("image", "frame"))
                    raise BlockingError(
                        "Karşıdan çekilmiş ön fotoğraf bulunamadı. Kameraya tam karşıdan baktığınız bir "
                        "fotoğraf ekleyin ya da ön fotoğrafı elle “Ön” yerine koyun." if any_face else
                        "Ön fotoğrafta yüz bulunamadı. Yüzünüz kameraya dönük, aydınlık ve kadrajın "
                        "büyük kısmında olacak şekilde bir ön fotoğraf ekleyin.")
                seen: dict[str, int] = {}
                for v in views:
                    if v.kind == "image" and v.slot:
                        seen[v.slot] = seen.get(v.slot, 0) + 1
                for slot, n in seen.items():
                    if n > 1:
                        ctx.warnings.append(qc.warn(
                            "slot_duplicate",
                            f"{n} fotoğraf aynı açıda görünüyor ({config.SLOT_LABELS_TR[slot]}). "
                            "Gerekirse yuvaları elle düzeltin."))
                frame_slots = {v.slot for v in views if v.kind == "frame" and v.qc.get("face_found")}
                for slot in ("right_45", "left_45"):
                    if slot not in seen and slot not in frame_slots:
                        ctx.warnings.append(qc.warn(
                            f"missing_{slot}", f"{config.SLOT_LABELS_TR[slot]} fotoğrafı yok; burun derinliği daha az doğru olabilir."))

        # 3) Geometri (A) ----------------------------------------------------
        with timer.stage("geometry", "Kişiye özgü şekil çıkarılamadı; genel kafa şablonu gösteriliyor."):
            g = fit.fit_geometry(views, ctx)
            if g is not None:
                geometry = g
                if not ctx.safe_mode:
                    geometry = nose.refine_nose(geometry, views, ctx)
                try:  # göz düzeltmeleri burundan SONRA: burun aşaması main'deki başın aynısını görür
                    from .fitting import finish_eyes

                    geometry = finish_eyes(geometry)
                except Exception as exc:
                    ctx.debug["eyes"] = f"{type(exc).__name__}: {exc}"

        # 4) Doku (B) --------------------------------------------------------
        with timer.stage("texture", "Doku oluşturulamadı; model dokusuz gösteriliyor."):
            if geometry.vertices is None:
                # Oturtma yok (torch/GPU yok ya da hata): şablon köşeleriyle yine de kişinin
                # fotoğraflarından doku pişir. Şekil genel kalır, doku kişiye özgü olur.
                geometry = _template_geometry(geometry, ctx)
            if geometry.vertices is None:
                ctx.debug["texture"] = "geometri yok (şablon OBJ da yok): doku atlandı"
            else:
                from . import texture  # B
                bake = getattr(texture, "bake_texture", None)
                if bake is None:
                    ctx.debug["texture"] = "texture.bake_texture(views, geometry, ctx) henüz yok"
                else:
                    tex = bake(views, geometry, ctx)
                    if tex is not None and tex.rgb is not None and os.environ.get("BURUN_NOSTRIL", "1") != "0":
                        try:  # burun delikleri: burun altı ten rengine dönmesin (C)
                            from . import nostrils

                            tex.rgb, geometry.metrics["nostrils"] = nostrils.apply(tex.rgb, geometry.vertices)
                        except Exception as exc:
                            ctx.debug["nostrils"] = f"{type(exc).__name__}: {exc}"
                    if tex is not None and tex.rgb is not None and os.environ.get("BURUN_EAR_SMOOTH", "1") != "0":
                        try:  # kulak: kayık fotoğraf ayrıntısı ikinci bir kulak gibi görünmesin (C)
                            from . import ears

                            tex.rgb, geometry.metrics["ears"] = ears.apply(tex.rgb)
                        except Exception as exc:
                            ctx.debug["ears"] = f"{type(exc).__name__}: {exc}"

        # 5) Dışa aktarma ----------------------------------------------------
        exported = None
        with timer.stage("export", "Model dosyası yazılırken sorun oldu; yedek model kullanıldı."):
            if geometry.vertices is not None and tex is not None and tex.rgb is not None:
                from . import export  # B: dokulu GLB + OBJ/MTL/PNG + model.json
                paths = export.export_textured_model(
                    ctx.out_dir, ctx.model_id, geometry.vertices, tex.rgb, cameras=geometry.cameras)
                b_meta = json.loads(Path(paths["json"]).read_text(encoding="utf-8"))
                if geometry.source == "fit":  # şablonun çapaları kişinin ölçüsü değil; boş kalsın
                    geometry.anchors = geometry.anchors or b_meta.get("anchors", {})
                export_meta = {k: b_meta[k] for k in ("axes", "topology") if k in b_meta}
                exported = {"glb": paths["glb"], "source": geometry.source}
            else:
                exported = fallback.export_model(geometry, tex, ctx)
        if exported is None:  # son çare: yer tutucu
            fallback.write_placeholder_glb(ctx.out_dir / "model.glb")
            geometry.source = "placeholder"
    finally:
        for v in views:  # büyük dizileri bırak
            v.image = None

    total_ms = round((time.perf_counter() - t_all) * 1000.0, 1)
    base = f"/outputs/{ctx.model_id}"
    response = {
        "model_id": ctx.model_id,
        "app_version": config.APP_VERSION,
        "model_url": f"{base}/model.glb",
        "model_json_url": f"{base}/model.json",
        "geometry_source": geometry.source,   # fit | template | placeholder
        "textured": bool(tex is not None and (tex.rgb is not None or tex.png_path)),
        "safe_mode": ctx.safe_mode,
        "units": {"file": "m", "ui_length": "mm", "ui_angle": "deg"},
        "stage_times_ms": timer.times,
        "total_ms": total_ms,
        "warnings": ctx.warnings,
        "views": [_public_view(v) for v in views],
        "anchors": geometry.anchors,
        "cameras": geometry.cameras,
        "metrics": geometry.metrics,
        **export_meta,
        "created_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
    }
    try:
        fallback.write_model_json(ctx.out_dir / "model.json", response)
    except Exception:
        log.error("model.json yazılamadı:\n%s", traceback.format_exc())
    return response


def cleanup_work_dir(ctx: Context) -> None:
    """Yüklenen ham dosyaları istek bitince sil (gizlilik)."""
    shutil.rmtree(ctx.work_dir, ignore_errors=True)
