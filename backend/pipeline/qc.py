"""Kalite kontrol ve yuva tahmini (F2).

Mesajlar Türkçe ve teknik olmayan dilde. Tek engelleyici durum: ön fotoğrafta yüz yok.
Diğer her şey uyarıdır; kullanıcı "Yine de devam et" diyebilir.
Eşikler kaba; Faz 2'de ekip fotoğraflarıyla ayarlanacak (TODO).
"""
from __future__ import annotations

import numpy as np

from . import config, landmarks, pose
from .io import extract_video_frames_by_index, iter_video_frames, resize_max_side

# Kaba eşikler (TODO: ekip fotoğraflarıyla ayarla)
MIN_IMAGE_SIDE = 640
MIN_FACE_HEIGHT_FRAC = 0.20
DARK_MEAN = 60
BRIGHT_MEAN = 205
BLUR_LAPLACE_VAR = 60.0
SMILE_MAX = 0.5
JAW_OPEN_MAX = 0.35


def warn(code: str, message: str) -> dict:
    return {"code": code, "message": message}


def slot_from_yaw(yaw: float, pitch: float | None = None) -> tuple[str, dict | None]:
    """Yaw ve isteğe bağlı pitch (derece) → yuva. Alt açı ve ara bölgede uygun atamayı yapar."""
    a = abs(yaw)
    if pitch is not None and pitch >= config.PITCH_BOTTOM_MIN and a <= 22.0:
        return "bottom", None
    side = "right" if yaw > 0 else "left"
    if a < config.YAW_FRONT_MAX:
        return "front", None
    if a < config.YAW_DIAGONAL_MIN:  # 15–25 ara bölge: en yakına ata
        mid = (config.YAW_FRONT_MAX + config.YAW_DIAGONAL_MIN) / 2
        slot = "front" if a < mid else f"{side}_45"
        return slot, warn(
            "angle_between",
            "Baş açısı ön ile çapraz arasında kaldı. Ön fotoğrafta kameraya tam bakın, "
            "çapraz fotoğrafta başınızı biraz daha çevirin.",
        )
    if a <= config.YAW_DIAGONAL_MAX:
        return f"{side}_45", None
    return f"{side}_90", None


def _face_crop(rgb: np.ndarray, face: landmarks.Face) -> np.ndarray:
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = face.bbox
    xa, xb = max(0, int(x0 * w)), min(w, int(np.ceil(x1 * w)))
    ya, yb = max(0, int(y0 * h)), min(h, int(np.ceil(y1 * h)))
    if xb - xa < 8 or yb - ya < 8:
        return rgb
    return rgb[ya:yb, xa:xb]


def _blur_score(crop: np.ndarray) -> float:
    """Laplace varyansı; yüz bölgesi sabit boyuta (256 px yükseklik) ölçeklenerek."""
    import cv2

    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    scale = 256.0 / max(1, gray.shape[0])
    gray = cv2.resize(gray, (max(1, round(gray.shape[1] * scale)), 256), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _finish_without_face(
    out: dict,
    W: list[dict],
    small: np.ndarray,
    small_scale: float,
    slot_hint: str | None,
    prof: dict | None = None,
) -> dict:
    """Yüz noktası yoksa (ya da profil üzerinde uydurulduysa) Pose ile profil tarafını kontrol eder."""
    if prof is None:
        try:
            prof = pose.profile_side(small)
        except Exception as exc:  # pose hatası kontrolü düşürmesin
            out["metrics"]["pose_error"] = f"{type(exc).__name__}: {exc}"
    if prof is not None:
        prof = dict(prof)
        for k in ("nose_px", "ear_px"):  # küçültülmüş görüntüden asıl piksele
            prof[k] = [round(c / small_scale, 1) for c in prof[k]]
        out["pose"] = prof
    if prof is not None and prof["is_profile"]:
        slot = f"{prof['side']}_90"
        out["slot_guess"] = slot
        if slot_hint == "front":
            out["blocking"] = True
            out["error"] = (
                "Bu fotoğraf yandan (profil) çekilmiş görünüyor. “Ön” yerine kameraya tam "
                "karşıdan baktığınız bir fotoğraf koyun."
            )
        elif slot_hint and slot_hint != "video" and slot_hint != slot:
            W.append(warn(
                "slot_mismatch",
                f"Bu fotoğraf “{config.SLOT_LABELS_TR[slot]}” açısına benziyor ama "
                f"“{config.SLOT_LABELS_TR.get(slot_hint, slot_hint)}” yerine kondu. Yer değiştirmek ister misiniz?",
            ))
        return out
    if slot_hint == "front":
        out["blocking"] = True
        out["error"] = (
            "Bu fotoğrafta yüz bulunamadı. Ön fotoğrafta yüzünüz kameraya dönük, "
            "aydınlık ve kadrajın büyük kısmında olmalı. Lütfen yeniden çekin."
        )
    else:
        W.append(warn(
            "no_face",
            "Bu fotoğrafta yüz bulunamadı. Tam yandan (profil) çekimde bu olabilir; "
            "fotoğrafın doğru yuvada olduğundan emin olun.",
        ))
    return out


def analyze_image(rgb: np.ndarray, slot_hint: str | None = None) -> dict:
    """Tek görüntü için yuva tahmini, yaw ve uyarılar.

    `rgb` EXIF döndürmesi uygulanmış tam çözünürlüklü görüntü olmalı.
    """
    h, w = rgb.shape[:2]
    out: dict = {
        "width": int(w),
        "height": int(h),
        "face_found": False,
        "face_count": 0,
        "slot_guess": None,
        "yaw": None,
        "pitch": None,
        "roll": None,
        "blocking": False,
        "error": None,
        "warnings": [],
        "metrics": {},
    }
    W = out["warnings"]

    if max(h, w) < MIN_IMAGE_SIDE:
        W.append(warn("small_image", "Fotoğrafın çözünürlüğü düşük. Mümkünse telefonun ana kamerasıyla yeniden çekin."))

    small, small_scale = resize_max_side(rgb, config.LANDMARK_MAX_SIDE)
    try:
        faces = landmarks.detect(small)
    except RuntimeError:
        W.append(warn("qc_unavailable", "Yüz kontrolü şu an çalışmıyor; fotoğraf kontrol edilmeden kullanılacak."))
        out["metrics"]["landmarker"] = landmarks.load_error()
        return out

    out["face_count"] = len(faces)
    if not faces:
        return _finish_without_face(out, W, small, small_scale, slot_hint)

    face = faces[0]
    # 90° profilde FaceLandmarker nadiren hayali bir ön/düşük-yaw yüz uydurur; Pose tam profil görüyorsa ele
    if face.yaw is not None and abs(face.yaw) < 48.0:
        try:
            prof = pose.profile_side(small)
        except Exception:
            prof = None
        if prof is not None and prof["is_profile"] and (
            (prof["ratio"] >= 2.2 and abs(face.yaw) < 32.0) or prof["ratio"] >= 3.8
        ):
            out["face_count"] = 0
            out["metrics"]["hallucinated_profile"] = True
            return _finish_without_face(out, W, small, small_scale, slot_hint, prof=prof)
    x0, y0, x1, y1 = face.bbox
    face_h = y1 - y0
    if face_h < 0.30 and max(h, w) > 512:
        # Uzak çekim: yüzü dolgulu kırpıp daha yüksek çözünürlükte landmark yeniden bul
        pad_x = max(0.28 * (x1 - x0), 0.16 * face_h * (h / float(max(1, w))))
        cx0 = max(0, int(np.floor((x0 - pad_x) * w)))
        cy0 = max(0, int(np.floor((y0 - 0.48 * face_h) * h)))
        cx1 = min(w, int(np.ceil((x1 + pad_x) * w)))
        cy1 = min(h, int(np.ceil((y1 + 0.38 * face_h) * h)))
        cw, ch = cx1 - cx0, cy1 - cy0
        if cw >= 120 and ch >= 120 and (cw < int(0.85 * w) or ch < int(0.85 * h)):
            crop_hi, _ = resize_max_side(rgb[cy0:cy1, cx0:cx1], 1024)
            refined = landmarks.detect(crop_hi)
            if refined:
                target_xy = np.array([
                    ((x0 + x1) * 0.5 * w - cx0) / float(cw),
                    ((y0 + y1) * 0.5 * h - cy0) / float(ch),
                ])
                ref = min(
                    refined,
                    key=lambda r: float(np.linalg.norm(
                        np.array([(r.bbox[0] + r.bbox[2]) * 0.5, (r.bbox[1] + r.bbox[3]) * 0.5]) - target_xy
                    )),
                )
                lm = ref.landmarks.copy()
                lm[:, 0] = (cx0 + lm[:, 0] * cw) / float(w)
                lm[:, 1] = (cy0 + lm[:, 1] * ch) / float(h)
                lm[:, 2] *= cw / float(w)
                ntx, nty = float(lm[1, 0]), float(lm[1, 1])
                if (x0 - 0.1) <= ntx <= (x1 + 0.1) and (y0 - 0.1) <= nty <= (y1 + 0.1):
                    ref.landmarks = lm
                    ref.bbox = (
                        float(lm[:, 0].min()),
                        float(lm[:, 1].min()),
                        float(lm[:, 0].max()),
                        float(lm[:, 1].max()),
                    )
                    face = ref
                    x0, y0, x1, y1 = face.bbox
                    face_h = y1 - y0
                    out["metrics"]["landmark_zoom"] = True

    out["face_found"] = True
    out["_face"] = face  # akış için; JSON'a girmez, çağıran çıkarır
    if len(faces) > 1:
        W.append(warn("multiple_faces", "Fotoğrafta birden fazla yüz var. Karede yalnız bir kişi olmalı."))

    if face.yaw is not None:
        out["yaw"] = round(face.yaw, 1)
        out["pitch"] = round(face.pitch, 1)
        out["roll"] = round(face.roll, 1)
        slot, wmsg = slot_from_yaw(face.yaw, face.pitch)
        out["slot_guess"] = slot
        if wmsg:
            W.append(wmsg)
        if slot_hint and slot_hint != "video" and slot_hint != slot:
            W.append(warn(
                "slot_mismatch",
                f"Bu fotoğraf “{config.SLOT_LABELS_TR[slot]}” açısına benziyor ama "
                f"“{config.SLOT_LABELS_TR.get(slot_hint, slot_hint)}” yerine kondu. Yer değiştirmek ister misiniz?",
            ))

    x0, y0, x1, y1 = face.bbox
    face_h = y1 - y0
    out["metrics"]["face_height_frac"] = round(face_h, 3)
    if face_h < MIN_FACE_HEIGHT_FRAC:
        W.append(warn("face_small", "Yüz karede çok küçük. Kameraya yaklaşın ya da yakınlaştırmadan çekin."))

    crop = _face_crop(small, face)
    luma = float(np.mean(crop @ np.array([0.299, 0.587, 0.114])))
    out["metrics"]["face_brightness"] = round(luma, 1)
    if luma < DARK_MEAN:
        W.append(warn("dark", "Fotoğraf karanlık. Daha aydınlık bir yerde, yüzünüz ışığa dönük çekin."))
    elif luma > BRIGHT_MEAN:
        W.append(warn("bright", "Fotoğraf çok parlak. Doğrudan güçlü ışıktan uzak durun."))

    blur = _blur_score(crop)
    out["metrics"]["blur_score"] = round(blur, 1)
    if blur < BLUR_LAPLACE_VAR:
        W.append(warn("blurry", "Fotoğraf bulanık. Telefonu sabit tutup yeniden çekin."))

    bs = face.blendshapes
    smile = max(bs.get("mouthSmileLeft", 0.0), bs.get("mouthSmileRight", 0.0))
    jaw = bs.get("jawOpen", 0.0)
    out["metrics"]["smile"] = round(smile, 2)
    out["metrics"]["jaw_open"] = round(jaw, 2)
    if smile > SMILE_MAX or jaw > JAW_OPEN_MAX:
        W.append(warn("not_neutral", "Yüz ifadesi nötr değil. Ağız kapalı, gülümsemeden çekin."))

    return out


# --- Video -----------------------------------------------------------------

YAW_BUCKET_DEG = 15.0
YAW_BUCKET_LIMIT = 85.0


# Yüz bulunamayan kare, son görülen |yaw| bu değerin üstündeyse "profil adayı" sayılır
# (MediaPipe tam profilde yüzü sık kaçırır; A'nın siluet için bu karelere ihtiyacı var).
PROFILE_CANDIDATE_MIN_YAW = 50.0


def _put_profile(
    best: dict, side: str, t: float, sharp: float, frame, keep_images: bool, frame_idx: int = -1
) -> None:
    key = ("profile", side)
    if key in best and sharp <= best[key]["sharpness"]:
        return
    best[key] = {"t": round(t, 2), "yaw": None, "bucket": 90.0 if side == "right" else -90.0,
                 "side": side, "face": False, "sharpness": round(sharp, 1), "_idx": frame_idx}
    if keep_images and frame is not None:
        best[key]["_image"] = frame.copy()


def analyze_video(path, fps: float = 3.0, max_frames: int = 120, keep_images: bool = False) -> dict:
    """Videodan kare örnekler; kare başına yaw ve 15°'lik kovalarda en keskin kareleri seçer.

    `selected`: [{"t", "yaw", "bucket", "side", "face", "sharpness"}], yaw'a göre sıralı.
      - Yüzlü kareler: −75…+75° arası 15°'lik kovalarda en keskin kare (Laplace, yüz bölgesi).
      - Profil adayları: yüz bulunamayan ama hemen öncesinde |yaw| ≥ 50° olan kareler; her
        taraf için en keskini, `face: False`, `bucket: ±90`, taraf son görülen yaw'ın işaretinden.
    `keep_images=True` ise her seçilen girişte `_image` (RGB, uzun kenar ≤ 1280) ve yüzlülerde
    `_face` bulunur; bunlar JSON'a girmez, çağıran çıkarır.
    """
    out: dict = {"sampled": 0, "with_face": 0, "yaws": [], "selected": [], "warnings": [],
                 "width": None, "height": None}
    best: dict = {}
    detector_ok = True
    last_yaw: float | None = None
    lead: dict | None = None  # ilk yüzlü kareden önceki en keskin yüzsüz kare
    for frame_idx, (t, frame) in enumerate(iter_video_frames(path, fps=fps, max_frames=max_frames)):
        out["sampled"] += 1
        out["height"], out["width"] = int(frame.shape[0]), int(frame.shape[1])
        if not detector_ok:
            continue
        try:
            faces = landmarks.detect(frame)
        except RuntimeError:
            detector_ok = False
            out["warnings"].append(warn("qc_unavailable", "Yüz kontrolü şu an çalışmıyor; video kontrol edilmeden kullanılacak."))
            continue
        if not faces or faces[0].yaw is None:
            sharp = _blur_score(frame)  # yüz bölgesi yok: tüm kare
            if last_yaw is None:
                # Video profilde başlıyor olabilir: tarafı ilk yüzlü karede belli olur.
                if lead is None or sharp > lead["sharpness"]:
                    lead = {"t": round(t, 2), "sharpness": round(sharp, 1), "_idx": frame_idx,
                            "_image": frame.copy() if keep_images else None}
            elif abs(last_yaw) >= PROFILE_CANDIDATE_MIN_YAW:
                _put_profile(best, "right" if last_yaw > 0 else "left", t, sharp, frame, keep_images, frame_idx=frame_idx)
            continue
        f = faces[0]
        if last_yaw is not None and abs(last_yaw) >= PROFILE_CANDIDATE_MIN_YAW and f.yaw is not None and abs(f.yaw) < 35.0:
            prof_v = pose.profile_side(frame)
            if prof_v is not None and prof_v["is_profile"] and prof_v["ratio"] >= 2.2:
                _put_profile(best, "right" if last_yaw > 0 else "left", t, _blur_score(frame), frame, keep_images, frame_idx=frame_idx)
                continue
        if last_yaw is None and lead is not None and abs(f.yaw) >= PROFILE_CANDIDATE_MIN_YAW:
            _put_profile(best, "right" if f.yaw > 0 else "left", lead["t"], lead["sharpness"],
                         lead["_image"], keep_images, frame_idx=lead["_idx"])
        lead = None
        last_yaw = f.yaw
        out["with_face"] += 1
        out["yaws"].append(round(f.yaw, 1))
        if abs(f.yaw) > YAW_BUCKET_LIMIT:
            continue
        b = int(round(f.yaw / YAW_BUCKET_DEG))
        sharp = _blur_score(_face_crop(frame, f))
        if b not in best or sharp > best[b]["sharpness"]:
            best[b] = {"t": round(t, 2), "yaw": round(f.yaw, 1), "pitch": round(f.pitch, 1) if f.pitch is not None else None,
                       "bucket": b * YAW_BUCKET_DEG,
                       "side": "front" if b == 0 else ("right" if b > 0 else "left"),
                       "face": True, "sharpness": round(sharp, 1), "_idx": frame_idx}
            if keep_images:
                best[b]["_image"] = frame.copy()
                best[b]["_face"] = f
    if keep_images and best:
        hi_indices = {int(e["_idx"]) for e in best.values() if e.get("_idx", -1) >= 0}
        try:
            hi_frames = extract_video_frames_by_index(path, hi_indices, fps=fps, max_side=2160)
        except Exception:
            hi_frames = {}
        for e in best.values():
            hi = hi_frames.get(e.get("_idx"))
            if hi is not None:
                e["_image"] = hi
    for e in best.values():
        e.pop("_idx", None)
    out["selected"] = sorted(best.values(), key=lambda e: e["bucket"])
    out["profile_candidates"] = sum(1 for e in out["selected"] if not e["face"])
    if out["yaws"]:
        out["yaw_min"], out["yaw_max"] = min(out["yaws"]), max(out["yaws"])
    if detector_ok and out["sampled"] and not out["with_face"]:
        out["warnings"].append(warn("no_face_video", "Videoda yüz bulunamadı. Yüzünüz kadrajda olacak şekilde yeniden çekin."))
    elif detector_ok and out["yaws"] and max(abs(y) for y in out["yaws"]) < 45:
        out["warnings"].append(warn("video_narrow", "Videoda baş yeterince yana dönmüyor. Başınızı yavaşça iki yana tam profile kadar çevirin."))
    return out
