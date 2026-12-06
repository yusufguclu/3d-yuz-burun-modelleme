"""Çok açılı FLAME oturtma (Kişi A): MediaPipe noktalarından ortak şekil β, görünüm başına kamera ve ifade.

Model (PLAN 6. bölüm, Faz 1):
- Ortak β (kimlik), görünüm başına ψ (küçük ifade), R, t; perspektif kamera.
- Odak: ortak 35 mm eşdeğeri f35 (EXIF yoksa 26 mm), f_px = f35 / 36 × uzun kenar; hafif öncülle optimize.
- Kayıp: Huber(yeniden izdüşüm / yüz yüksekliği) + λβ‖β‖² + λψ‖ψ‖² + λf (log f − log f0)².
- Görünmeyen taraf: yüzey normali kameraya bakmayan noktaların ağırlığı 0 (MediaPipe ±45°'de uydurur).
- Burun noktaları × NOSE_WEIGHT.
Kamera kuralı OpenCV: x sağ, y aşağı, z ileri; X_cam = R X + t; u = f x / z + cx.
Mesh kanonik çerçevede kalır (FLAME: baş dik, yüz +Z); baş dönüşü kameralarda.
"""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch

from .flame import Flame

DEFAULT_F35 = 26.0
NOSE_WEIGHT = 2.5
EYE_RIM_WEIGHT = 2.2
HUBER_DELTA = 0.01          # yüz yüksekliğinin %1'i
LAMBDA_BETA = 2e-6
LAMBDA_PSI = 3e-5           # göz kapağı/nötr ifadenin statik kameraya aşırı sapmasını sınırlar
LAMBDA_F = 1e-3
VIS_COS = 0.15              # normal·bakış < bu ise nokta görünmez sayılır
MIN_VISIBLE = 12            # bundan az görünür noktası kalan görünüm oturtmaya katılmaz
MIN_FACE_PX = 40            # yüz yüksekliği bundan küçükse (ya da bozuk noktalar) görünüm atlanır
MAX_INIT_ERR = 0.15         # solvePnP sonrası medyan hata / yüz yüksekliği bundan büyükse atlanır
# MediaPipe göz kapağı kontur indeksleri: alt/üst kapak yüksekliği (yüz ifadesi nötrlenince küre taşmasın)
EYE_RIM_IDS = {33, 133, 159, 145, 362, 263, 386, 374}
# MediaPipe yüz ovali (FACEMESH_FACE_OVAL): görüşe göre kayan siluet noktaları, oturtmada kullanılmaz.
FACE_OVAL = {10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152,
             148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109}


@dataclass
class FitView:
    name: str
    pts_px: np.ndarray              # (478, 2) piksel
    wh: tuple[int, int]             # (genişlik, yükseklik)
    f35: float | None = None        # EXIF 35 mm eşdeğeri
    yaw: float | None = None        # derece (bilgi; görünürlük geometrik)
    kind: str = "image"             # "image" | "frame" (video karesi): iris ölçeğinde fotoğraf önceliği


@dataclass
class FitResult:
    beta: np.ndarray
    psi: np.ndarray                 # (V, ne)
    vertices: np.ndarray            # (5023, 3) m, ifadesiz kimlik şekli
    cameras: list[dict]
    per_view: list[dict]
    f35: float
    timings_ms: dict = field(default_factory=dict)
    skipped: list = field(default_factory=list)  # (görünüm, neden)


def _rodrigues(r: torch.Tensor) -> torch.Tensor:
    """(N, 3) eksen-açı -> (N, 3, 3)."""
    th = torch.linalg.norm(r, dim=-1, keepdim=True).clamp_min(1e-9)
    k = r / th
    kx, ky, kz = k.unbind(-1)
    z = torch.zeros_like(kx)
    km = torch.stack([z, -kz, ky, kz, z, -kx, -ky, kx, z], -1).reshape(-1, 3, 3)
    eye = torch.eye(3, dtype=r.dtype, device=r.device).expand_as(km)
    s, c = torch.sin(th)[..., None], torch.cos(th)[..., None]
    return eye + s * km + (1 - c) * km @ km


def _focal_px(f35: float, wh) -> float:
    return f35 / 36.0 * max(wh)


def _landmark_normals(flame: Flame) -> np.ndarray:
    n = flame.vertex_normals(flame.v_template).cpu().numpy()
    f = flame.faces_np[flame.lmk.faces]
    nl = (n[f] * flame.lmk.bary[..., None]).sum(1)
    return nl / np.linalg.norm(nl, axis=1, keepdims=True)


def _visibility(p3: np.ndarray, n3: np.ndarray, rvec, tvec) -> np.ndarray:
    r, _ = cv2.Rodrigues(rvec)
    pc = p3 @ r.T + tvec.reshape(1, 3)
    nc = n3 @ r.T
    view = -pc / np.linalg.norm(pc, axis=1, keepdims=True)
    return (nc * view).sum(1) > VIS_COS


def _init_pose(p3, p2, K, mask=None):
    m = np.ones(len(p3), bool) if mask is None else mask
    ok, rvec, tvec = cv2.solvePnP(p3[m].astype(np.float64), p2[m].astype(np.float64), K, None,
                                  flags=cv2.SOLVEPNP_EPNP)
    ok, rvec, tvec = cv2.solvePnP(p3[m].astype(np.float64), p2[m].astype(np.float64), K, None,
                                  rvec, tvec, useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise RuntimeError("solvePnP başarısız")
    return rvec.reshape(3), tvec.reshape(3)


def fit_multiview(views: list[FitView], flame: Flame, n_shape: int = 300, n_expr: int = 20,
                  iters_rigid: int = 150, iters_full: int = 400, device: str = "cpu",
                  use_oval: bool = False) -> FitResult:
    t0 = time.perf_counter()
    dev = torch.device(device)
    ids = flame.lmk.mp_ids
    nose = flame.lmk.is_nose
    eye_rim = np.isin(ids, list(EYE_RIM_IDS))
    oval = np.isin(ids, list(FACE_OVAL)) & (not use_oval)
    l0, ls, le = (x.to(dev) for x in flame.landmark_basis(n_shape, n_expr))
    p3_t = l0.cpu().numpy()
    n3_t = _landmark_normals(flame)

    f35_0 = next((v.f35 for v in views if v.f35), None) or DEFAULT_F35
    obs, wts, scales, poses, centers, longs, view_kinds = [], [], [], [], [], [], []
    kept, skipped = [], []
    for v in views:
        p2 = v.pts_px[ids].astype(np.float64)
        face_h = float(np.ptp(v.pts_px[:, 1])) if np.isfinite(v.pts_px).all() else 0.0
        if face_h < MIN_FACE_PX:
            skipped.append((v.name, "yüz çok küçük ya da noktalar bozuk"))
            continue
        K = np.array([[_focal_px(f35_0, v.wh), 0, v.wh[0] / 2], [0, _focal_px(f35_0, v.wh), v.wh[1] / 2], [0, 0, 1]])
        try:
            rvec, tvec = _init_pose(p3_t, p2, K)
            vis = _visibility(p3_t, n3_t, rvec, tvec)
            rvec, tvec = _init_pose(p3_t, p2, K, vis)          # görünmeyenler olmadan yeniden
            vis = _visibility(p3_t, n3_t, rvec, tvec)
        except (RuntimeError, cv2.error) as exc:
            skipped.append((v.name, f"solvePnP: {exc}"))
            continue
        proj, _ = cv2.projectPoints(p3_t.astype(np.float64), rvec, tvec, K, None)
        init_err = np.median(np.linalg.norm(proj.reshape(-1, 2) - p2, axis=1)[vis]) / face_h if vis.any() else np.inf
        if not (np.isfinite(rvec).all() and np.isfinite(tvec).all() and tvec[2] > 0 and init_err < MAX_INIT_ERR):
            skipped.append((v.name, f"başlangıç pozu tutarsız (hata {init_err:.2f} yüz)"))
            continue
        base_w = np.where(nose, NOSE_WEIGHT, np.where(eye_rim, EYE_RIM_WEIGHT, 1.0)).astype(np.float32)
        w = (vis & ~oval).astype(np.float32) * base_w
        if (w > 0).sum() < MIN_VISIBLE:
            continue  # neredeyse profil ya da bozuk nokta: bu görünüm atlanır
        kept.append(v)
        obs.append(p2); wts.append(w); scales.append(face_h); poses.append((rvec, tvec))
        centers.append((v.wh[0] / 2, v.wh[1] / 2)); longs.append(max(v.wh))
        view_kinds.append(getattr(v, "kind", "image"))
    if not kept:
        raise ValueError(f"oturtma için uygun görünüm yok: {skipped}")
    views = kept
    t_init = time.perf_counter()

    # Fotoğraf ve video karelerinin toplam veri etkisini dengele (çoklu kareler beta düzenlileşmesini boğmasın)
    n_img = sum(1 for k in view_kinds if k == "image")
    n_frm = len(view_kinds) - n_img
    frm_w = min(0.45, (0.40 * n_img) / max(1, n_frm)) if (n_img > 0 and n_frm > 0) else 1.0
    vw = np.array([1.0 if k == "image" else frm_w for k in view_kinds], dtype=np.float32)
    vw_sum = float(vw.sum())
    vw_scale = float(min(3.5, vw_sum) / max(vw_sum, 1e-6))

    T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=dev)  # noqa: E731
    obs_t, w_t, sc_t, vw_t = T(np.stack(obs)), T(np.stack(wts)), T(scales), T(vw)
    ctr_t, long_t = T(centers), T(longs)
    rvec = T(np.stack([p[0] for p in poses])).requires_grad_(True)
    tvec = T(np.stack([p[1] for p in poses])).requires_grad_(True)
    log_f = torch.tensor(math.log(f35_0), device=dev, requires_grad=True)
    beta = torch.zeros(n_shape, device=dev, requires_grad=True)
    psi = torch.zeros(len(views), n_expr, device=dev, requires_grad=True)

    def residuals():
        lm = l0 + ls @ beta                                     # (L, 3)
        lm = lm[None] + torch.einsum("lck,vk->vlc", le, psi)    # (V, L, 3)
        R = _rodrigues(rvec)
        pc = torch.einsum("vij,vlj->vli", R, lm) + tvec[:, None]
        f = torch.exp(log_f) / 36.0 * long_t                    # (V,)
        uv = f[:, None, None] * pc[..., :2] / pc[..., 2:3] + ctr_t[:, None]
        return (uv - obs_t) / sc_t[:, None, None]               # yüz yüksekliğine göre

    def data_loss():
        r = torch.linalg.norm(residuals(), dim=-1)              # (V, L)
        h = torch.where(r < HUBER_DELTA, 0.5 * r ** 2, HUBER_DELTA * (r - 0.5 * HUBER_DELTA))
        per_view = (h * w_t).sum(1) / w_t.sum(1).clamp_min(1e-6)
        return (per_view * vw_t).sum() * vw_scale

    def prior_f():
        return LAMBDA_F * (log_f - math.log(f35_0)) ** 2

    opt = torch.optim.Adam([rvec, tvec, log_f], lr=0.01)
    for _ in range(iters_rigid):
        opt.zero_grad()
        loss = data_loss() + prior_f()
        loss.backward()
        opt.step()
    t_rigid = time.perf_counter()

    opt = torch.optim.Adam([{"params": [rvec, tvec, log_f], "lr": 0.005},
                            {"params": [beta], "lr": 0.05}, {"params": [psi], "lr": 0.05}])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters_full)
    for _ in range(iters_full):
        opt.zero_grad()
        loss = data_loss() + prior_f() + LAMBDA_BETA * (beta ** 2).sum() + LAMBDA_PSI * (psi ** 2).sum()
        loss.backward()
        opt.step()
        sched.step()
    t_full = time.perf_counter()

    with torch.no_grad():
        if not all(torch.isfinite(x).all() for x in (beta, psi, rvec, tvec, log_f)):
            raise FloatingPointError("oturtma sayısal olarak ıraksadı (NaN)")
        res = residuals()
        R = _rodrigues(rvec).cpu().numpy()
        verts = flame.vertices(beta[None])[0].cpu().numpy()
        f35 = float(torch.exp(log_f))
        lm3 = (l0 + ls @ beta).cpu().numpy()
    per_view, cameras = [], []
    for i, v in enumerate(views):
        px = np.linalg.norm(res[i].cpu().numpy(), axis=1) * scales[i]
        vis = wts[i] > 0
        fpx = _focal_px(f35, v.wh)
        z = (lm3 @ R[i].T + tvec[i].detach().cpu().numpy())[:, 2]
        mm = px * z / fpx * 1000.0                               # yüz derinliğinde mm karşılığı
        per_view.append({
            "name": v.name, "visible": int(vis.sum()), "hidden": int((~vis).sum()),
            "err_px_mean": float(px[vis].mean()), "err_px_nose": float(px[vis & nose].mean()),
            "err_mm_mean": float(mm[vis].mean()), "err_mm_nose": float(mm[vis & nose].mean()),
            "err_pct_face": float(100 * px[vis].mean() / scales[i]),
            "distance_m": float(np.median(z)),
        })
        # B'nin sözleşmesi (texture.CameraView.to_dict): R, t (dünya -> kamera, OpenCV), f (px), cx, cy,
        # width, height (bu f/cx/cy'nin ait olduğu çözünürlük: küçültülmüş görüntüde hepsi aynı oranla ölçeklenir)
        cameras.append({"view_id": v.name, "R": R[i].tolist(), "t": tvec[i].detach().cpu().numpy().tolist(),
                        "f": round(fpx, 2), "cx": v.wh[0] / 2, "cy": v.wh[1] / 2,
                        "width": int(v.wh[0]), "height": int(v.wh[1]),
                        "reproj_error_px": round(per_view[-1]["err_px_mean"], 2), "f35": round(f35, 2)})
    return FitResult(beta.detach().cpu().numpy(), psi.detach().cpu().numpy(), verts, cameras, per_view, f35,
                     {"init": round((t_init - t0) * 1000, 1), "rigid": round((t_rigid - t_init) * 1000, 1),
                      "full": round((t_full - t_rigid) * 1000, 1), "total": round((t_full - t0) * 1000, 1)},
                     skipped)


# ---------------------------------------------------------------- D'nin akışına bağlantı

ANCHORS_JSON = Path(__file__).resolve().parents[2] / "assets" / "flame_anchors.json"  # C'nin çapa köşeleri


FLAME_MASKS_PKL = Path(__file__).resolve().parents[2] / "assets" / "flame" / "FLAME_masks.pkl"


def _seat_eyeballs(verts: np.ndarray) -> np.ndarray:
    """Bağımsız sol/sağ göz kürelerinin ön/alt göz kapağından dışarı taşmasını geometrik olarak önler."""
    if not FLAME_MASKS_PKL.exists():
        return verts
    import pickle

    m = pickle.load(FLAME_MASKS_PKL.open("rb"), encoding="latin1")
    out = verts.copy()
    for side in ("left", "right"):
        eb_key, er_key = f"{side}_eyeball", f"{side}_eye_region"
        if eb_key not in m or er_key not in m:
            continue
        eb_idx = np.asarray(m[eb_key], dtype=np.int64)
        er_idx = np.asarray(m[er_key], dtype=np.int64)
        ec = out[eb_idx].mean(0)
        eb_front = out[eb_idx][out[eb_idx, 2] > ec[2]]
        if not len(eb_front):
            continue
        r_eb = float(np.median(np.linalg.norm(eb_front - ec[None, :], axis=1)))
        er_front = out[er_idx][out[er_idx, 2] > ec[2] + 0.002]
        if not len(er_front):
            continue
        gap = np.linalg.norm(er_front - ec[None, :], axis=1) - r_eb
        p2 = float(np.percentile(gap, 2))
        if p2 < 0.0010:
            # Küreyi (-Z) kapak içi açıklığını koruyacak kadar geriye oturt (maks 1.5 mm)
            recess = float(np.clip(0.0010 - p2, 0.0, 0.0015))
            out[eb_idx, 2] -= recess
    return out


# ---------------------------------------------------------------- göz küresi oturtma v2
#
# v1 (_seat_eyeballs): kapak köşelerinin küreye uzaklığının %2'lik dilimi 1 mm'den azsa küreyi en çok
# 1,5 mm geri itiyordu. FLAME şablonunda bile (kusursuz oturmuş göz) bu dilim ≈ −3,3 mm: kapak derisi
# kornea çıkıntısının ve göz köşelerinin yanında kürenin "yarıçapı" içinde kalır. Sonuç: her modelde
# göz küresi koşulsuz 1,5 mm içeri itiliyor (çukur göz); gerçekten taşan bir küreyi ise 1,5 mm'den fazla
# geri alamıyor. v2 şablonu referans alır: şablonda kürenin üstüne oturan kapak köşelerinin (her biri için)
# küreye uzaklığı kaydedilir; oturtulmuş kafada küre, bu uzaklıklar en iyi korunacak şekilde ötelenir
# (en küçük kareler; ileri/geri ve yana, ≤ EYE_SEAT_MAX_MM). Böylece hem taşan hem çukur göz düzelir,
# iris de kapak açıklığının ortasına gelir. Anahtar: BURUN_EYE_SEAT=v1 eski davranış.
EYE_SEAT_MAX_MM = 3.0
_EYE_SETS = None


def _eye_sets(template: np.ndarray):
    """Şablondan göz başına (küre köşeleri, kapak köşeleri, kapak–küre uzaklıkları (m), şablon yarıçapı)."""
    global _EYE_SETS
    if _EYE_SETS is not None:
        return _EYE_SETS
    eyes = None
    if FLAME_MASKS_PKL.exists():
        import pickle

        m = pickle.load(FLAME_MASKS_PKL.open("rb"), encoding="latin1")
        if "left_eyeball" in m and "right_eyeball" in m:
            eyes = [np.asarray(m["left_eyeball"], np.int64), np.asarray(m["right_eyeball"], np.int64)]
    if eyes is None:   # FLAME 2023: göz küreleri son 1092 köşe (3931–5022), taraf x işaretinden
        eb = np.arange(3931, len(template))
        eyes = [eb[template[eb, 0] > 0], eb[template[eb, 0] < 0]]
    is_eye = np.zeros(len(template), bool)
    for e in eyes:
        is_eye[e] = True
    others = np.flatnonzero(~is_eye)
    sets = []
    for eb in eyes:
        c0 = template[eb].mean(0)
        front = template[eb][template[eb, 2] > c0[2]]
        r0 = float(np.median(np.linalg.norm(front - c0, axis=1)))
        d = np.linalg.norm(template[others] - c0, axis=1)
        cand = others[(d < 0.020) & (template[others, 2] > c0[2] + 0.002)]
        gap0 = np.linalg.norm(template[cand] - c0, axis=1) - r0
        lid = (gap0 > -0.0015) & (gap0 < 0.0025)          # küreye yaslanan kapak kenarı
        sets.append((eb, cand[lid], gap0[lid], r0))
    _EYE_SETS = sets
    return sets


def _seat_eyeballs_v2(verts: np.ndarray, template: np.ndarray) -> tuple[np.ndarray, dict]:
    out = np.asarray(verts, np.float64).copy()
    rep = {}
    for side, (eb, lid, gap0, r0) in zip(("sol", "sag"), _eye_sets(np.asarray(template, np.float64))):
        if len(lid) < 12:
            continue
        c = out[eb].mean(0)
        front = out[eb][out[eb, 2] > c[2]]
        r = float(np.median(np.linalg.norm(front - c, axis=1)))
        target = r + gap0 * (r / r0)
        P = out[lid]
        t = np.zeros(3)
        for _ in range(8):     # Gauss-Newton: |p − (c + t)| ≈ hedef uzaklık
            q = P - (c + t)
            dist = np.linalg.norm(q, axis=1).clip(1e-9)
            res = dist - target
            J = -q / dist[:, None]
            step = np.linalg.lstsq(J, -res, rcond=None)[0]
            t = t + step
            if np.linalg.norm(step) < 1e-6:
                break
        n = np.linalg.norm(t)
        if n > EYE_SEAT_MAX_MM * 1e-3:
            t *= EYE_SEAT_MAX_MM * 1e-3 / n
        before = float(np.abs(np.linalg.norm(P - c, axis=1) - target).mean() * 1000)
        after = float(np.abs(np.linalg.norm(P - (c + t), axis=1) - target).mean() * 1000)
        out[eb] += t
        rep[side] = {"oteleme_mm": [round(float(x) * 1000, 2) for x in t], "kapak_hatasi_mm": [round(before, 2), round(after, 2)]}
    return out.astype(np.float32), rep


LID_MAX_MM = 5.0         # ön fotoğraftaki kapak açıklığı aktarılırken köşe başına üst sınır
LID_MIN_GAP_M = 0.0003   # kapak, küreye bu kadardan fazla gömülmez (z-çakışması/delinme olmasın)
_LID_W = None


def _lid_weights(template: np.ndarray, nose_vertices=None, nose_weights=None) -> np.ndarray:
    """Göz çevresi ağırlığı (şablonda): küre merkezine 17 mm'ye kadar 1, 27 mm'de 0; küreler ve burun maskesi 0."""
    global _LID_W
    if _LID_W is not None:
        return _LID_W
    w = np.zeros(len(template))
    sets = _eye_sets(template)
    for eb, *_ in sets:
        d = np.linalg.norm(template - template[eb].mean(0), axis=1)
        t = np.clip((0.027 - d) / 0.010, 0.0, 1.0)
        w = np.maximum(w, t * t * (3.0 - 2.0 * t))
    for eb, *_ in sets:
        w[eb] = 0.0
    if nose_vertices is not None and nose_weights is not None and len(nose_vertices):
        w[np.asarray(nose_vertices)] = 0.0   # burun maskesindeki hiçbir köşe kıpırdamaz
    _LID_W = w
    return w


def _front_view_index(cameras: list[dict]) -> int | None:
    """Dokuda göz için esas alınan ön fotoğrafa en yakın oturtma görünümü; yoksa en düz video karesi."""
    for kind_filter in ("image", "frame"):
        best, best_key = None, None
        for i, cam in enumerate(cameras):
            if cam.get("kind", "image") != kind_filter:
                continue
            n = np.asarray(cam["R"], np.float64) @ np.array([0.0, 0.0, 1.0])
            yaw = abs(math.degrees(math.atan2(n[0], -n[2])))
            pitch = abs(math.degrees(math.asin(float(np.clip(-n[1], -1.0, 1.0)))))
            if yaw > 20.0 or pitch > 20.0:
                continue
            key = (cam.get("slot") != "front", yaw + 1.5 * pitch + float(cam.get("reproj_error_px") or 0.0))
            if best_key is None or key < best_key:
                best, best_key = i, key
        if best is not None:
            return best
    return None


def _bake_front_eyelids(verts: np.ndarray, flame: Flame, psi, s: float, view_name: str | None = None
                        ) -> tuple[np.ndarray, dict]:
    """Ön fotoğraftaki göz kapağı açıklığını (o görünümün ifade katsayıları) yalnızca göz çevresine uygular.

    Kimlik şekli ifadesiz üretiliyor; doku ise ön fotoğraftan izdüşürülüyor. Kişi fotoğrafta gözünü
    nötr FLAME'den daha az/çok açtıysa kapak pikselleri küreye, iris/göz akı pikselleri kapağa düşüyordu.
    """
    if psi is None:
        return verts, {"uygulandi": False, "neden": "ön görünüm yok"}
    template = flame.v_template.cpu().numpy().astype(np.float64)
    psi = np.asarray(psi, np.float64)
    E = flame.exprdirs[..., :len(psi)].cpu().numpy().astype(np.float64)
    w = _lid_weights(template, getattr(flame, "nose_vertices", None), getattr(flame, "nose_weights", None))
    d = np.einsum("vck,k->vc", E, psi) * float(s) * w[:, None]
    mag = np.linalg.norm(d, axis=1)
    cap = LID_MAX_MM * 1e-3
    d *= np.minimum(1.0, cap / np.maximum(mag, 1e-12))[:, None]
    base = np.asarray(verts, np.float64)
    out = base + d
    clamped = 0
    for eb, *_ in _eye_sets(template):          # kapak küreye gömülmesin (önceki boşluktan/0,3 mm'den derine inmez)
        c = out[eb].mean(0)
        front = out[eb][out[eb, 2] > c[2]]
        if not len(front):
            continue
        r = float(np.median(np.linalg.norm(front - c, axis=1)))
        idx = np.flatnonzero((w > 0) & (np.linalg.norm(base - c, axis=1) < 0.027) & (base[:, 2] > c[2]))
        g_b = np.linalg.norm(base[idx] - c, axis=1) - r
        q = out[idx] - c
        dist = np.linalg.norm(q, axis=1).clip(1e-9)
        floor = np.minimum(g_b, LID_MIN_GAP_M)
        bad = (dist - r) < floor
        if np.any(bad):
            out[idx[bad]] = c + q[bad] / dist[bad, None] * (r + floor[bad])[:, None]
            clamped += int(bad.sum())
    moved = np.linalg.norm(out - base, axis=1)
    core = w > 0.5
    return out.astype(np.float32), {
        "uygulandi": True, "gorunum": view_name,
        "psi_norm": round(float(np.linalg.norm(psi)), 3),
        "kayma_mm_max": round(float(moved.max() * 1000), 2),
        "kayma_mm_ort": round(float(moved[core].mean() * 1000), 2) if core.any() else 0.0,
        "kurede_kirpilan": clamped,
    }


# MediaPipe göz konturları, kapalı çokgen: köşe -> üst kapak -> öbür köşe -> alt kapak
MP_EYE_POLYS = (
    [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7],
    [263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249],
)
EYE_CARVE_MAX_MM = 3.0   # köşe başına en fazla radyal taşıma


def _eye_view_maps(P, tris, c, r, R, t, f, ctr, box):
    """Kutudaki her piksel için ön kamerada deri derinliği ve küre derinliği (yoksa inf)."""
    x0, y0, x1, y1 = box
    xs, ys = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
    H, W = xs.shape
    skin = np.full((H, W), np.inf)
    q = P @ R.T + t
    uv = f * q[:, :2] / q[:, 2:3] + ctr
    for a, b, cc in tris:
        pa, pb, pc = uv[a], uv[b], uv[cc]
        lo = np.floor(np.minimum(np.minimum(pa, pb), pc)).astype(int)
        hi = np.ceil(np.maximum(np.maximum(pa, pb), pc)).astype(int)
        ix0, iy0 = max(lo[0], x0), max(lo[1], y0)
        ix1, iy1 = min(hi[0] + 1, x1), min(hi[1] + 1, y1)
        if ix0 >= ix1 or iy0 >= iy1:
            continue
        X = xs[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0]
        Y = ys[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0]
        den = (pb[1] - pc[1]) * (pa[0] - pc[0]) + (pc[0] - pb[0]) * (pa[1] - pc[1])
        if abs(den) < 1e-12:
            continue
        w0 = ((pb[1] - pc[1]) * (X - pc[0]) + (pc[0] - pb[0]) * (Y - pc[1])) / den
        w1 = ((pc[1] - pa[1]) * (X - pc[0]) + (pa[0] - pc[0]) * (Y - pc[1])) / den
        w2 = 1.0 - w0 - w1
        m = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        if not m.any():
            continue
        z = w0 * q[a, 2] + w1 * q[b, 2] + w2 * q[cc, 2]
        sub = skin[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0]
        np.minimum(sub, np.where(m, z, np.inf), out=sub)
    cc3 = R @ c + t
    d = np.stack([(xs - ctr[0]) / f, (ys - ctr[1]) / f, np.ones_like(xs)], -1)
    aa = (d * d).sum(-1)
    bb = d @ cc3
    disc = bb * bb - aa * (cc3 @ cc3 - r * r)
    sph = np.where(disc > 0, (bb - np.sqrt(np.maximum(disc, 0))) / aa, np.inf)
    return skin, sph


def _opening_profile(mask: np.ndarray):
    """Açıklık maskesinin en büyük parçası: sol/sağ köşe sütunu, normalize konum, üst/alt sınır satırları."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n < 2:
        return None
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    m = lab == k
    cols = np.flatnonzero(m.any(0))
    if len(cols) < 6:
        return None
    L, Rc = int(cols[0]), int(cols[-1])
    xs = np.arange(L, Rc + 1)
    top = np.full(len(xs), np.nan)
    bot = np.full(len(xs), np.nan)
    for j, x in enumerate(xs):
        rows = np.flatnonzero(m[:, x])
        if len(rows):
            top[j], bot[j] = rows[0], rows[-1] + 1.0
    ok = np.isfinite(top)
    top = np.interp(xs, xs[ok], top[ok])
    bot = np.interp(xs, xs[ok], bot[ok])
    kern = np.ones(5) / 5.0
    if len(xs) > 10:
        top = np.convolve(np.pad(top, 2, mode="edge"), kern, mode="valid")
        bot = np.convolve(np.pad(bot, 2, mode="edge"), kern, mode="valid")
    return float(L), float(Rc + 1), (xs - L) / max(1.0, float(Rc + 1 - L)), top, bot


def _carve_eye_openings(verts: np.ndarray, template: np.ndarray, faces: np.ndarray, nose_vertices, cam: dict,
                        polys: list) -> tuple[np.ndarray, dict]:
    """Ön kamerada görünen göz açıklığını fotoğraftaki kapak konturuna oturtur.

    FLAME'de göz deliği yok: açıklık, kürenin deriden göründüğü yer. Ön kamerada şu anki açıklığın
    üst/alt sınırı ve köşeleri fotoğrafın MediaPipe göz konturuyla karşılaştırılır; kapak derisi aradaki
    farka göre küre merkezi etrafında kaydırılır (küreye uzaklığı korunur, kapak küreye gömülmez).
    Kapak kenarında tam, 6 mm ötede sıfır etki. Böylece dokudaki kapak çizgisi geometriyle çakışır.
    """
    out = np.asarray(verts, np.float64).copy()
    R = np.asarray(cam["R"], np.float64)
    t = np.asarray(cam["t"], np.float64).reshape(3)
    f = float(cam["f"])
    ctr = np.array([float(cam["cx"]), float(cam["cy"])])
    faces = np.asarray(faces)
    Rinv = R.T

    def cxyz(P):
        return P @ R.T + t

    def proj(P):
        q = cxyz(P)
        return f * q[:, :2] / q[:, 2:3] + ctr

    sets = _eye_sets(np.asarray(template, np.float64))
    is_eb = np.zeros(len(out), bool)
    for eb, *_ in sets:
        is_eb[eb] = True
    fixed = is_eb.copy()
    if nose_vertices is not None and len(nose_vertices):
        fixed[np.asarray(nose_vertices)] = True
    skin_faces = faces[~is_eb[faces].any(1)]
    polys = [np.asarray(P, np.float64) for P in polys]
    cap = EYE_CARVE_MAX_MM * 1e-3
    rep = {}
    for side, (eb, *_) in zip(("sol", "sag"), sets):
        c = out[eb].mean(0)
        front = out[eb][out[eb, 2] > c[2]]
        if not len(front):
            continue
        r = float(np.median(np.linalg.norm(front - c, axis=1)))
        uc = proj(c[None])[0]
        poly = min(polys, key=lambda P: float(np.linalg.norm(P.mean(0) - uc)))
        w_px, h_px = float(np.linalg.norm(poly[0] - poly[8])), float(np.ptp(poly[:, 1]))
        if not np.isfinite(poly).all() or w_px < 8.0 or h_px < 0.12 * w_px:
            rep[side] = {"atlandi": "göz kapalı ya da kontur bozuk"}
            continue
        if float(np.linalg.norm(poly.mean(0) - uc)) > 0.6 * w_px:
            rep[side] = {"atlandi": "kontur küreyle eşleşmedi"}
            continue
        cc = cxyz(c[None])[0]
        zc = float(cc[2])
        mmpp = zc / f                                    # m / piksel (küre derinliğinde)
        near = (np.linalg.norm(out - c, axis=1) < r + 0.012) & (cxyz(out)[:, 2] < zc)
        K = np.flatnonzero(near & ~fixed)
        tris = skin_faces[(np.linalg.norm(out[skin_faces] - c, axis=2) < r + 0.014).any(1)]
        if len(K) < 20 or not len(tris):
            continue
        half = int(np.ceil(max(1.6 * r / mmpp, 0.75 * w_px))) + 4
        box = (int(uc[0]) - half, int(uc[1]) - half, int(uc[0]) + half, int(uc[1]) + half)
        pm = np.zeros((box[3] - box[1], box[2] - box[0]), np.uint8)
        cv2.fillPoly(pm, [np.round(poly - [box[0], box[1]]).astype(np.int32)], 1)
        tgt = _opening_profile(pm.astype(bool))
        if tgt is None:
            continue

        def globe():
            skin, sph = _eye_view_maps(out, tris, c, r, R, t, f, ctr, box)
            return sph < skin - 5e-5

        def iou(gl):
            return float((gl & (pm > 0)).sum() / max(1, (gl | (pm > 0)).sum()))

        base = out[K].copy()
        gl = globe()
        iou0 = iou(gl)
        steps = []
        # K içindeki komşuluklar (kayma alanı yumuşatma için; K dışı komşular 0 kayma = sabit sınır)
        loc = np.full(len(out), -1)
        loc[K] = np.arange(len(K))
        e_all = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
        e_all = np.unique(np.sort(e_all, 1), axis=0)
        e_k = e_all[(loc[e_all[:, 0]] >= 0) | (loc[e_all[:, 1]] >= 0)]
        deg = np.zeros(len(K))
        np.add.at(deg, loc[e_k[:, 0]][loc[e_k[:, 0]] >= 0], 1.0)
        np.add.at(deg, loc[e_k[:, 1]][loc[e_k[:, 1]] >= 0], 1.0)

        def smooth(D, n_it=4):
            for _ in range(n_it):
                full = np.zeros((len(out), 3))
                full[K] = D
                acc = np.zeros((len(K), 3))
                a_, b_ = e_k[:, 0], e_k[:, 1]
                ma, mb = loc[a_] >= 0, loc[b_] >= 0
                np.add.at(acc, loc[a_][ma], full[b_][ma])
                np.add.at(acc, loc[b_][mb], full[a_][mb])
                D = 0.5 * D + 0.5 * acc / np.maximum(deg, 1.0)[:, None]
            return D

        for _ in range(6):
            cur = _opening_profile(gl)
            if cur is None:
                break
            Lc, Rc, sc, topc, botc = cur
            Lt, Rt, st_, topt, bott = tgt
            p = proj(out[K]) - [box[0], box[1]]
            u, v = p[:, 0], p[:, 1]
            sv = (u - Lc) / max(1.0, Rc - Lc)
            s_cl = np.clip(sv, 0.0, 1.0)
            yu_c, yl_c = np.interp(s_cl, sc, topc), np.interp(s_cl, sc, botc)
            yu_t, yl_t = np.interp(s_cl, st_, topt), np.interp(s_cl, st_, bott)
            upper = v < 0.5 * (yu_c + yl_c)
            dv = np.where(upper, yu_t - yu_c, yl_t - yl_c)
            # köşelerde 16 noktalık kontur kaba (köşe ile ilk nokta arası düz çizgi): dikey düzeltme köşeye doğru azalır
            te = np.clip(np.minimum(s_cl, 1.0 - s_cl) / 0.18, 0.0, 1.0)
            dv = dv * (0.2 + 0.8 * te * te * (3.0 - 2.0 * te))
            du = (Lt + sv * (Rt - Lt)) - u
            dist = np.where(upper, np.abs(v - yu_c), np.abs(v - yl_c))
            over = np.maximum(0.0, np.maximum(Lc - u, u - Rc))
            dist_mm = np.hypot(dist, over) * mmpp * 1000.0
            tt = np.clip((dist_mm - 1.5) / 4.5, 0.0, 1.0)
            wgt = 1.0 - tt * tt * (3.0 - 2.0 * tt)
            if float(np.max(np.hypot(du, dv) * wgt)) < 0.5:
                break
            tp = p + np.stack([du, dv], 1) * wgt[:, None] + [box[0], box[1]]
            # (c, ρ) küresi üzerinde kayma: şu anki ve hedef pikselin ışın kesişimlerinin farkı eklenir
            # (köşenin bulunduğu yakın/uzak kesişim dalı korunur; fark sıfırsa köşe kıpırdamaz)
            rho = np.linalg.norm(out[K] - c, axis=1)
            zv = cxyz(out[K])[:, 2]

            def hit(px_, far):
                d = np.stack([(px_[:, 0] - ctr[0]) / f, (px_[:, 1] - ctr[1]) / f, np.ones(len(px_))], 1)
                aa = (d * d).sum(1)
                bb = d @ cc
                disc = bb * bb - aa * (cc @ cc - rho * rho)
                sq = np.sqrt(np.maximum(disc, 0.0))
                sh = np.where(far, bb + sq, bb - sq) / aa
                return d * sh[:, None], disc > 0, sh

            cur_px = p + [box[0], box[1]]
            n_near, okn, shn = hit(cur_px, np.zeros(len(K), bool))
            far = np.abs(shn - zv) > np.abs(hit(cur_px, np.ones(len(K), bool))[2] - zv)
            h0, ok0, _ = hit(cur_px, far)
            h1, ok1, _ = hit(tp, far)
            ok = ok0 & ok1 & (wgt > 0)
            dw = (h1 - h0) @ Rinv.T
            # kürenin kameraya yan bakan (sıyırma) bölgesinde küçük piksel kayması büyük derinlik kaymasına döner:
            # 3B kayma, görüntüdeki kaymanın 1,6 katıyla sınırlı
            img_m = np.linalg.norm(tp - cur_px, axis=1) * zv / f
            dn = np.linalg.norm(dw, axis=1)
            dw *= np.minimum(1.0, 1.6 * img_m / np.maximum(dn, 1e-12))[:, None]
            neww = out[K] + dw
            upd = out[K].copy()
            upd[ok] = neww[ok]
            mv = smooth(upd - base)
            n = np.linalg.norm(mv, axis=1)
            out[K] = base + mv * np.minimum(1.0, cap / np.maximum(n, 1e-12))[:, None]
            gl = globe()
            steps.append([int(ok.sum()), round(iou(gl), 3)])
        iou1 = iou(gl)
        moved = np.linalg.norm(out[K] - base, axis=1)
        if iou1 < iou0:                                   # kötüleştiyse geri al
            out[K] = base
            rep[side] = {"iou": [round(iou0, 3), round(iou1, 3)], "geri_alindi": True, "adimlar": steps}
            continue
        rep[side] = {"iou": [round(iou0, 3), round(iou1, 3)], "adimlar": steps,
                     "tasinan": int(np.sum(moved > 1e-5)), "max_mm": round(float(moved.max() * 1000), 2)}
    return out.astype(np.float32), rep


def _anchor_vertices() -> dict[str, int]:
    if not ANCHORS_JSON.exists():
        return {}
    d = json.loads(ANCHORS_JSON.read_text(encoding="utf-8"))
    return {k: int(v["vertex"]) for k, v in d.get("anchors", {}).items() if v.get("vertex") is not None}


def fit_from_views(views, safe_mode: bool = False, device: str = "cpu") -> dict:
    """D'nin View listesinden Geometry alanları (dict). pipeline/fit.py: `Geometry(**fit_from_views(...))`.

    Kullanılan View alanları: kind ("image"/"frame"), roles ("landmarks"), landmarks (478, 3) normalize,
    image (H, W, 3) ya da qc["width"/"height"], slot, index, isteğe bağlı qc["f35"] (EXIF 35 mm eşdeğeri).
    Güvenli modda video kareleri kullanılmaz.
    """
    from .flame import get_flame

    flame = get_flame(device)
    fv, used = [], []
    for v in views:
        if v.kind not in ("image", "frame") or v.landmarks is None or "landmarks" not in (v.roles or []):
            continue
        if safe_mode and v.kind == "frame":
            continue
        if v.image is not None:
            h, w = v.image.shape[:2]
        else:
            w, h = int(v.qc.get("width")), int(v.qc.get("height"))
        pts = np.asarray(v.landmarks, np.float32)[:, :2] * np.array([w, h], np.float32)
        name = f"{v.slot or 'view'}#{v.index}"
        fv.append(FitView(name, pts, (w, h), (v.qc or {}).get("f35"), v.yaw, v.kind))
        used.append(v)
    if not fv:
        raise ValueError("oturtma için yüz noktası olan görünüm yok")
    res = fit_multiview(fv, flame, device=device)
    by_name = {f.name: v for f, v in zip(fv, used)}  # atlanan görünüm olabilir: isimle eşle
    for cam in res.cameras:
        v = by_name[cam["view_id"]]
        cam.update({"view_index": v.index, "slot": v.slot, "kind": v.kind})
    from . import scale

    verts, cams, scale_info = scale.apply(res.vertices, res.cameras, scale.measure(fv, res.cameras, res.vertices))
    # Burun aşaması main'dekiyle birebir aynı başı görsün: v1 oturtma burada, göz düzeltmeleri burundan
    # SONRA (finish_eyes) uygulanır. Gerekli bağlam JSON'a uygun listeler olarak metrics'te taşınır.
    pre = np.asarray(verts, dtype=np.float32)
    verts = _seat_eyeballs(pre)
    eye_ctx = None
    try:
        sets = _eye_sets(flame.v_template.cpu().numpy().astype(np.float64))
        fi = _front_view_index(res.cameras)
        pts = {x.name: x.pts_px for x in fv}.get(res.cameras[fi]["view_id"]) if fi is not None else None
        cam = cams[fi] if fi is not None else None
        eye_ctx = {
            "v1_kayma": [(verts[eb].astype(np.float64).mean(0) - pre[eb].astype(np.float64).mean(0)).tolist()
                         for eb, *_ in sets],
            "gorunum": res.cameras[fi]["view_id"] if fi is not None else None,
            "psi": np.asarray(res.psi[fi], np.float64).tolist() if fi is not None else None,
            "olcek": float(scale_info.get("scale", 1.0)) if scale_info.get("applied") else 1.0,
            "kamera": {k: cam[k] for k in ("R", "t", "f", "cx", "cy")} if cam is not None else None,
            "konturlar": [np.asarray(pts, np.float64)[ids].tolist() for ids in MP_EYE_POLYS] if pts is not None else None,
        }
    except Exception as exc:
        eye_ctx = {"hata": f"{type(exc).__name__}: {exc}"}
    anchors = {k: verts[i].round(6).tolist() for k, i in _anchor_vertices().items()}
    return {
        "vertices": verts, "faces": flame.faces_np, "anchors": anchors, "cameras": cams,
        "metrics": {"fit": {"f35": round(res.f35, 2), "beta_norm": round(float(np.linalg.norm(res.beta)), 3),
                            "per_view": res.per_view, "timings_ms": res.timings_ms,
                            "skipped_views": [{"view": n, "reason": r} for n, r in res.skipped],
                            "_goz": eye_ctx},
                    "scale": scale_info},
        "source": "fit",
    }


def finish_eyes(geometry):
    """Göz düzeltmeleri — burun ince ayarından SONRA, dokudan ÖNCE (runner).

    Burun aşaması main'deki başın aynısını gördüğü için burun sonucu bu düzeltmelerden etkilenmez.
    Burun maskesi ve çapa köşeleri sonunda bit bit önceki haline geri yazılır (dolaylı etki de yok).
    Sıra: v1 geri alınır -> küre oturtma v2 -> ön fotoğrafın kapak açıklığı -> kapak konturuna oturtma.
    """
    fit_m = (geometry.metrics or {}).get("fit")
    if not isinstance(fit_m, dict):
        return geometry
    ctx = fit_m.pop("_goz", None)
    if not ctx or geometry.vertices is None or geometry.source != "fit":
        return geometry
    if "hata" in ctx:
        fit_m["eye_fix"] = {"uygulandi": False, "neden": ctx["hata"]}
        return geometry
    if os.environ.get("BURUN_EYE_SEAT", "v2") == "v1":
        fit_m["eye_fix"] = {"uygulandi": False, "neden": "BURUN_EYE_SEAT=v1 (eski davranış)"}
        return geometry
    from .flame import get_flame

    flame = get_flame()
    template = flame.v_template.cpu().numpy().astype(np.float64)
    before = np.asarray(geometry.vertices, np.float32).copy()
    verts = before.copy()
    try:
        for (eb, *_), sh in zip(_eye_sets(template), ctx.get("v1_kayma") or []):
            verts[eb] -= np.asarray(sh, np.float32)
        verts, fit_m["eye_seat"] = _seat_eyeballs_v2(verts, template)
        if os.environ.get("BURUN_EYE_LID", "1") != "0":
            try:
                verts, fit_m["eye_lid"] = _bake_front_eyelids(verts, flame, ctx.get("psi"), float(ctx.get("olcek", 1.0)),
                                                              ctx.get("gorunum"))
            except Exception as exc:
                fit_m["eye_lid"] = {"uygulandi": False, "neden": f"{type(exc).__name__}: {exc}"}
        if os.environ.get("BURUN_EYE_CARVE", "1") != "0" and ctx.get("kamera") and ctx.get("konturlar"):
            try:
                verts, fit_m["eye_carve"] = _carve_eye_openings(verts, template, flame.faces_np,
                                                                getattr(flame, "nose_vertices", None), ctx["kamera"],
                                                                ctx["konturlar"])
            except Exception as exc:
                fit_m["eye_carve"] = {"hata": f"{type(exc).__name__}: {exc}"}
    except Exception as exc:
        fit_m["eye_fix"] = {"uygulandi": False, "neden": f"{type(exc).__name__}: {exc}"}
        return geometry
    # Güvence: burun maskesi ve tüm çapa köşeleri (nasion, glabella, uç...) bit bit eski hali
    protect = [np.asarray(getattr(flame, "nose_vertices", []), np.int64),
               np.asarray(list(_anchor_vertices().values()), np.int64)]
    protect = np.unique(np.concatenate([p for p in protect if len(p)])) if any(len(p) for p in protect) else np.zeros(0, np.int64)
    verts = np.asarray(verts, np.float32)
    if len(protect):
        verts[protect] = before[protect]
    moved = np.linalg.norm(verts - before, axis=1)
    fit_m["eye_fix"] = {"uygulandi": True, "max_mm": round(float(moved.max() * 1000), 2),
                        "korunan_burun_kose": int(len(protect))}
    geometry.vertices = verts
    try:  # dokusuz kişiye özgü kafa da güncel gözle
        if geometry.glb_path:
            from .mesh_glb import write_flame_glb

            write_flame_glb(geometry.glb_path, geometry.vertices, geometry.faces)
    except Exception as exc:
        fit_m["eye_fix"]["glb"] = f"{type(exc).__name__}: {exc}"
    return geometry


def warmup(device: str = "cpu") -> float:
    """Sunucu açılışında: FLAME'i yükle ve sentetik bir oturtma çalıştır (torch ilk çağrı maliyeti). Süre ms."""
    from .flame import get_flame

    t0 = time.perf_counter()
    flame = get_flame(device)
    l0 = flame.landmark_basis(1, 1)[0].cpu().numpy()
    pts = np.zeros((478, 2), np.float32)
    f, wh = _focal_px(DEFAULT_F35, (1000, 1000)), (1000, 1000)
    pc = l0 * np.array([1, -1, -1]) + np.array([0, 0, 0.4])        # karşıdan, 40 cm
    pts[flame.lmk.mp_ids] = pc[:, :2] / pc[:, 2:3] * f + 500
    fit_multiview([FitView("warmup", pts, wh)], flame, iters_rigid=5, iters_full=5, device=device)
    return round((time.perf_counter() - t0) * 1000, 1)
