"""BURUN İNCE AYARI (PLAN 3. ve 6. bölüm, Faz 2 madde 6) — oturtulmuş FLAME kafasında yalnız burun.

Neden: çok açılı oturtma burnu 110 MediaPipe burun noktasıyla oturtur, ama bu noktalar burnun YÜZEYİNDE
kalır; kemerin ve uç çıkıklığının gerçek biçimi yan görünümlerdeki SİLUETTE (burnun arka plana ya da
yanağa karşı dış çizgisi) görünür. Bu modül:

1. Yan görünümlerde (|yaw| ≥ 25°: ±45° fotoğraflar, profil fotoğrafları, video kareleri) modelin burun
   dış çizgisini (görüntüde burnun baktığı yöndeki en dış noktalar zinciri) fotoğrafa izdüşürür, her
   noktanın normali boyunca fotoğraftaki en güçlü kenarı arar.
2. Burun köşelerine küçük kaydırmalar uygular: siluet noktaları bulunan kenara, burun yüz noktaları
   gözlenen yerlerine yaklaşsın.
3. Frenler: kaydırma alanı 4 mm'lik Gauss çekirdekle yumuşak (kemer tek köşe değil, bölge olarak
   oynar), Laplace + büyüklük cezası, yüzey boyunca kaymaya ceza, |Δ| ≤ 6 mm, sağ-sol simetri
   (nose_mask "mirror"), nose_mask ağırlıklarıyla kenarda sıfıra inen etki (yanak ve dudak kıpırdamaz).
   Kenar eşleşmelerinde komşularıyla tutarsız sıçramalar atılır, siluet kaybı Huber'dir. Burun
   noktası hatası büyük olan görünümün (kamerası oturmamış) silueti kullanılmaz.
4. Emniyet: düzeltme yüz noktası hatasını belirgin artırırsa ya da yeterli kenar bulunamazsa geri
   alınır; sebep `geometry.metrics["nose"]` içine yazılır.

Güvenli modda (ctx.safe_mode) çağrılmaz (runner). Kamera kuralı OpenCV: X_cam = R X + t; u = f x/z + cx.
Görüntü işleme yalnız bellekte; hiçbir görüntü diske yazılmaz.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np

from .context import Context, Geometry, View

log = logging.getLogger("burun.nose")

ROOT = Path(__file__).resolve().parents[2]
MASK_JSON = ROOT / "assets" / "nose_mask.json"
LMK_JSON = ROOT / "assets" / "landmark_mapping.json"
ANCHORS_JSON = ROOT / "assets" / "flame_anchors.json"

MAX_OFFSET_MM = 6.0          # köşe başına en büyük kaydırma
SIDE_MIN_YAW = 25.0          # siluet yalnız bu açıdan büyük görünümlerde
VIS_COS = 0.15               # normal·bakış bunun altındaysa yüz noktası görünmez sayılır
SEARCH_FRAC = 0.045          # kenar arama yarı genişliği: yüz yüksekliğinin oranı
EDGE_REL_THR = 0.25          # kabul: kenar gücü ≥ ROI'nin 95. yüzdelik gradyanının bu oranı
OUTLIER_FRAC = 0.006         # kenar uzaklığı komşu medyanından bu kadar (yüz yüksekliği oranı) saparsa at
VIEW_GATE_FRAC = 0.02        # burun noktası hatası yüz yüksekliğinin %2'sini aşan görünümde kamera güvenilmez: siluet yok
MIN_EDGE_MATCHES = 12        # bundan az kenar eşleşmesi varsa siluet kullanılmaz
ROUNDS = 4                   # eşleşmeler her turda yeniden kurulur
ITERS = 70
LR_MM = 0.12
LAMBDA_SIL = 6.0
LAMBDA_LMK = 0.35
LAMBDA_LAP = 0.3
LAMBDA_MAG = 0.002
KERNEL_MM = 4.0             # kaydırma alanı bu genişlikte yumuşak: bir siluet noktası çevresini birlikte taşır
LAMBDA_TAN = 0.3             # yüzey boyunca kayma cezası: şekil değişimi normal yönünde olsun
ROLLBACK_LMK_RATIO = 1.25    # yüz noktası hatası bu orandan fazla artarsa geri al


# ------------------------------------------------------------------ yardımcılar

def _r(x: float, nd: int = 2):
    """model.json için: NaN/inf JSON'da geçersiz (tarayıcı JSON.parse düşer) -> None."""
    return round(float(x), nd) if np.isfinite(x) else None


def _load_assets():
    mask = json.loads(MASK_JSON.read_text(encoding="utf-8"))
    lmk = json.loads(LMK_JSON.read_text(encoding="utf-8"))
    anchors = {}
    if ANCHORS_JSON.exists():
        d = json.loads(ANCHORS_JSON.read_text(encoding="utf-8"))
        anchors = {k: int(v["vertex"]) for k, v in d.get("anchors", {}).items() if v.get("vertex") is not None}
    return mask, lmk, anchors


def _project(X: np.ndarray, cam: dict) -> tuple[np.ndarray, np.ndarray]:
    R, t = np.asarray(cam["R"], np.float64), np.asarray(cam["t"], np.float64)
    pc = X @ R.T + t
    uv = cam["f"] * pc[:, :2] / pc[:, 2:3] + np.array([cam["cx"], cam["cy"]])
    return uv, pc[:, 2]


def _vertex_normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    tri = v[f]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n = np.zeros_like(v)
    for i in range(3):
        np.add.at(n, f[:, i], fn)
    return n / np.linalg.norm(n, axis=1, keepdims=True).clip(1e-12)


def _camera_center(cam: dict) -> np.ndarray:
    R, t = np.asarray(cam["R"], np.float64), np.asarray(cam["t"], np.float64)
    return -R.T @ t


def _yaw_deg(cam: dict, target: np.ndarray) -> float:
    d = _camera_center(cam) - target
    return float(np.degrees(np.arctan2(d[0], d[2])))


def _laplacian(idx: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Maske içindeki köşeler için düzgün (uniform) Laplace matrisi (n×n, yoğun; n≈380)."""
    local = {int(g): i for i, g in enumerate(idx)}
    n = len(idx)
    nbr = [set() for _ in range(n)]
    for a, b, c in faces:
        for p, q in ((a, b), (b, c), (c, a)):
            i, j = local.get(int(p)), local.get(int(q))
            if i is not None and j is not None:
                nbr[i].add(j)
                nbr[j].add(i)
    L = np.eye(n)
    for i, s in enumerate(nbr):
        if s:
            for j in s:
                L[i, j] = -1.0 / len(s)
    return L


class _ViewData:
    """Bir görünümün oturtma için gereken her şeyi (görüntü yalnız ROI kırpılmış gri gradyan olarak)."""

    def __init__(self, view: View, cam: dict):
        self.view, self.cam = view, cam
        w, h = int(cam["width"]), int(cam["height"])
        lm = np.asarray(view.landmarks, np.float64) if view.landmarks is not None else None
        self.pts = lm[:, :2] * np.array([w, h]) if lm is not None else None
        self.face_h = float(np.ptp(self.pts[:, 1])) if self.pts is not None else float(h) * 0.5
        self.image = view.image
        self.scale = 1.0
        if self.image is not None and (self.image.shape[1] != w or self.image.shape[0] != h):
            self.scale = self.image.shape[1] / w     # kamera çözünürlüğü ile görüntü farklıysa
        self.grad = None

    def prepare_gradients(self, roi_uv: np.ndarray) -> bool:
        """Burun bölgesi etrafında kırpıp bulanıklaştırılmış gri görüntünün gradyanı."""
        import cv2

        if self.image is None:
            return False
        img = self.image
        pad = 0.25 * self.face_h
        lo = np.floor((roi_uv.min(0) - pad) * self.scale).astype(int)
        hi = np.ceil((roi_uv.max(0) + pad) * self.scale).astype(int)
        lo = np.maximum(lo, 0)
        hi = np.minimum(hi, [img.shape[1], img.shape[0]])
        if (hi - lo).min() < 16:
            return False
        crop = img[lo[1]:hi[1], lo[0]:hi[0]]
        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0 if crop.ndim == 3 else crop.astype(np.float32)
        sigma = max(1.0, 0.004 * self.face_h * self.scale)
        gray = cv2.GaussianBlur(gray, (0, 0), sigma)
        gx = cv2.Scharr(gray, cv2.CV_32F, 1, 0)
        gy = cv2.Scharr(gray, cv2.CV_32F, 0, 1)
        self.gx, self.gy = gx, gy
        self.origin = lo.astype(np.float64)
        mag = np.hypot(gx, gy)
        self.grad_ref = float(np.percentile(mag, 95)) or 1e-6
        self.grad = True
        return True

    def sample(self, uv: np.ndarray):
        """Kamera pikselinde (u, v) gradyan (bilineer)."""
        import cv2

        p = (uv * self.scale - self.origin).astype(np.float32)
        mx = p[..., 0].reshape(-1, 1)
        my = p[..., 1].reshape(-1, 1)
        gx = cv2.remap(self.gx, mx, my, cv2.INTER_LINEAR, borderValue=0).reshape(p.shape[:-1])
        gy = cv2.remap(self.gy, mx, my, cv2.INTER_LINEAR, borderValue=0).reshape(p.shape[:-1])
        return gx, gy


def _profile_chain(uv: np.ndarray, side: float, v_top: float, v_bot: float, step: float) -> np.ndarray:
    """Görüntüde burnun baktığı yönde (side=±1) her satır bandındaki en dış noktanın indeksleri."""
    sel = np.where((uv[:, 1] > v_top) & (uv[:, 1] < v_bot))[0]
    if len(sel) == 0:
        return sel
    bands = np.floor((uv[sel, 1] - v_top) / step).astype(int)
    chain = []
    for b in np.unique(bands):
        m = sel[bands == b]
        chain.append(m[np.argmax(side * uv[m, 0])])
    chain = np.asarray(chain)
    chain = chain[np.argsort(uv[chain, 1])]
    # Bant boyu köşe aralığından küçükse bazı bantlarda yalnız iç köşeler kalır: dış zarftan geride kalanları at
    sx = side * uv[chain, 0]
    keep = np.ones(len(chain), bool)
    for i in range(len(chain)):
        near = np.abs(uv[chain, 1] - uv[chain[i], 1]) <= 1.6 * step
        keep[i] = sx[i] >= sx[near].max() - 0.6 * step
    return chain[keep]


def _match_edges(vd: _ViewData, uv: np.ndarray, chain: np.ndarray, out_dir):
    """Zincirdeki her nokta için dış normal boyunca en güçlü kenar. out_dir: görüntüde 'dışarı' yönü.
    Dönüş: (zincir indeksi, normal, uzaklık, güven)."""
    p = uv[chain]
    if len(p) < 3:
        return None
    tang = np.gradient(p, axis=0)
    tang /= np.linalg.norm(tang, axis=1, keepdims=True).clip(1e-9)
    nrm = np.stack([tang[:, 1], -tang[:, 0]], 1)
    nrm *= np.where(nrm @ np.asarray(out_dir, float) < 0, -1.0, 1.0)[:, None]
    R = SEARCH_FRAC * vd.face_h
    offs = np.linspace(-R, R, int(max(9, 2 * R)) | 1)
    samples = p[:, None, :] + offs[None, :, None] * nrm[:, None, :]
    gx, gy = vd.sample(samples)
    strength = np.abs(gx * nrm[:, None, 0] + gy * nrm[:, None, 1])
    k = np.argmax(strength, 1)
    best = strength[np.arange(len(k)), k]
    ok = (best >= EDGE_REL_THR * vd.grad_ref) & (k > 0) & (k < len(offs) - 1)
    # alt piksel: parabol
    kk = np.clip(k, 1, len(offs) - 2)
    a, b, c = (strength[np.arange(len(kk)), kk + d] for d in (-1, 0, 1))
    den = a - 2 * b + c
    frac = np.where(np.abs(den) > 1e-9, 0.5 * (a - c) / den, 0.0).clip(-0.5, 0.5)
    dist = np.interp(kk + frac, np.arange(len(offs)), offs)
    conf = np.clip(best / vd.grad_ref, 0, 2)
    # komşularıyla tutarsız sıçramalar (burun deliği gölgesi, kaş, gözlük) yanlış kenardır
    med = np.array([np.median(dist[max(0, i - 2):i + 3]) for i in range(len(dist))])
    ok &= np.abs(dist - med) < OUTLIER_FRAC * vd.face_h
    return chain[ok], nrm[ok], dist[ok], conf[ok]


# ------------------------------------------------------------------ ana giriş

def refine_nose(geometry: Geometry, views: list[View], ctx: Context) -> Geometry:
    t0 = time.perf_counter()
    info: dict = {"applied": False}
    geometry.metrics["nose"] = info
    try:
        _refine(geometry, views, ctx, info)
    except Exception as exc:  # burun ayarı asla akışı düşürmez: oturtulmuş kafa olduğu gibi kalır
        log.warning("burun ince ayarı atlandı: %s", exc)
        info.update({"applied": False, "reason": f"hata: {type(exc).__name__}: {exc}"})
    info["ms"] = round((time.perf_counter() - t0) * 1000, 1)
    return geometry


def _refine(geometry: Geometry, views: list[View], ctx: Context, info: dict) -> None:
    import torch

    if geometry.vertices is None or geometry.faces is None or not geometry.cameras:
        info["reason"] = "geometri ya da kamera yok"
        return
    mask, lmk, anchor_ids = _load_assets()
    V0 = np.asarray(geometry.vertices, np.float64)
    F = np.asarray(geometry.faces, np.int64)
    idx = np.asarray(mask["vertices"], np.int64)
    wmask = np.asarray(mask["weights"], np.float64)
    local = {int(g): i for i, g in enumerate(idx)}
    mirror = np.array([local.get(int(m), i) for i, m in enumerate(mask["mirror"])])
    tip = int(mask.get("tip_vertex", anchor_ids.get("pronasale", idx[0])))
    nasion = anchor_ids.get("nasion")
    subnasale = anchor_ids.get("subnasale")
    alar = [anchor_ids.get("alar_base_r"), anchor_ids.get("alar_base_l")]

    # Burun yüz noktaları: FLAME üçgeni + barisentrik
    mp_ids = np.asarray(lmk["mediapipe_ids"])
    is_nose = np.asarray(lmk["is_nose"], bool)
    lfaces = F[np.asarray(lmk["faces"])[is_nose]]                    # (K, 3) köşe numaraları
    lbary = np.asarray(lmk["bary"], np.float64)[is_nose]             # (K, 3)
    lmp = mp_ids[is_nose]

    by_index = {v.index: v for v in views}
    vds: list[_ViewData] = []
    for cam in geometry.cameras:
        v = by_index.get(cam.get("view_index"))
        if v is None or v.kind not in ("image", "frame"):
            continue
        vds.append(_ViewData(v, cam))
    if not vds:
        info["reason"] = "kamerası olan görünüm yok"
        return

    # ---- torch parametreleri
    T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float64)  # noqa: E731
    V0_t = T(V0)
    idx_t = torch.as_tensor(idx)
    w_t = T(wmask)[:, None]
    L_t = T(_laplacian(idx, F))
    mirror_t = torch.as_tensor(mirror)
    flip = T([-1.0, 1.0, 1.0])
    c_mm = torch.zeros(len(idx), 3, dtype=torch.float64, requires_grad=True)
    n0 = T(_vertex_normals(V0, F)[idx])
    P0 = V0[idx]
    K = np.exp(-((P0[:, None] - P0[None]) ** 2).sum(-1) / (2 * (KERNEL_MM * 1e-3) ** 2))
    K_t = T(K / K.sum(1, keepdims=True))                            # satır normalize: |d| ≤ max |c|

    def vertices(c):
        d = K_t @ c
        sym = 0.5 * (d + d[mirror_t] * flip)                          # sağ-sol simetri
        V = V0_t.clone()
        V[idx_t] = V[idx_t] + w_t * sym * 1e-3
        return V, sym

    def project_t(X, cam):
        R, t = T(cam["R"]), T(cam["t"])
        pc = X @ R.T + t
        return cam["f"] * pc[:, :2] / pc[:, 2:3] + T([cam["cx"], cam["cy"]])

    # ---- yüz noktası verisi (görünürlük ilk geometriden)
    normals0 = _vertex_normals(V0, F)
    lmk_terms = []
    for vd in vds:
        if vd.pts is None:
            continue
        p3 = (V0[lfaces] * lbary[..., None]).sum(1)
        n3 = (normals0[lfaces] * lbary[..., None]).sum(1)
        cen = _camera_center(vd.cam)
        view_dir = cen - p3
        view_dir /= np.linalg.norm(view_dir, axis=1, keepdims=True)
        vis = (n3 * view_dir).sum(1) > VIS_COS
        if vis.sum() < 6:
            continue
        lmk_terms.append((vd, torch.as_tensor(lfaces[vis]), T(lbary[vis]), T(vd.pts[lmp[vis]])))

    def lmk_error_px(V) -> float:
        errs = []
        for vd, lf, lb, obs in lmk_terms:
            p = (V[lf] * lb[..., None]).sum(1)
            errs.append(torch.linalg.norm(project_t(p, vd.cam) - obs, dim=1).mean().item())
        return float(np.mean(errs)) if errs else float("nan")

    # ---- yan görünümler: siluet
    face_center = V0[[tip]][0] if nasion is None else 0.5 * (V0[tip] + V0[nasion])
    view_err = {}
    for vd, lf, lb, obs in lmk_terms:
        p = (V0_t[lf] * lb[..., None]).sum(1)
        view_err[id(vd)] = torch.linalg.norm(project_t(p, vd.cam) - obs, dim=1).mean().item() / vd.face_h
    side_views, gated = [], []
    for vd in vds:
        yaw = _yaw_deg(vd.cam, face_center)
        if abs(yaw) < SIDE_MIN_YAW or vd.image is None:
            continue
        if view_err.get(id(vd), 1.0) > VIEW_GATE_FRAC:      # kamera oturmamış (ya da yüz noktası yok)
            gated.append(vd.cam.get("view_id"))
            continue
        uv_nose, _ = _project(V0[idx], vd.cam)
        if not vd.prepare_gradients(uv_nose):
            continue
        side_views.append((vd, yaw))
    info["side_views"] = [{"view": vd.cam.get("view_id"), "yaw": round(y, 1)} for vd, y in side_views]
    if gated:
        info["gated_views"] = gated

    core = wmask > 0.5

    def build_matches(V_np):
        matches = []
        for vd, _yaw in side_views:
            uv, _ = _project(V_np[idx], vd.cam)
            uv_tip = _project(V_np[[tip]], vd.cam)[0][0]
            base = [a for a in alar if a is not None]
            uv_base = _project(V_np[base], vd.cam)[0].mean(0) if base else _project(V_np[[subnasale]], vd.cam)[0][0]
            side = float(np.sign(uv_tip[0] - uv_base[0]) or 1.0)
            v_top = _project(V_np[[nasion]], vd.cam)[0][0][1] if nasion is not None else uv[:, 1].min()
            v_bot = _project(V_np[[subnasale]], vd.cam)[0][0][1] if subnasale is not None else uv[:, 1].max()
            v_top += 0.02 * vd.face_h                          # nazyon çukurunun tam üstü kararsız
            step = max(1.5, 0.012 * vd.face_h)
            cand = np.where(core)[0]
            # 1) ön çizgi: nazyon -> uç (her satırda burnun baktığı yöndeki en dış nokta)
            chains = [(cand[_profile_chain(uv[cand], side, v_top, v_bot, step)], (side, 0.0))]
            # 2) alt çizgi: uç -> subnazale (her sütunda en alttaki nokta; uç rotasyonunu belirler)
            if subnasale is not None:
                u_sub = _project(V_np[[subnasale]], vd.cam)[0][0][0]
                sub = cand[(uv[cand, 1] > uv_tip[1] - 0.01 * vd.face_h) & (uv[cand, 1] < v_bot + 0.01 * vd.face_h)]
                if len(sub):
                    swapped = uv[sub][:, ::-1]                    # sütunları satır gibi tara
                    lo, hi = sorted((u_sub, uv_tip[0]))
                    cl = _profile_chain(swapped, 1.0, lo + 0.15 * (hi - lo), hi - 0.1 * (hi - lo), step)
                    chains.append((sub[cl], (0.0, 1.0)))
            parts = []
            for chain, out_dir in chains:
                m = _match_edges(vd, uv, chain, out_dir)
                if m is not None and len(m[0]):
                    parts.append(m)
            if not parts:
                continue
            ch, nrm, dist, conf = (np.concatenate(z) for z in zip(*parts))
            target = uv[ch] + dist[:, None] * nrm
            yw = np.sin(np.radians(min(abs(_yaw), 90.0))) ** 2      # profil 1, 45° 0.5
            matches.append((vd, torch.as_tensor(ch), T(nrm), T(target), T(conf * yw), float(np.abs(dist).mean())))
        return matches

    def sil_residual_px(V_np, matches_fn=build_matches) -> tuple[float, int]:
        ms = matches_fn(V_np)
        n = sum(len(m[1]) for m in ms)
        if not n:
            return float("nan"), 0
        return float(np.average([m[5] for m in ms], weights=[len(m[1]) for m in ms])), n

    lmk_before = lmk_error_px(V0_t)
    sil_before, n_before = sil_residual_px(V0) if side_views else (float("nan"), 0)
    use_sil = n_before >= MIN_EDGE_MATCHES
    info.update({"lmk_err_px_before": _r(lmk_before), "sil_err_px_before": _r(sil_before),
                 "edge_matches": n_before, "silhouette": use_sil})
    if not use_sil and not lmk_terms:
        info["reason"] = "ne siluet kenarı ne burun noktası var"
        return

    opt = torch.optim.Adam([c_mm], lr=LR_MM)
    for _round in range(ROUNDS):
        with torch.no_grad():
            V_np = vertices(c_mm)[0].numpy()
        matches = build_matches(V_np) if use_sil else []
        for _ in range(ITERS):
            opt.zero_grad()
            V, sym = vertices(c_mm)
            tan = sym - (sym * n0).sum(1, keepdim=True) * n0
            loss = (LAMBDA_LAP * ((L_t @ sym) ** 2).sum() + LAMBDA_MAG * (c_mm ** 2).sum()
                    + LAMBDA_TAN * (tan ** 2).sum())
            for vd, ch, nrm, target, conf, _ in matches:
                uv = project_t(V[idx_t[ch]], vd.cam)
                r = ((uv - target) * nrm).sum(1) / vd.face_h * 100.0      # yüz yüksekliğinin %'si
                r = torch.where(r.abs() < 0.5, 0.5 * r ** 2, 0.5 * (r.abs() - 0.25))   # Huber
                loss = loss + LAMBDA_SIL * (conf * r).mean()
            for vd, lf, lb, obs in lmk_terms:
                p = (V[lf] * lb[..., None]).sum(1)
                r = torch.linalg.norm(project_t(p, vd.cam) - obs, dim=1) / vd.face_h * 100.0
                loss = loss + LAMBDA_LMK * torch.where(r < 1.0, 0.5 * r ** 2, r - 0.5).mean()
            loss.backward()
            opt.step()
            with torch.no_grad():                                   # |Δ| ≤ 6 mm
                n = torch.linalg.norm(c_mm, dim=1, keepdim=True)
                c_mm.mul_(torch.clamp(MAX_OFFSET_MM / n.clamp_min(1e-9), max=1.0))

    with torch.no_grad():
        V_new, sym = vertices(c_mm)
    V_new_np = V_new.numpy()
    lmk_after = lmk_error_px(V_new)
    sil_after, n_after = sil_residual_px(V_new_np) if use_sil else (float("nan"), 0)
    disp = np.linalg.norm((V_new_np - V0)[idx], axis=1) * 1000
    info.update({"lmk_err_px_after": _r(lmk_after), "sil_err_px_after": _r(sil_after),
                 "edge_matches_after": n_after, "max_offset_mm": round(float(disp.max()), 2),
                 "mean_offset_mm": round(float(disp[core].mean()), 2)})

    # ---- emniyet: kötüleştiyse geri al
    if np.isfinite(lmk_before) and np.isfinite(lmk_after) and lmk_after > ROLLBACK_LMK_RATIO * lmk_before + 0.5:
        info["reason"] = "burun noktaları kötüleşti; düzeltme geri alındı"
        return
    if use_sil and np.isfinite(sil_before) and np.isfinite(sil_after) and sil_after > sil_before + 0.5:
        info["reason"] = "siluet uyumu kötüleşti; düzeltme geri alındı"
        return

    geometry.vertices = V_new_np.astype(np.asarray(geometry.vertices).dtype)
    geometry.anchors = {k: geometry.vertices[i].round(6).tolist() for k, i in anchor_ids.items()} or geometry.anchors
    info["applied"] = True
    try:  # dokusuz kişiye özgü kafa (fit.py yazmıştı) güncellensin
        if geometry.glb_path is not None:
            from .mesh_glb import write_flame_glb

            write_flame_glb(geometry.glb_path, geometry.vertices, geometry.faces)
    except Exception as exc:
        ctx.debug["nose_glb"] = f"{type(exc).__name__}: {exc}"
