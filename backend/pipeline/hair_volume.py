"""SAÇ HACMİ — kafa derisi köşelerini saç siluetine doğru dışa iter (docs/sac-plan.md).

- scalp_weights(): şablonda kafa derisi köşeleri (alın, yüz, kulak, ense hariç) ve 0..1 ağırlıkları.
  Ağırlık, tabanın dışındaki köşelerden mesh üzerindeki mesafeyle (mm) smoothstep ile artar;
  taban kenarında 0, içeride 1 olur; böylece saç hacmi yüz ve kulak çevresinde basamak yapmaz.
- observe_head(): bir görünümden baş maskesi (segmentasyon) ve ölçeklenmiş kamera.
- inflate_scalp(): kafa derisini gözlenen baş siluetine kadar normali boyunca dışa şişirir.
  Bilinmeyen köşe başına δ ≥ 0 (saç kafatasını küçültmez); uygulanan yer değiştirme w δ n.
  Sınırlı doğrusal en küçük kareler:
    veri:  siluet köşesinin gözlenen maskeye işaretli uzaklığı (sdf), kendi model siluetine
           uzaklığına çekilir (tam siluet köşesinde 0'a) (mm)
    ceza:  LAMBDA_LAP ‖L δ‖² (düzgün Laplace, dış komşular 0) + MU ‖δ‖²
  0 ≤ δ ≤ MAX_MM. Siluet köşeleri her yinelemede yeniden seçilir, toplam δ yeniden çözülür.
  IoU yalnız alın üstü satırlarda ölçülür; kapılardan geçmezse giriş köşeleri aynen döner
  (BURUN_HAIR=force kalite kapılarını, yani IoU kazancı ve pürüzü, geçersiz kılar).
Akışta varsayılan kapalı: BURUN_HAIR=1 ya da force ile açılır (refine_hair).
Birim metre; Y yukarı, +Z yüzün baktığı yön, +X kişinin solu.
"""
from __future__ import annotations

import logging
import os
import pickle
import time
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations

import cv2
import numpy as np
from scipy.optimize import lsq_linear
from scipy.sparse import coo_matrix, identity, vstack
from scipy.sparse.csgraph import dijkstra

from backend.pipeline import silhouette
from backend.pipeline.nose_free import _laplacian
from backend.pipeline.uv_cache import DEFAULT_BASE_OBJ, ROOT, compute_vertex_normals, load_obj_geometry

MASKS_PKL = ROOT / "assets" / "flame" / "FLAME_masks.pkl"
SCALP_MIN_Y = -0.040   # şablonda bu yüksekliğin altındaki kafa derisi köşeleri alınmaz (m)
FALLOFF_MM = 15.0      # tabanın kenarından bu kadar içeride ağırlık 1 olur
_EXCLUDE = ("face", "forehead", "left_ear", "right_ear", "neck")

MAX_VIEWS = 4           # segmentasyon görünüm başına ~100 ms: sınır süreyi tutar
MAX_MM = 35.0           # saç hacmi tavanı: uzun saç omuza inse de kafa derisi bundan fazla şişmez
TRIM_MM = 45.0          # siluete bundan uzak veri satırı atılır (yanlış segmentasyon, at kuyruğu)
HAIR_DATA_MIN_Y = 0.02  # şablonda bu yüksekliğin altı (kulak hizası) veri vermez: uzun saç sayılmaz
LAMBDA_LAP = 10.0       # Laplace yumuşaklık ağırlığı (mm ölçeğinde)
MU = 0.01               # küçüklük öncülü (mm ölçeğinde)
ITERS = 3               # en çok yeniden doğrusallaştırma sayısı
CONV_MM = 0.1           # δ iki yineleme arasında bundan az değişirse yakınsadı sayılır (~¼ px)
SIL_NDOTV = 0.25        # |n·v| bundan küçük köşe siluet adayıdır
MIN_IOU_GAIN = 0.002    # alın üstü ortalama IoU kazancı bundan azsa uygulanmaz
MAX_LAP_MM = 3.0        # çözülen δ'nın Laplace'ı (w'siz) bundan büyükse uygulanmaz (buruşma)
SAT_FRAC = 0.98         # δ ≥ SAT_FRAC · MAX_MM olan köşe tavana dayanmış sayılır
SAT_RING = 2            # tavana dayanan köşeler ve bu kadar halka komşusu pürüz ölçüsüne girmez
MIN_YAW_SPREAD = 25.0   # en az iki görünümün yaw farkı (derece)
EDGE_PX = 2             # siluet köşesinin izdüşümü model maskesinin kenarına bu kadar yakın olmalı (px)
_W_MIN = 0.05           # bu ağırlığın altındaki köşeler veri vermez
LSQ_TOL = 1e-4          # lsq_linear durma toleransı (göreli maliyet değişimi)


def edge_graph(v, f):
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e = np.unique(np.sort(e, axis=1), axis=0)
    w = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1) * 1000.0  # mm
    a = coo_matrix((w, (e[:, 0], e[:, 1])), shape=(len(v), len(v)))
    return (a + a.T).tocsr()


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


@lru_cache(maxsize=1)
def scalp_weights() -> tuple[np.ndarray, np.ndarray]:
    """(idx, w): kafa derisi köşe numaraları (N,) int64 ve ağırlıkları (N,) float64, şablon üzerinde."""
    v, f = load_obj_geometry(DEFAULT_BASE_OBJ)
    with open(MASKS_PKL, "rb") as fh:
        masks = pickle.load(fh, encoding="latin1")
    base = np.zeros(len(v), bool)
    base[np.asarray(masks["scalp"], dtype=np.int64)] = True
    base &= v[:, 1] > SCALP_MIN_Y
    for k in _EXCLUDE:
        base[np.asarray(masks[k], dtype=np.int64)] = False
    idx = np.flatnonzero(base).astype(np.int64)
    # taban dışındaki tüm köşelerden çok kaynaklı en kısa yol = kenardan içeri mesafe (mm)
    d_mm = dijkstra(edge_graph(v, f), indices=np.flatnonzero(~base), min_only=True)[idx]
    w = smoothstep(d_mm / FALLOFF_MM).astype(np.float64)
    idx.setflags(write=False)
    w.setflags(write=False)
    return idx, w


@dataclass
class HeadObs:
    view_id: str
    mask: np.ndarray  # (H, W) bool, baş + saç
    R: np.ndarray
    t: np.ndarray
    f: float
    cx: float
    cy: float


def observe_head(view_id: str, rgb: np.ndarray, cam: dict, max_side: int = 512) -> HeadObs:
    """Görüntüyü uzun kenarı max_side olacak biçimde küçültür, kamerayı ölçekler, baş maskesini çıkarır."""
    h, w = rgb.shape[:2]
    if max(h, w) > max_side:
        k = max_side / max(h, w)
        w2, h2 = max(1, round(w * k)), max(1, round(h * k))
        rgb = cv2.resize(rgb, (w2, h2), interpolation=cv2.INTER_AREA)
    else:
        w2 = w
    s = w2 / float(cam["width"])
    mask = silhouette.person_mask(silhouette.categories(rgb), head_only=True).astype(bool)
    return HeadObs(
        view_id=view_id,
        mask=mask,
        R=np.asarray(cam["R"], dtype=np.float64),
        t=np.asarray(cam["t"], dtype=np.float64),
        f=float(cam["f"]) * s,
        cx=float(cam["cx"]) * s,
        cy=float(cam["cy"]) * s,
    )


# ---------------------------------------------------------------- saç hacmi çözücüsü

@lru_cache(maxsize=1)
def _face_idx() -> np.ndarray:
    """FLAME yüz bölgesi köşeleri: IoU yalnız bunların izdüşümünün üstündeki satırlarda ölçülür."""
    with open(MASKS_PKL, "rb") as fh:
        idx = np.asarray(pickle.load(fh, encoding="latin1")["face"], dtype=np.int64)
    idx.setflags(write=False)
    return idx


@lru_cache(maxsize=1)
def _scalp_laplacian():
    """Kafa derisi köşelerinde düzgün Laplace (şablon topolojisi; dış komşular 0)."""
    v, f = load_obj_geometry(DEFAULT_BASE_OBJ)
    return _laplacian(f.astype(np.int64), scalp_weights()[0], len(v))


@lru_cache(maxsize=1)
def _scalp_adjacency():
    """Kafa derisi grafiği (yerel numaralar, kendisi hariç): Laplace'ın köşegen dışı dolu girdileri."""
    A = (_scalp_laplacian() != 0).astype(np.int8).tolil()
    A.setdiag(0)
    return A.tocsr()


def _saturation_exclude(delta: np.ndarray, k: int | None = None) -> np.ndarray:
    """Tavana dayanan köşeler (δ ≥ SAT_FRAC · MAX_MM) ve kafa derisi grafiğinde k halka komşuları (bool)."""
    k = SAT_RING if k is None else k
    m = np.asarray(delta) >= SAT_FRAC * MAX_MM / 1000.0
    A = _scalp_adjacency()
    for _ in range(k):
        m = m | ((A @ m.astype(np.int8)) > 0)
    return m


def _roughness_mm(delta: np.ndarray, L, exclude_mask: np.ndarray) -> float:
    """Çözülen alanın pürüzü: max |L δ| (mm), exclude_mask dışındaki köşelerde; hepsi dışlanırsa 0.
    Tavanın kenarı dışlanır: orada Laplace sınırın kendisinden büyür, buruşmadan değil."""
    lap = np.abs(L @ np.asarray(delta, np.float64)) * 1000.0
    keep = ~np.asarray(exclude_mask, bool)
    return float(lap[keep].max()) if keep.any() else 0.0


def _yaw_deg(R: np.ndarray) -> float:
    """Kamera optik ekseninin yatay düzlemdeki açısı (derece; 0 = karşıdan, + = kişinin solundan)."""
    a = np.asarray(R, np.float64)[2]
    return float(np.degrees(np.arctan2(a[0], -a[2])))


def _spread_deg(yaws: list[float]) -> float:
    """Açılar arasındaki en büyük fark (derece, 360'a sarmalı)."""
    return max((abs((a - b + 180.0) % 360.0 - 180.0) for a, b in combinations(yaws, 2)), default=0.0)


def _yaw_spread(obs: list[HeadObs]) -> float:
    return _spread_deg([_yaw_deg(o.R) for o in obs])


def _sdf(mask: np.ndarray) -> np.ndarray:
    """İşaretli uzaklık (px, dışarısı +), sınır piksel arasında 0 olacak biçimde yarım piksel düzeltmeli.
    Görüntü dışı arka plan sayılır: kadraja sığmayan baş kenarın ötesine şişirilmez."""
    m = cv2.copyMakeBorder(mask.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    d_out = cv2.distanceTransform(1 - m, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
    d_in = cv2.distanceTransform(m, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
    return np.where(mask, 0.5 - d_in, d_out - 0.5).astype(np.float32)


def _render_mask(verts_px: np.ndarray, z: np.ndarray, faces: np.ndarray, wh: tuple[int, int]) -> np.ndarray:
    """İzdüşmüş mesh'in ikili maskesi: kameranın önündeki üçgenlerin birleşimi (silhouette.render_mask
    imzası). silhouette.render_mask tüm üçgenleri tek fillPoly çağrısında çift-tek kuralıyla doldurur;
    üst üste binen üçgenler (başın önü ile arkası) birbirini siler, maske delik delik olur. Burada her
    üçgen ayrı doldurulur (aynı 2 bit alt piksel)."""
    m = np.zeros((wh[1], wh[0]), np.uint8)
    ok = (z[faces] > 0).all(1)
    for tri in np.round(verts_px[faces[ok]] * 4).astype(np.int32):
        cv2.fillConvexPoly(m, tri, 1, cv2.LINE_8, 2)
    return m.astype(bool)


def _bilinear(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    h, w = img.shape
    x0 = np.clip(np.floor(x).astype(np.int64), 0, w - 2)
    y0 = np.clip(np.floor(y).astype(np.int64), 0, h - 2)
    fx = np.clip(x - x0, 0.0, 1.0)
    fy = np.clip(y - y0, 0.0, 1.0)
    return ((img[y0, x0] * (1 - fx) + img[y0, x0 + 1] * fx) * (1 - fy)
            + (img[y0 + 1, x0] * (1 - fx) + img[y0 + 1, x0 + 1] * fx) * fy)


@dataclass
class _View:
    obs: HeadObs
    sdf: np.ndarray
    gx: np.ndarray
    gy: np.ndarray

    def project(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pc = X @ np.asarray(self.obs.R, np.float64).T + np.asarray(self.obs.t, np.float64)
        return pc, self.obs.f * pc[:, :2] / pc[:, 2:3] + np.array([self.obs.cx, self.obs.cy])

    def render(self, X: np.ndarray, faces: np.ndarray, data_vid: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Model maskesi, yalnız alın üstü ve veri köşelerinin satırları için: kameraya dönük üçgenler
        (kapalı yüzeyde birleşimleri tüm üçgenlerinkiyle aynı) ve en üst köşesi veri köşelerinin en alt
        satırının (+ pay) üstünde kalanlar. Altta eksik kalan maske ne IoU'ya ne siluet seçimine girer."""
        pc, p = self.project(X)
        h, w = self.obs.mask.shape
        tri = pc[faces]
        front = np.einsum("ij,ij->i", np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), tri[:, 0]) < 0
        row_max = max(p[data_vid, 1].max(), p[_face_idx(), 1].min()) + 4 * EDGE_PX
        keep = front & (p[faces, 1].min(1) <= row_max)
        return pc, p, _render_mask(p, pc[:, 2], faces[keep], (w, h))

    def iou_top(self, model: np.ndarray, p: np.ndarray) -> float:
        """Alın üstü satırlarda (yüz köşelerinin en üst izdüşüm satırının üstü) model/gözlem IoU'su."""
        top = int(np.clip(np.round(p[_face_idx(), 1].min()), 0, model.shape[0]))
        a, b = model[:top], self.obs.mask[:top]
        union = np.count_nonzero(a | b)
        return 1.0 if union == 0 else np.count_nonzero(a & b) / union


_K3 = np.ones((3, 3), np.uint8)
_K_EDGE = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * EDGE_PX + 1, 2 * EDGE_PX + 1))


def _data_rows(view: _View, pc, p, model, nrm_c, sel, n_dir, w, delta):
    """Bir görünümün siluet satırları: (yerel köşe no, a, b), mm ölçeğinde. sel: aday kafa derisi köşeleri."""
    h, wd = model.shape
    m8 = model.astype(np.uint8)
    near = cv2.dilate(m8 - cv2.erode(m8, _K3), _K_EDGE).astype(bool)   # model kenarına ≤ EDGE_PX
    pc_s, p_s = pc[sel], p[sel]
    vdir = -pc_s / np.linalg.norm(pc_s, axis=1, keepdims=True)
    ndotv = np.einsum("ij,ij->i", nrm_c[sel] @ np.asarray(view.obs.R, np.float64).T, vdir)
    inside = (p_s[:, 0] >= 0) & (p_s[:, 0] <= wd - 1) & (p_s[:, 1] >= 0) & (p_s[:, 1] <= h - 1) & (pc_s[:, 2] > 0)
    ix = np.clip(np.round(p_s[:, 0]).astype(np.int64), 0, wd - 1)
    iy = np.clip(np.round(p_s[:, 1]).astype(np.int64), 0, h - 1)
    ok = inside & (np.abs(ndotv) < SIL_NDOTV) & near[iy, ix]
    loc = np.flatnonzero(sel)[ok]
    if len(loc) == 0:
        return loc, np.zeros(0), np.zeros(0)
    pc_s, p_s = pc_s[ok], p_s[ok]
    z = pc_s[:, 2]
    # analitik perspektif türevi: dp/dδ = f/z (r_xy − (pc_xy / z) r_z), r = R (w n)
    r = (w[loc, None] * n_dir[loc]) @ np.asarray(view.obs.R, np.float64).T
    dp = view.obs.f / z[:, None] * (r[:, :2] - pc_s[:, :2] / z[:, None] * r[:, 2:3])
    g = np.stack([_bilinear(view.gx, p_s[:, 0], p_s[:, 1]), _bilinear(view.gy, p_s[:, 0], p_s[:, 1])], 1)
    s_obs = _bilinear(view.sdf, p_s[:, 0], p_s[:, 1])
    # Köşenin kendi model siluetine uzaklığı (≤ 0; tam siluet köşesinde ≈ 0). Kenara EDGE_PX yakın ama
    # siluetin biraz içindeki köşe gözlenen kenara değil, aynı uzaklıkta içeriye çekilir; yoksa baş
    # her yerde ~1 px fazla şişer. Model kenarı köşeyle birlikte kaydığı için bu fark sabit alınır.
    ys, xs = iy[ok], ix[ok]
    y0, x0 = max(0, ys.min() - 3 * EDGE_PX), max(0, xs.min() - 3 * EDGE_PX)
    crop = model[y0:ys.max() + 3 * EDGE_PX + 1, x0:xs.max() + 3 * EDGE_PX + 1]
    s_model = _bilinear(_sdf(crop), p_s[:, 0] - x0, p_s[:, 1] - y0)
    mm_per_px = z / view.obs.f * 1000.0
    a = np.einsum("ij,ij->i", g, dp) * mm_per_px          # mm / m
    res = -(s_obs - s_model) * mm_per_px                    # mm
    keep = np.abs(res) <= TRIM_MM
    # toplam δ için: a (δ − δ_güncel) = res  →  a δ = a δ_güncel + res
    return loc[keep], a[keep], (a * delta[loc] + res)[keep]


def inflate_scalp(verts: np.ndarray, faces: np.ndarray, obs: list[HeadObs],
                  force: bool = False) -> tuple[np.ndarray, dict]:
    """Kafa derisini gözlenen baş siluetine kadar dışa şişirir. Döner: (yeni köşeler (5023, 3), rapor).

    Kapılar: yaw'ları en az MIN_YAW_SPREAD farklı en az 2 görünüm yoksa ya da siluet verisi yoksa giriş
    köşeleri aynen döner. Kalite kapıları: alın üstü ortalama IoU kazancı MIN_IOU_GAIN'den azsa ya da
    çözülen alanın pürüzü lap_mm MAX_LAP_MM'yi aşarsa da aynen döner; force=True ise aday yine uygulanır
    (forced=True, kapının kararı `gate`'te). lap_mm = max |L δ| (w'siz), tavana dayanan köşeler
    (δ ≥ SAT_FRAC · MAX_MM) ve SAT_RING halka komşuları hariç: tavanın kenarı düzgün kalın saçta da
    basamak yapar, buruşma değildir. capped: tavana dayanan köşe var mı, capped_frac: kafa derisi
    köşelerinin ne kadarı. lap_applied_mm = max |L (w δ)| yalnız bilgi içindir: w kafa derisi kenarında
    bir kenar boyunda 0'dan 1'e çıktığı için düzgün ama hacimli saçta da büyür. applied False ise
    sayısal alanlar (max_mm, mean_mm, lap_mm, lap_applied_mm, capped, iou_after) reddedilen adayı
    anlatır, dönen köşeleri değil."""
    out = np.array(verts, copy=True)
    views = [o for o in obs if o.mask.any() and not o.mask.all()]
    rep = {"applied": False, "reason": "", "views": len(views), "iou_before": [], "iou_after": [],
           "max_mm": 0.0, "mean_mm": 0.0, "lap_mm": 0.0, "lap_applied_mm": 0.0,
           "capped": False, "capped_frac": 0.0, "forced": False, "gate": ""}
    if len(views) < 2 or _yaw_spread(views) < MIN_YAW_SPREAD:
        rep["reason"] = "en az iki farklı açıdan görünüm gerekli"
        return out, rep

    vv = []
    for o in views:
        sdf = _sdf(o.mask)
        gy, gx = np.gradient(sdf)
        vv.append(_View(o, sdf, gx, gy))
    idx, w = scalp_weights()
    w = np.array(w, dtype=np.float64)
    n = len(idx)
    V = np.asarray(verts, dtype=np.float64)
    faces = np.asarray(faces)
    # normaller float32 köşeden (sonuç zaten float32; float64 girişte np.add.at 4 kat yavaş)
    n_dir = compute_vertex_normals(V.astype(np.float32), faces)[idx].astype(np.float64)   # yön (sabit)
    L = _scalp_laplacian()
    reg = vstack([np.sqrt(LAMBDA_LAP) * 1000.0 * L, np.sqrt(MU) * 1000.0 * identity(n)])   # δ m → mm
    cand = (w > _W_MIN) & (load_obj_geometry(DEFAULT_BASE_OBJ)[0][idx, 1] > HAIR_DATA_MIN_Y)
    data_vid = idx[cand]

    delta = np.zeros(n)
    for it in range(ITERS):
        Vc = V.copy()
        Vc[idx] += (w * delta)[:, None] * n_dir
        nrm_c = compute_vertex_normals(Vc.astype(np.float32), faces)[idx].astype(np.float64)  # siluet seçimi
        cols, a, b = [], [], []
        for view in vv:
            pc, p, model = view.render(Vc, faces, data_vid)
            if it == 0:
                rep["iou_before"].append(float(view.iou_top(model, p)))
            c_k, a_k, b_k = _data_rows(view, pc[idx], p[idx], model, nrm_c, cand, n_dir, w, delta)
            cols.append(c_k)
            a.append(a_k)
            b.append(b_k)
        cols, a, b = np.concatenate(cols), np.concatenate(a), np.concatenate(b)
        if len(cols) == 0:
            if it == 0:
                rep["reason"] = "siluet verisi yok"
                return out, rep
            break
        A = vstack([coo_matrix((a, (np.arange(len(cols)), cols)), shape=(len(cols), n)), reg]).tocsr()
        # tol: δ'nin çoğu 0 sınırındayken (kel baş) TRF varsayılan tol ile 100 yinelemede ~0,6 sn sürünür;
        # 1e-4 kesin (BVLS) çözümden ≤ 0,04 mm farklı. Sınır içi çözümde (saçlı baş) ilk adımda döner.
        sol = lsq_linear(A, np.concatenate([b, np.zeros(2 * n)]), bounds=(0.0, MAX_MM / 1000.0),
                         method="trf", lsmr_tol="auto", tol=LSQ_TOL)
        step_mm = np.abs(sol.x - delta).max() * 1000.0
        delta = sol.x
        if step_mm < CONV_MM:      # yakınsadı: yeniden doğrusallaştırma aynı çözümü verir
            break

    disp = w * delta                                       # uygulanan yer değiştirme büyüklüğü (m)
    Vn = V.copy()
    Vn[idx] += disp[:, None] * n_dir
    for view in vv:
        _, p, model = view.render(Vn, faces, data_vid)
        rep["iou_after"].append(float(view.iou_top(model, p)))
    gain = float(np.mean(np.subtract(rep["iou_after"], rep["iou_before"])))
    sat = _saturation_exclude(delta, k=0)
    rep.update(max_mm=float(disp.max() * 1000.0), mean_mm=float(disp.mean() * 1000.0),
               lap_mm=_roughness_mm(delta, L, _saturation_exclude(delta)),
               lap_applied_mm=float(np.abs(L @ disp).max() * 1000.0),
               capped=bool(sat.any()), capped_frac=float(sat.mean()))
    if gain < MIN_IOU_GAIN:
        rep["gate"] = f"alın üstü IoU kazancı yetersiz ({gain:.4f} < {MIN_IOU_GAIN})"
    elif rep["lap_mm"] > MAX_LAP_MM:
        rep["gate"] = f"Laplace {rep['lap_mm']:.2f} mm > {MAX_LAP_MM} mm (buruşma)"
    if rep["gate"] and not force:
        rep["reason"] = rep["gate"]
        return out, rep
    rep["forced"] = bool(rep["gate"])
    out[idx] = Vn[idx]
    rep["applied"] = True
    return out, rep


# ---------------------------------------------------------------- akışa bağlama

log = logging.getLogger("burun.hair")


def _pick_views(geometry, views):
    """(View, kamera) çiftleri: önce fotoğraflar (ön ilk, sonra |yaw| büyükten), 2'den azsa video kareleriyle
    3'e tamamlanır: her adımda kamera yaw açıklığını en çok büyüten (tam dereceye yuvarlı), eşitse en keskin."""
    by_idx = {v.index: v for v in views}
    pairs = [(by_idx[c["view_index"]], c) for c in geometry.cameras if c.get("view_index") in by_idx]
    pairs = [(v, c) for v, c in pairs if v.image is not None]
    imgs = [(v, c) for v, c in pairs if v.kind == "image"]
    imgs.sort(key=lambda p: (not (p[0].slot == "front"), -abs(p[0].yaw or 0.0)))
    if imgs and imgs[0][0].slot != "front":  # ön yoksa en küçük |yaw| ilk
        front = min(imgs, key=lambda p: abs(p[0].yaw or 0.0))
        imgs.remove(front)
        imgs.insert(0, front)
    chosen = imgs[:MAX_VIEWS]
    if len(chosen) < 2:
        frames = [p for p in pairs if p[0].kind == "frame"]
        while len(chosen) < 3 and frames:
            yaws = [_yaw_deg(c["R"]) for _, c in chosen]
            base = _spread_deg(yaws)
            best = min(frames, key=lambda p: (-round(_spread_deg(yaws + [_yaw_deg(p[1]["R"])]) - base),
                                              -float((p[0].qc or {}).get("sharpness") or 0.0)))
            frames.remove(best)
            chosen.append(best)
    return chosen


def refine_hair(geometry, views, ctx):
    """Kafa derisini baş siluetine şişirir; `geometry.vertices` yerinde değişir, rapor `metrics["hair"]`.
    Varsayılan KAPALI (2026-12-06: yuz-tuna'da uygulanınca burun ince ayarı kötüleşti, docs/A-geometri.md).
    BURUN_HAIR=1 açar; BURUN_HAIR=force kalite kapılarına (IoU kazancı, pürüz) takılan adayı yine uygular."""
    t0 = time.perf_counter()

    def skip(reason, **extra):
        geometry.metrics["hair"] = {"applied": False, "reason": reason, **extra}
        return geometry

    mode = os.environ.get("BURUN_HAIR")
    if mode not in ("1", "force"):
        return skip("kapalı (varsayılan; açmak için BURUN_HAIR=1)" if mode is None else f"kapalı (BURUN_HAIR={mode})")
    if ctx.safe_mode:
        return skip("güvenli mod")
    if not silhouette.available():
        return skip("segmentasyon modeli yok")
    if not geometry.cameras:
        return skip("kamera yok")
    try:
        chosen = _pick_views(geometry, views)
        # açı kapısı segmentasyondan önce, kamera dönüşlerinden: geçemeyecek görünüme ~100 ms harcanmaz
        if len(chosen) < 2 or _spread_deg([_yaw_deg(c["R"]) for _, c in chosen]) < MIN_YAW_SPREAD:
            return skip("en az iki farklı açıdan görünüm gerekli", views=len(chosen),
                        ms=round((time.perf_counter() - t0) * 1000, 1))
        obs = [observe_head(f"{v.index}", v.image, c) for v, c in chosen]
        new_v, rep = inflate_scalp(geometry.vertices, geometry.faces, obs,
                                   force=os.environ.get("BURUN_HAIR") == "force")
        geometry.vertices = new_v
        rep["ms"] = round((time.perf_counter() - t0) * 1000, 1)
        geometry.metrics["hair"] = rep
    except Exception as exc:  # saç yüzünden oturtma asla düşmez
        log.warning("saç hacmi atlandı: %s: %s", type(exc).__name__, exc)
        return skip(f"{type(exc).__name__}: {exc}")
    return geometry
