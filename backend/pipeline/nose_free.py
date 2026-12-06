"""SERBEST BURUN DÜZELTMESİ (Kişi A, PLAN 6. bölüm Faz 2 madde 6) — burun modlarından sonra.

Bilinmeyen: burun köşelerinin 3B yer değiştirmesi δ (Nn × 3); uygulanan Δ = w ⊙ δ (w: burun kenar
ağırlığı, kenarda 0 → yanakla birleşimde basamak yok). Doğrusal en küçük kareler:
  veri:  profil siluetı (burun bandında foto konturu − model siluet köşesi, yatay, mm)
         + oturtma kameralarında burun noktalarının yeniden izdüşümü (mm)
  ceza:  λ_L ‖L Δ‖² (Laplace yumuşaklık, burun buruşmaz) + λ_S ‖Δ‖² (küçüklük)
         + λ_M ‖Δ_v − M Δ_ayna(v)‖² (simetri; M = diag(−1, 1, 1))
Siluet köşeleri her yinelemede yeniden seçilir. Sonra |Δ| ≤ MAX_MM ile kırpılır.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix

LAMBDA_L = 10.0          # ölçüldü: 30 → düzgün ama az oturur, 1 → dikenli (düzgünlük 4,8 mm)
LAMBDA_S = 0.05
LAMBDA_M = 2.0
W_PROFILE = 1.0
W_LANDMARK = 1.0
MAX_MM = 6.0
ITERS = 4

_NOSE_JSON = Path(__file__).resolve().parents[2] / "assets" / "nose_mask.json"


def _mirror(nose_idx: np.ndarray) -> np.ndarray:
    """Yerel ayna indeksleri (nose_mask.json 'mirror' alanından)."""
    d = json.loads(_NOSE_JSON.read_text(encoding="utf-8"))
    loc = {int(v): i for i, v in enumerate(nose_idx)}
    return np.array([loc.get(int(m), i) for i, m in enumerate(d["mirror"])])


def _laplacian(faces: np.ndarray, nose_idx: np.ndarray, n_all: int):
    """Burun köşeleri için düzgün Laplace: (L Δ)_v = Δ_v − ortalama(Δ komşular); dış komşular Δ = 0."""
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    e = np.unique(np.sort(e, 1), axis=0)
    e = np.concatenate([e, e[:, ::-1]])
    loc = -np.ones(n_all, np.int64)
    loc[nose_idx] = np.arange(len(nose_idx))
    a = e[loc[e[:, 0]] >= 0]                         # kaynağı burunda olan kenarlar
    deg = np.bincount(loc[a[:, 0]], minlength=len(nose_idx)).astype(np.float64)
    inside = loc[a[:, 1]] >= 0
    rows = np.concatenate([np.arange(len(nose_idx)), loc[a[inside, 0]]])
    cols = np.concatenate([np.arange(len(nose_idx)), loc[a[inside, 1]]])
    vals = np.concatenate([np.ones(len(nose_idx)), -1.0 / deg[loc[a[inside, 0]]]])
    return coo_matrix((vals, (rows, cols)), shape=(len(nose_idx),) * 2).tocsr()


def _jac_cam(cam: dict, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Oturtma kamerası (dict): piksel izdüşümü, (N, 2, 3) türev, z."""
    R, t = np.asarray(cam["R"]), np.asarray(cam["t"])
    pc = X @ R.T + t
    z = pc[:, 2:3]
    p = cam["f"] * pc[:, :2] / z + np.array([cam["cx"], cam["cy"]])
    J = np.zeros((len(X), 2, 3))
    J[:, 0, 0] = J[:, 1, 1] = 1.0
    J[:, :, 2] = -pc[:, :2] / z
    J = cam["f"] / z[..., None] * J @ R
    return p, J, z[:, 0]


def _jac_profile(cam, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Profil kamerası (perspektif + 2B benzerlik): piksel izdüşümü ve (N, 2, 3) türev."""
    p0, J0, _ = _jac_cam({"R": cam.R, "t": cam.t, "f": cam.f, "cx": cam.cx, "cy": cam.cy}, X)
    s, r2, T = cam.sim
    return s * p0 @ r2.T + T, s * np.einsum("ij,njk->nik", r2, J0)


def fit(verts: np.ndarray, flame, profiles: list, landmark_views: list,
        row_tol_px: float = 2.5) -> tuple[np.ndarray, dict]:
    """Serbest burun düzeltmesi. profiles: [(ProfileObs, ProfileCamera, (y0, y1))];
    landmark_views: [(cam dict, pts_px (478, 2))]. Döner: (yeni köşeler, rapor)."""
    idx = flame.nose_vertices
    w = flame.nose_weights.astype(np.float64)
    n = len(idx)
    L = _laplacian(flame.faces_np, idx, len(verts))
    mir = _mirror(idx)
    loc = {int(v): i for i, v in enumerate(idx)}
    lmk_f = flame.faces_np[flame.lmk.faces]
    lmk_b = flame.lmk.bary
    nose_l = np.flatnonzero(flame.lmk.is_nose)

    # sabit ceza matrisleri (Δ = W δ, W = diag(w) her koordinatta)
    Wd = np.repeat(w, 3)
    L3 = np.kron(L.toarray(), np.eye(3))
    M = np.zeros((3 * n, 3 * n))
    for i, j in enumerate(mir):
        for c, sgn in enumerate((-1.0, 1.0, 1.0)):
            M[3 * i + c, 3 * i + c] += 1.0
            M[3 * i + c, 3 * j + c] -= sgn
    P_pen = (LAMBDA_L * (L3 * Wd).T @ (L3 * Wd) + LAMBDA_S * np.diag(Wd ** 2)
             + LAMBDA_M * (M * Wd).T @ (M * Wd))

    from . import nose_contour

    use_edge = nose_contour.enabled()
    edges = nose_contour.local_edges(flame.faces_np, idx, len(verts)) if use_edge else None
    delta = np.zeros(3 * n)
    report = {}
    for it in range(ITERS + 1):
        D = (Wd * delta).reshape(n, 3)
        v = verts.copy()
        v[idx] += D
        A_rows, b_rows, prof_res, lmk_res = [], [], [], []
        for obs, cam, (y0, y1) in profiles:
            pv, J = _jac_profile(cam, v[idx])
            img = obs.contour[(obs.contour[:, 1] >= y0) & (obs.contour[:, 1] <= y1) & ~obs.border]
            if use_edge:   # siluet üçgen kenarında: satırdaki gerçek yer, türev iki köşeye
                ok, xm, a, b, s, k = nose_contour.rows(pv, edges, img[:, 1], obs.direction)
                ga, gb = nose_contour.grads(J, a[ok], b[ok], s[ok], k[ok])
                sc = obs.direction * cam.mm_per_px
                for x, xmod, aa, bb, gaa, gbb in zip(img[ok, 0], xm[ok], a[ok], b[ok], ga, gb):
                    r = (x - xmod) * sc
                    prof_res.append(r)
                    row = np.zeros(3 * n)
                    row[3 * aa:3 * aa + 3] += gaa * sc * w[aa]
                    row[3 * bb:3 * bb + 3] += gbb * sc * w[bb]
                    A_rows.append(np.sqrt(W_PROFILE) * row)
                    b_rows.append(np.sqrt(W_PROFILE) * r)
                continue
            for x, y in img:
                near = np.flatnonzero(np.abs(pv[:, 1] - y) < row_tol_px)
                if not len(near):
                    continue
                j = near[np.argmax(pv[near, 0] * obs.direction)]
                r = (x - pv[j, 0]) * obs.direction * cam.mm_per_px
                prof_res.append(r)
                row = np.zeros(3 * n)
                row[3 * j:3 * j + 3] = J[j, 0] * obs.direction * cam.mm_per_px * w[j]
                A_rows.append(np.sqrt(W_PROFILE) * row)
                b_rows.append(np.sqrt(W_PROFILE) * r)
        for cam, pts in landmark_views:
            P = (v[lmk_f[nose_l]] * lmk_b[nose_l][..., None]).sum(1)
            p0, Jl, z = _jac_cam(cam, P)
            mm = z / cam["f"] * 1000.0
            r = (pts[flame.lmk.mp_ids[nose_l]] - p0) * mm[:, None]
            lmk_res.extend(np.linalg.norm(r, axis=1).tolist())
            for li, l in enumerate(nose_l):
                for a_ in range(2):
                    row = np.zeros(3 * n)
                    for corner, bc in zip(lmk_f[l], lmk_b[l]):
                        j = loc.get(int(corner))
                        if j is not None:
                            row[3 * j:3 * j + 3] += bc * Jl[li, a_] * mm[li] * w[j]
                    if row.any():
                        A_rows.append(np.sqrt(W_LANDMARK) * row)
                        b_rows.append(np.sqrt(W_LANDMARK) * r[li, a_])
        report[f"iter{it}"] = {"profile_mm_mean": float(np.mean(np.abs(prof_res))) if prof_res else None,
                               "profile_mm_signed": float(np.mean(prof_res)) if prof_res else None,
                               "landmark_mm_mean": float(np.mean(lmk_res)) if lmk_res else None,
                               "max_disp_mm": float(np.linalg.norm(D, axis=1).max() * 1000)}
        if it == ITERS or not A_rows:
            break
        A = np.asarray(A_rows)               # satırlar: mm / m (δ metre, artık mm)
        b = np.asarray(b_rows)
        H = A.T @ A + P_pen * 1e6
        g = A.T @ b - (P_pen * 1e6) @ delta
        delta = delta + np.linalg.solve(H + 1e-9 * np.eye(3 * n), g)
        # |Δ| ≤ MAX_MM
        Dm = (Wd * delta).reshape(n, 3)
        nrm = np.linalg.norm(Dm, axis=1) * 1000
        over = nrm > MAX_MM
        if over.any():
            dd = delta.reshape(n, 3)
            dd[over] *= (MAX_MM / nrm[over])[:, None]
            delta = dd.reshape(-1)
    out = verts.copy()
    out[idx] += (Wd * delta).reshape(n, 3)
    lap = np.linalg.norm(L @ (out[idx] - verts[idx]), axis=1) * 1000
    report["smoothness_mm_max"] = float(lap.max())
    return out, report
