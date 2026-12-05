"""BURUN MODLARI (Kişi A, PLAN 6. bölüm Faz 2 madde 5).

FLAME'in kimlik (şekil) uzayı burun bölgesine daraltılır: burun köşeleri, kenarda 0'a inen ağırlıkla
çarpılıp SVD alınır → ~25 istatistiksel burun modu. Deformasyon yalnız burun bölgesinde:
D_k = w ⊙ (S_burun · v_k). β donuk kalır; mod katsayıları α (öncül ‖α‖²; β ~ N(0, 1) olduğundan
birim vektöre izdüşüm de ~N(0, 1)) veri terimlerine oturtulur:
- Profil siluetı: burun bandında fotoğraf konturu ile model siluet köşesinin yatay farkı (mm).
- Burun noktaları: oturtma kameralarında burun noktalarının yeniden izdüşümü (mm) — önden genişlik bozulmasın.
Doğrusal en küçük kareler; siluet köşeleri her yinelemede yeniden seçilir.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

N_MODES = 50
LAMBDA_ALPHA = 2.0        # mm² / α² (öncül)
W_PROFILE = 1.3
W_LANDMARK = 1.0
ALPHA_MAX = 4.5           # |α_k| bu kadar (σ) ile sınırlı: belirgin kemer ve uç da otursun


@dataclass
class NoseModes:
    vertices: np.ndarray   # (Nn,) burun köşe numaraları
    basis: np.ndarray      # (K, Nn, 3) m, birim α başına yer değiştirme
    sigma: np.ndarray      # (K,) tekil değerler (bilgi)


def build(flame, n_modes: int = N_MODES) -> NoseModes:
    idx = flame.nose_vertices
    w = flame.nose_weights.astype(np.float64)
    s = flame.shapedirs.cpu().numpy()[idx].astype(np.float64)          # (Nn, 3, 300)
    a = (s * w[:, None, None]).reshape(-1, s.shape[-1])                 # (Nn*3, 300)
    _, sig, vt = np.linalg.svd(a, full_matrices=False)
    basis = np.einsum("nck,mk->mnc", s, vt[:n_modes]) * w[None, :, None]
    return NoseModes(idx, basis.astype(np.float64), sig[:n_modes])


def apply(verts: np.ndarray, modes: NoseModes, alpha: np.ndarray) -> np.ndarray:
    out = verts.copy()
    out[modes.vertices] += np.einsum("k,knc->nc", alpha, modes.basis)
    return out


def _project_cam(cam: dict, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    R, t = np.asarray(cam["R"]), np.asarray(cam["t"])
    pc = X @ R.T + t
    return cam["f"] * pc[:, :2] / pc[:, 2:3] + np.array([cam["cx"], cam["cy"]]), pc[:, 2]


def fit(verts: np.ndarray, modes: NoseModes, profiles: list, landmark_views: list, flame,
        iters: int = 6, row_tol_px: float = 2.5) -> tuple[np.ndarray, dict]:
    """α'yı oturtur. profiles: [(ProfileObs, ProfileCamera, (y0, y1) burun bandı satırları)];
    landmark_views: [(cam dict, pts_px (478, 2))] (oturtma kameraları). Döner: (α, rapor)."""
    K = len(modes.sigma)
    alpha = np.zeros(K)
    lmk_f = flame.faces_np[flame.lmk.faces]
    lmk_b = flame.lmk.bary
    nose_l = np.flatnonzero(flame.lmk.is_nose)
    nose_set = {int(v): i for i, v in enumerate(modes.vertices)}
    eps = 1e-4
    report = {}
    for it in range(iters + 1):
        v = apply(verts, modes, alpha)
        rows, rhs = [], []
        prof_res, prof_w = [], []
        for obs, cam, (y0, y1) in profiles:
            w_obs = float(getattr(obs, "weight", 1.0))
            w_p = np.sqrt(W_PROFILE * w_obs)
            pv = cam.project(v[modes.vertices])
            img = obs.contour[(obs.contour[:, 1] >= y0) & (obs.contour[:, 1] <= y1) & ~obs.border]
            for x, y in img:
                near = np.flatnonzero(np.abs(pv[:, 1] - y) < row_tol_px)
                if not len(near):
                    continue
                j = near[np.argmax(pv[near, 0] * obs.direction)]       # bu satırdaki siluet köşesi
                r_mm = (x - pv[j, 0]) * obs.direction * cam.mm_per_px
                prof_res.append(r_mm)
                prof_w.append(w_obs)
                if it == iters:
                    continue
                vid = modes.vertices[j]
                X0 = v[vid][None]
                p0 = cam.project(X0)[0, 0]
                dx = np.array([(cam.project(X0 + eps * modes.basis[k, j][None])[0, 0] - p0) / eps for k in range(K)])
                rows.append(w_p * dx * obs.direction * cam.mm_per_px)
                rhs.append(w_p * r_mm)
        lmk_res = []
        for cam, pts in landmark_views:
            P = (v[lmk_f[nose_l]] * lmk_b[nose_l][..., None]).sum(1)
            p0, z = _project_cam(cam, P)
            mm = z / cam["f"] * 1000.0
            r = (pts[flame.lmk.mp_ids[nose_l]] - p0) * mm[:, None]
            lmk_res.extend(np.linalg.norm(r, axis=1).tolist())
            if it == iters:
                continue
            for li, l in enumerate(nose_l):
                tri = lmk_f[l]
                J = np.zeros((2, K))
                for corner, b in zip(tri, lmk_b[l]):
                    j = nose_set.get(int(corner))
                    if j is None:
                        continue
                    for k in range(K):
                        d = (_project_cam(cam, (P[li] + eps * b * modes.basis[k, j])[None])[0][0] - p0[li]) / eps
                        J[:, k] += d
                for a_ in range(2):
                    rows.append(np.sqrt(W_LANDMARK) * J[a_] * mm[li])
                    rhs.append(np.sqrt(W_LANDMARK) * r[li, a_])
        w_sum = float(np.sum(prof_w)) if prof_w else 0.0
        report[f"iter{it}"] = {"profile_mm_mean": float(np.average(np.abs(prof_res), weights=prof_w)) if w_sum > 0 else None,
                               "profile_mm_signed": float(np.average(prof_res, weights=prof_w)) if w_sum > 0 else None,
                               "landmark_mm_mean": float(np.mean(lmk_res)) if lmk_res else None,
                               "alpha_norm": float(np.linalg.norm(alpha))}
        if it == iters or not rows:
            break
        A = np.asarray(rows)
        b = np.asarray(rhs)
        # Gauss-Newton: (AᵀA + λI) Δ = Aᵀ b − λ α
        delta = np.linalg.solve(A.T @ A + LAMBDA_ALPHA * np.eye(K), A.T @ b - LAMBDA_ALPHA * alpha)
        alpha = np.clip(alpha + delta, -ALPHA_MAX, ALPHA_MAX)
    return alpha, report
