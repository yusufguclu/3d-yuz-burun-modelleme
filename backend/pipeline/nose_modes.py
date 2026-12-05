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

N_MODES = 25
LAMBDA_ALPHA = 4.0        # mm² / α² (öncül)
W_PROFILE = 1.0
W_LANDMARK = 1.0
ALPHA_MAX = 3.0           # |α_k| bu kadar (σ) ile sınırlı: burun makul kalır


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
    from . import nose_contour
    from .nose_free import _jac_profile

    use_edge = nose_contour.enabled()
    edges = nose_contour.local_edges(flame.faces_np, modes.vertices, len(verts)) if use_edge else None
    for it in range(iters + 1):
        v = apply(verts, modes, alpha)
        rows, rhs = [], []
        prof_res = []
        for obs, cam, (y0, y1) in profiles:
            pv = cam.project(v[modes.vertices])
            img = obs.contour[(obs.contour[:, 1] >= y0) & (obs.contour[:, 1] <= y1) & ~obs.border]
            if use_edge:   # siluet üçgen kenarında (nose_contour.py)
                pv, J = _jac_profile(cam, v[modes.vertices])
                ok, xm, a, b, s, k = nose_contour.rows(pv, edges, img[:, 1], obs.direction)
                ga, gb = nose_contour.grads(J, a[ok], b[ok], s[ok], k[ok])
                sc = obs.direction * cam.mm_per_px
                r_mm = (img[ok, 0] - xm[ok]) * sc
                prof_res.extend(r_mm.tolist())
                if it < iters and ok.any():
                    Ba, Bb = modes.basis[:, a[ok]], modes.basis[:, b[ok]]          # (K, m, 3)
                    dx = np.einsum("mc,kmc->mk", ga, Ba) + np.einsum("mc,kmc->mk", gb, Bb)
                    rows.extend(list(np.sqrt(W_PROFILE) * dx * sc))
                    rhs.extend((np.sqrt(W_PROFILE) * r_mm).tolist())
                continue
            for x, y in img:
                near = np.flatnonzero(np.abs(pv[:, 1] - y) < row_tol_px)
                if not len(near):
                    continue
                j = near[np.argmax(pv[near, 0] * obs.direction)]       # bu satırdaki siluet köşesi
                r_mm = (x - pv[j, 0]) * obs.direction * cam.mm_per_px
                prof_res.append(r_mm)
                if it == iters:
                    continue
                vid = modes.vertices[j]
                X0 = v[vid][None]
                p0 = cam.project(X0)[0, 0]
                dx = np.array([(cam.project(X0 + eps * modes.basis[k, j][None])[0, 0] - p0) / eps for k in range(K)])
                rows.append(np.sqrt(W_PROFILE) * dx * obs.direction * cam.mm_per_px)
                rhs.append(np.sqrt(W_PROFILE) * r_mm)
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
        report[f"iter{it}"] = {"profile_mm_mean": float(np.mean(np.abs(prof_res))) if prof_res else None,
                               "profile_mm_signed": float(np.mean(prof_res)) if prof_res else None,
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
