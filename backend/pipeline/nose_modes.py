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

N_MODES = 40
LAMBDA_ALPHA = 1.6        # ana modlarda düşük taban; yüksek frekanslı son modlar tekil değerle bastırılır
W_PROFILE = 1.8
W_LANDMARK = 0.65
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


def fit(verts: np.ndarray, modes: NoseModes, profiles: list, landmark_views: list, flame,
        iters: int = 6, row_tol_px: float = 2.5) -> tuple[np.ndarray, dict]:
    """α'yı oturtur. profiles: [(ProfileObs, ProfileCamera, (y0, y1) burun bandı satırları)];
    landmark_views: [(cam dict, pts_px (478, 2), ...)] (oturtma kameraları). Döner: (α, rapor)."""
    import torch
    from . import nose_contour

    K = len(modes.sigma)
    alpha = np.zeros(K)
    lmk_f = flame.faces_np[flame.lmk.faces]
    lmk_b = flame.lmk.bary
    nose_l = np.flatnonzero(flame.lmk.is_nose)
    nose_set = {int(v): i for i, v in enumerate(modes.vertices)}
    edges = nose_contour.local_edges(flame.faces_np, modes.vertices, len(verts))
    v_n0 = flame.vertex_normals(torch.from_numpy(verts.astype(np.float32))[None])[0].cpu().numpy()
    ln = (v_n0[lmk_f[nose_l]] * lmk_b[nose_l][..., None]).sum(1)
    ln /= np.clip(np.linalg.norm(ln, axis=1, keepdims=True), 1e-8, None)

    sig = np.maximum(modes.sigma, 1e-8)
    reg_diag = LAMBDA_ALPHA * np.clip((sig[0] / sig) ** 0.75, 1.0, 12.0)

    report = {}
    for it in range(iters + 1):
        v = apply(verts, modes, alpha)
        A_blocks, b_blocks = [], []
        prof_res, prof_w = [], []
        for obs, cam, (y0, y1) in profiles:
            w_obs = float(getattr(obs, "weight", 1.0))
            w_p = np.sqrt(W_PROFILE * w_obs)
            pv, J_v = nose_contour.jac_profile(cam, v[modes.vertices])
            img = obs.contour[(obs.contour[:, 1] >= y0) & (obs.contour[:, 1] <= y1) & ~obs.border]
            if not len(img):
                continue
            ok, mx, a, b, s_r, k_r = nose_contour.rows(pv, edges, img[:, 1], obs.direction)
            ok = ok & (np.abs(k_r) <= 2.4)
            if not ok.any():
                continue
            img_ok = img[ok]
            a, b, s_r, k_r = a[ok], b[ok], s_r[ok], k_r[ok]
            r_mm = (img_ok[:, 0] - mx[ok]) * obs.direction * cam.mm_per_px
            prof_res.extend(r_mm.tolist())
            prof_w.extend([w_obs] * len(r_mm))
            if it == iters:
                continue
            ga, gb = nose_contour.grads(J_v, a, b, s_r, k_r)
            dx_alpha = (
                np.einsum("mc,kmc->mk", ga, modes.basis[:, a, :])
                + np.einsum("mc,kmc->mk", gb, modes.basis[:, b, :])
            )
            A_blocks.append(w_p * dx_alpha * obs.direction * cam.mm_per_px)
            b_blocks.append(w_p * r_mm)

        lmk_res, lmk_w = [], []
        for item in landmark_views:
            cam, pts = item[0], item[1]
            kind = item[2] if len(item) >= 3 else "image"
            P = (v[lmk_f[nose_l]] * lmk_b[nose_l][..., None]).sum(1)
            lw = nose_contour.landmark_weights(cam, P, ln, kind=kind)
            vis_idx = np.flatnonzero(lw > 0)
            if not len(vis_idx):
                continue
            p0, Jl, z = nose_contour.jac_cam(cam, P)
            mm = z / cam["f"] * 1000.0
            r = (pts[flame.lmk.mp_ids[nose_l]] - p0) * mm[:, None]
            lmk_res.extend(np.linalg.norm(r[vis_idx], axis=1).tolist())
            lmk_w.extend(lw[vis_idx].tolist())
            if it == iters:
                continue
            for li in vis_idx:
                l = nose_l[li]
                wl = np.sqrt(W_LANDMARK * float(lw[li]))
                J_lk = np.zeros((2, K), dtype=np.float64)
                for corner, bc in zip(lmk_f[l], lmk_b[l]):
                    j = nose_set.get(int(corner))
                    if j is not None:
                        J_lk += bc * (Jl[li] @ modes.basis[:, j, :].T)
                if J_lk.any():
                    A_blocks.append(wl * J_lk * mm[li])
                    b_blocks.append(wl * r[li])

        w_sum = float(np.sum(prof_w)) if prof_w else 0.0
        lw_sum = float(np.sum(lmk_w)) if lmk_w else 0.0
        report[f"iter{it}"] = {
            "profile_mm_mean": float(np.average(np.abs(prof_res), weights=prof_w)) if w_sum > 0 else None,
            "profile_mm_signed": float(np.average(prof_res, weights=prof_w)) if w_sum > 0 else None,
            "landmark_mm_mean": float(np.average(lmk_res, weights=lmk_w)) if lw_sum > 0 else None,
            "alpha_norm": float(np.linalg.norm(alpha)),
        }
        if it == iters or not A_blocks:
            break
        A = np.vstack(A_blocks)
        b = np.concatenate(b_blocks)
        # Gauss-Newton: tekil değere göre ölçeklenmiş düzenlileştirme (yüksek frekanslı tırtıkları önler)
        delta = np.linalg.solve(A.T @ A + np.diag(reg_diag), A.T @ b - reg_diag * alpha)
        alpha = np.clip(alpha + delta, -ALPHA_MAX, ALPHA_MAX)
    return alpha, report
