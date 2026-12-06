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
    n_clinical: int = 0    # öndeki pürüzsüz klinik tip/köprü mod sayısı


def _c2_bump(u: np.ndarray) -> np.ndarray:
    t = np.clip(u, 0.0, 1.0)
    return np.where(u >= 1.0, 0.0, (1.0 - t * t) ** 2)


def _smoothstep01(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    t = np.clip((x - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _clinical_modes(v_ref: np.ndarray, flame, anchors: dict[str, int] | None) -> tuple[np.ndarray, np.ndarray]:
    """Düzgün C² lokal klinik burun ucu/kolumella/supratip modları (m)."""
    idx = flame.nose_vertices
    if not anchors:
        return np.zeros((0, len(idx), 3), np.float64), np.zeros(0, np.float64)
    vid_tip = anchors.get("pronasale")
    vid_sub = anchors.get("subnasale")
    vid_nas = anchors.get("nasion")
    if vid_tip is None or vid_sub is None or vid_nas is None:
        return np.zeros((0, len(idx), 3), np.float64), np.zeros(0, np.float64)

    w = flame.nose_weights.astype(np.float64)
    pts = v_ref[idx].astype(np.float64)
    p_tip = v_ref[int(vid_tip)].astype(np.float64)
    p_sub = v_ref[int(vid_sub)].astype(np.float64)
    p_nas = v_ref[int(vid_nas)].astype(np.float64)

    vid_lip = anchors.get("labrale_superius")
    lip_y = float(v_ref[int(vid_lip), 1]) if vid_lip is not None else float(p_sub[1] - 0.011)
    lip_guard = _smoothstep01(pts[:, 1], lip_y + 0.002, float(p_sub[1]) - 0.001)
    nas_guard = _smoothstep01(-pts[:, 1], -(float(p_nas[1]) - 0.012), -(float(p_nas[1]) + 0.004))

    def _ell(center: np.ndarray, radii: tuple[float, float, float]) -> np.ndarray:
        r = np.asarray(radii, np.float64)[None, :]
        return _c2_bump(np.linalg.norm((pts - center[None, :]) / r, axis=1))

    # 1) tip_projection (+Z, 2.5 mm/birim)
    e_proj = w * _ell(p_tip, (0.018, 0.017, 0.020)) * _smoothstep01(pts[:, 1], float(p_sub[1]) - 0.004, float(p_sub[1]) + 0.002)
    m_proj = e_proj[:, None] * np.array([0.0, 0.0, 0.0025], np.float64)[None, :]

    # 2) tip_rotation (subnasale ekseninde +X etrafında dönüş; + yukarı, - sarkma; ~8°/birim)
    rel = pts - p_sub[None, :]
    tan_rot = np.stack([np.zeros_like(rel[:, 0]), rel[:, 2], -rel[:, 1]], axis=1)
    arm = max(float(np.linalg.norm(p_tip - p_sub)), 0.015)
    e_rot = w * _ell(p_tip, (0.019, 0.019, 0.022)) * lip_guard
    m_rot = e_rot[:, None] * tan_rot * (0.0025 / arm)

    # 3) columella (infratip / kolumella dikey yüksekliği +Y, 2.5 mm/birim)
    p_col = 0.55 * p_sub + 0.45 * p_tip
    e_col = w * _ell(p_col, (0.013, 0.013, 0.016)) * lip_guard
    m_col = e_col[:, None] * np.array([0.0, 0.0025, 0.0], np.float64)[None, :]

    # 4) nose_length (nasion -> pronasale ekseninde uzama/kısalma, 2.5 mm/birim)
    u_len = p_tip - p_nas
    u_len = u_len / max(float(np.linalg.norm(u_len)), 1e-6)
    e_len = w * _ell(0.75 * p_tip + 0.25 * p_sub, (0.019, 0.020, 0.022)) * lip_guard * nas_guard
    m_len = e_len[:, None] * (u_len * 0.0025)[None, :]

    # 5) supratip (+Z dolgunluk/çöküntü, 2.0 mm/birim)
    p_sup = 0.22 * p_nas + 0.78 * p_tip
    e_sup = w * _ell(p_sup, (0.012, 0.011, 0.014)) * lip_guard * nas_guard
    m_sup = e_sup[:, None] * np.array([0.0, 0.0, 0.0020], np.float64)[None, :]

    basis = np.stack([m_proj, m_rot, m_col, m_len, m_sup], axis=0).astype(np.float64)
    return basis, np.full(5, 1.0, np.float64)


def build(flame, n_modes: int = N_MODES, v_ref: np.ndarray | None = None,
          anchors: dict[str, int] | None = None) -> NoseModes:
    idx = flame.nose_vertices
    w = flame.nose_weights.astype(np.float64)
    s = flame.shapedirs.cpu().numpy()[idx].astype(np.float64)          # (Nn, 3, 300)
    a = (s * w[:, None, None]).reshape(-1, s.shape[-1])                 # (Nn*3, 300)
    _, sig, vt = np.linalg.svd(a, full_matrices=False)
    pca_basis = np.einsum("nck,mk->mnc", s, vt[:n_modes]) * w[None, :, None]
    pca_sig = sig[:n_modes].astype(np.float64)
    if v_ref is not None and anchors:
        clin_b, clin_s = _clinical_modes(v_ref, flame, anchors)
        if len(clin_b):
            basis = np.concatenate([clin_b, pca_basis], axis=0).astype(np.float64)
            sig_all = np.concatenate([clin_s, pca_sig], axis=0)
            return NoseModes(idx, basis, sig_all, n_clinical=len(clin_b))
    return NoseModes(idx, pca_basis.astype(np.float64), pca_sig, n_clinical=0)


def apply(verts: np.ndarray, modes: NoseModes, alpha: np.ndarray) -> np.ndarray:
    out = verts.copy()
    out[modes.vertices] += np.einsum("k,knc->nc", alpha, modes.basis)
    return out


def fit(verts: np.ndarray, modes: NoseModes, profiles: list, landmark_views: list, flame,
        iters: int = 6, row_tol_px: float = 2.5,
        ray_profiles: list | None = None, subnasale_vid: int | None = None) -> tuple[np.ndarray, dict]:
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

    nc = int(getattr(modes, "n_clinical", 0))
    has_ray = bool(ray_profiles)
    strong_ray = any(float(getattr(r[4], "weight", r[4])) >= 0.45 for r in (ray_profiles or ()))
    sig = np.maximum(modes.sigma, 1e-8)
    reg_diag = np.empty(K, dtype=np.float64)
    if nc > 0:
        reg_diag[:nc] = 0.25 if strong_ray else (0.9 if has_ray else 2.5)
    if K > nc:
        s_pca = sig[nc:]
        if strong_ray:
            reg_diag[nc:] = 1.4 * np.clip((s_pca[0] / s_pca) ** 0.70, 1.0, 10.0)
        elif has_ray:
            reg_diag[nc:] = 1.9 * np.clip((s_pca[0] / s_pca) ** 0.75, 1.0, 12.0)
        else:
            reg_diag[nc:] = 2.2 * np.clip((s_pca[0] / s_pca) ** 0.80, 1.0, 14.0)

    has_prof = has_ray
    j_sub = nose_set.get(int(subnasale_vid)) if (subnasale_vid is not None and has_ray) else None
    n_lviews = len(landmark_views)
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

        for item_r in (ray_profiles or ()):
            _, q_u, nrm_u, cam_r, w_src = item_r
            if len(q_u) == 0:
                continue
            w_u = float(getattr(w_src, "weight", w_src)) * 1.5
            w_r = np.sqrt(W_PROFILE * w_u)
            pv, J_v = nose_contour.jac_profile(cam_r, v[modes.vertices])
            max_d = 18.0 if not cam_r.mm_per_px else min(28.0, max(16.0, 7.5 / cam_r.mm_per_px))
            ok, t_r, a, b_e, s_r, k_r = nose_contour.normal_rays(pv, edges, q_u, nrm_u, max_dist_px=max_d)
            if not ok.any():
                continue
            a, b_e, s_r, k_r = a[ok], b_e[ok], s_r[ok], k_r[ok]
            r_mm = -t_r[ok] * cam_r.mm_per_px
            prof_res.extend(r_mm.tolist())
            prof_w.extend([w_u] * len(r_mm))
            if it == iters:
                continue
            ga, gb = nose_contour.normal_grads(J_v, a, b_e, s_r, k_r, nrm_u[ok])
            dt_alpha = (
                np.einsum("mc,kmc->mk", ga, modes.basis[:, a, :])
                + np.einsum("mc,kmc->mk", gb, modes.basis[:, b_e, :])
            )
            A_blocks.append(w_r * dt_alpha * cam_r.mm_per_px)
            b_blocks.append(w_r * r_mm)

        if j_sub is not None:
            w_s = float(np.sqrt(2.5))
            J_sub = modes.basis[:, j_sub, :].T
            A_blocks.append(w_s * (J_sub[1:2] * 1000.0))
            b_blocks.append(w_s * ((verts[int(subnasale_vid), 1:2] - v[int(subnasale_vid), 1:2]) * 1000.0))

        lmk_res, lmk_w = [], []
        for item in landmark_views:
            cam, pts = item[0], item[1]
            kind = item[2] if len(item) >= 3 else "image"
            P = (v[lmk_f[nose_l]] * lmk_b[nose_l][..., None]).sum(1)
            lw = nose_contour.landmark_weights(cam, P, ln, kind=kind)
            vis_idx = np.flatnonzero(lw > 0)
            if not len(vis_idx):
                continue
            lv_scale, ax_s = nose_contour.landmark_axis_scales(cam, P, has_prof, n_lviews)
            if has_ray and not strong_ray:
                ax_s[:, 1] = np.maximum(ax_s[:, 1], 0.35)
            p0, Jl, z = nose_contour.jac_cam(cam, P)
            mm = z / cam["f"] * 1000.0
            r = (pts[flame.lmk.mp_ids[nose_l]] - p0) * mm[:, None]
            lmk_res.extend(np.linalg.norm(r[vis_idx], axis=1).tolist())
            lmk_w.extend((lw[vis_idx] * lv_scale).tolist())
            if it == iters:
                continue
            for li in vis_idx:
                l = nose_l[li]
                wl = np.sqrt(W_LANDMARK * float(lw[li])) * lv_scale
                J_lk = np.zeros((2, K), dtype=np.float64)
                for corner, bc in zip(lmk_f[l], lmk_b[l]):
                    j = nose_set.get(int(corner))
                    if j is not None:
                        J_lk += bc * (Jl[li] @ modes.basis[:, j, :].T)
                if J_lk.any():
                    for a_ in range(2):
                        wa = wl * float(np.sqrt(ax_s[li, a_]))
                        A_blocks.append((wa * J_lk[a_] * mm[li])[None, :])
                        b_blocks.append(np.array([wa * r[li, a_]]))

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
