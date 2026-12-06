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

LAMBDA_L = 18.0          # pürüzsüz Laplace yumuşaklık: segmentasyon basamaklarını ve bıçak kesiklerini önler
LAMBDA_S = 0.05
LAMBDA_M = 2.2
W_PROFILE = 1.4
W_LANDMARK = 0.50
HUBER_PROF_MM = 2.5
HUBER_LMK_MM = 2.0
MAX_MM = 5.0
ITERS = 5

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


def fit(verts: np.ndarray, flame, profiles: list, landmark_views: list,
        row_tol_px: float = 2.5,
        ray_profiles: list | None = None, subnasale_vid: int | None = None) -> tuple[np.ndarray, dict]:
    """Serbest burun düzeltmesi. profiles: [(ProfileObs, ProfileCamera, (y0, y1))];
    landmark_views: [(cam dict, pts_px (478, 2), ...)]. Döner: (yeni köşeler, rapor)."""
    import torch
    from . import nose_contour

    idx = flame.nose_vertices
    w = flame.nose_weights.astype(np.float64)
    n = len(idx)
    L = _laplacian(flame.faces_np, idx, len(verts))
    mir = _mirror(idx)
    loc = {int(v): i for i, v in enumerate(idx)}
    lmk_f = flame.faces_np[flame.lmk.faces]
    lmk_b = flame.lmk.bary
    nose_l = np.flatnonzero(flame.lmk.is_nose)
    edges = nose_contour.local_edges(flame.faces_np, idx, len(verts))
    v_n0 = flame.vertex_normals(torch.from_numpy(verts.astype(np.float32))[None])[0].cpu().numpy()
    ln = (v_n0[lmk_f[nose_l]] * lmk_b[nose_l][..., None]).sum(1)
    ln /= np.clip(np.linalg.norm(ln, axis=1, keepdims=True), 1e-8, None)

    # sabit ceza matrisleri (Δ = W δ, W = diag(w) her koordinatta)
    Wd = np.repeat(w, 3)
    L3 = np.kron(L.toarray(), np.eye(3))
    M = np.zeros((3 * n, 3 * n))
    for i, j in enumerate(mir):
        for c, sgn in enumerate((-1.0, 1.0, 1.0)):
            M[3 * i + c, 3 * i + c] += 1.0
            M[3 * i + c, 3 * j + c] -= sgn
    vn_n = v_n0[idx].astype(np.float64)
    vn_n /= np.clip(np.linalg.norm(vn_n, axis=1, keepdims=True), 1e-8, None)
    T_pen = np.zeros((3 * n, 3 * n), dtype=np.float64)
    for i in range(n):
        ti = np.eye(3) - np.outer(vn_n[i], vn_n[i])
        T_pen[3 * i:3 * i + 3, 3 * i:3 * i + 3] = 0.25 * (w[i] ** 2) * ti
    P_pen = (LAMBDA_L * (L3 * Wd).T @ (L3 * Wd) + LAMBDA_S * np.diag(Wd ** 2)
             + LAMBDA_M * (M * Wd).T @ (M * Wd) + T_pen)
    if subnasale_vid is not None and ray_profiles:
        j_sub = loc.get(int(subnasale_vid))
        if j_sub is not None:
            P_pen[3 * j_sub + 1, 3 * j_sub + 1] += 1.44 * (w[j_sub] ** 2)

    has_prof = bool(ray_profiles)
    strong_ray = any(float(getattr(r[4], "weight", r[4])) >= 0.45 for r in (ray_profiles or ()))
    n_lviews = len(landmark_views)
    delta = np.zeros(3 * n)
    report = {}
    for it in range(ITERS + 1):
        D = (Wd * delta).reshape(n, 3)
        v = verts.copy()
        v[idx] += D
        A_blocks, b_blocks, prof_res, prof_w, lmk_res, lmk_w = [], [], [], [], [], []
        for obs, cam, (y0, y1) in profiles:
            w_obs = float(getattr(obs, "weight", 1.0))
            w_p = np.sqrt(W_PROFILE * w_obs)
            pv, J = nose_contour.jac_profile(cam, v[idx])
            img = obs.contour[(obs.contour[:, 1] >= y0) & (obs.contour[:, 1] <= y1) & ~obs.border]
            if not len(img):
                continue
            ok, mx, a, b_e, s_r, k_r = nose_contour.rows(pv, edges, img[:, 1], obs.direction)
            ok = ok & (np.abs(k_r) <= 2.4)
            if not ok.any():
                continue
            img_ok = img[ok]
            a, b_e, s_r, k_r = a[ok], b_e[ok], s_r[ok], k_r[ok]
            r = (img_ok[:, 0] - mx[ok]) * obs.direction * cam.mm_per_px
            prof_res.extend(r.tolist())
            prof_w.extend([w_obs] * len(r))
            if it == ITERS:
                continue
            hub_p = np.sqrt(np.minimum(1.0, HUBER_PROF_MM / np.maximum(np.abs(r), 1e-6)))
            ga, gb = nose_contour.grads(J, a, b_e, s_r, k_r)
            A_prof = np.zeros((len(r), 3 * n), dtype=np.float64)
            r_idx = np.arange(len(r))
            fac = (w_p * hub_p) * obs.direction * cam.mm_per_px
            A_prof[r_idx, 3 * a] += fac * ga[:, 0] * w[a]
            A_prof[r_idx, 3 * a + 1] += fac * ga[:, 1] * w[a]
            A_prof[r_idx, 3 * a + 2] += fac * ga[:, 2] * w[a]
            A_prof[r_idx, 3 * b_e] += fac * gb[:, 0] * w[b_e]
            A_prof[r_idx, 3 * b_e + 1] += fac * gb[:, 1] * w[b_e]
            A_prof[r_idx, 3 * b_e + 2] += fac * gb[:, 2] * w[b_e]
            A_blocks.append(A_prof)
            b_blocks.append((w_p * hub_p) * r)

        for item_r in (ray_profiles or ()):
            _, q_u, nrm_u, cam_r, w_src = item_r
            if len(q_u) == 0:
                continue
            w_u = float(getattr(w_src, "weight", w_src)) * 1.5
            w_r = np.sqrt(W_PROFILE * w_u)
            pv, J = nose_contour.jac_profile(cam_r, v[idx])
            max_d = 18.0 if not cam_r.mm_per_px else min(28.0, max(16.0, 7.5 / cam_r.mm_per_px))
            ok, t_r, a, b_e, s_r, k_r = nose_contour.normal_rays(pv, edges, q_u, nrm_u, max_dist_px=max_d)
            if not ok.any():
                continue
            a, b_e, s_r, k_r = a[ok], b_e[ok], s_r[ok], k_r[ok]
            r = -t_r[ok] * cam_r.mm_per_px
            prof_res.extend(r.tolist())
            prof_w.extend([w_u] * len(r))
            if it == ITERS:
                continue
            hub_r = np.sqrt(np.minimum(1.0, HUBER_PROF_MM / np.maximum(np.abs(r), 1e-6)))
            ga, gb = nose_contour.normal_grads(J, a, b_e, s_r, k_r, nrm_u[ok])
            A_ray = np.zeros((len(r), 3 * n), dtype=np.float64)
            r_idx = np.arange(len(r))
            fac = (w_r * hub_r) * cam_r.mm_per_px
            A_ray[r_idx, 3 * a] += fac * ga[:, 0] * w[a]
            A_ray[r_idx, 3 * a + 1] += fac * ga[:, 1] * w[a]
            A_ray[r_idx, 3 * a + 2] += fac * ga[:, 2] * w[a]
            A_ray[r_idx, 3 * b_e] += fac * gb[:, 0] * w[b_e]
            A_ray[r_idx, 3 * b_e + 1] += fac * gb[:, 1] * w[b_e]
            A_ray[r_idx, 3 * b_e + 2] += fac * gb[:, 2] * w[b_e]
            A_blocks.append(A_ray)
            b_blocks.append((w_r * hub_r) * r)

        for item in landmark_views:
            cam, pts = item[0], item[1]
            kind = item[2] if len(item) >= 3 else "image"
            P = (v[lmk_f[nose_l]] * lmk_b[nose_l][..., None]).sum(1)
            lw = nose_contour.landmark_weights(cam, P, ln, kind=kind)
            vis_idx = np.flatnonzero(lw > 0)
            if not len(vis_idx):
                continue
            lv_scale, ax_s = nose_contour.landmark_axis_scales(cam, P, has_prof, n_lviews)
            if has_prof and not strong_ray:
                ax_s[:, 1] = np.maximum(ax_s[:, 1], 0.35)
            p0, Jl, z = nose_contour.jac_cam(cam, P)
            mm = z / cam["f"] * 1000.0
            r = (pts[flame.lmk.mp_ids[nose_l]] - p0) * mm[:, None]
            rn = np.linalg.norm(r, axis=1)
            lmk_res.extend(rn[vis_idx].tolist())
            lmk_w.extend((lw[vis_idx] * lv_scale).tolist())
            if it == ITERS:
                continue
            for li in vis_idx:
                l = nose_l[li]
                hub_l = min(1.0, HUBER_LMK_MM / max(float(rn[li]), 1e-6))
                wl = np.sqrt(W_LANDMARK * float(lw[li]) * hub_l) * lv_scale
                for a_ in range(2):
                    wa = wl * float(np.sqrt(ax_s[li, a_]))
                    row = np.zeros(3 * n)
                    for corner, bc in zip(lmk_f[l], lmk_b[l]):
                        j = loc.get(int(corner))
                        if j is not None:
                            row[3 * j:3 * j + 3] += bc * Jl[li, a_] * mm[li] * w[j]
                    if row.any():
                        A_blocks.append(wa * row[None, :])
                        b_blocks.append(np.array([wa * r[li, a_]]))

        w_sum = float(np.sum(prof_w)) if prof_w else 0.0
        lw_sum = float(np.sum(lmk_w)) if lmk_w else 0.0
        report[f"iter{it}"] = {
            "profile_mm_mean": float(np.average(np.abs(prof_res), weights=prof_w)) if w_sum > 0 else None,
            "profile_mm_signed": float(np.average(prof_res, weights=prof_w)) if w_sum > 0 else None,
            "landmark_mm_mean": float(np.average(lmk_res, weights=lmk_w)) if lw_sum > 0 else None,
            "max_disp_mm": float(np.linalg.norm(D, axis=1).max() * 1000),
        }
        if it == ITERS or not A_blocks:
            break
        A = np.vstack(A_blocks)               # satırlar: mm / m (δ metre, artık mm)
        b = np.concatenate(b_blocks)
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
