"""BURUN SİLUETİNİN SATIR KONTURU — köşe değil, üçgen kenarı düzeyinde.

Her görüntü satırında en yakın burun köşesini seçmek yerine burun üçgenlerinin kenarlarını
satırla keser ve baktığı yöndeki en dış kesişimi alır. Nokta iki köşe arasında (s oranında)
olduğu için hem siluet noktası hem de 3B yer değiştirmeye göre türevi alt-piksel sürekliliktedir:
  x(y) = xa + s (xb - xa),  s = (y - ya) / (yb - ya)
  ∂x/∂Pa = (1 - s) (∂xa/∂Pa - k ∂ya/∂Pa),  ∂x/∂Pb = s (∂xb/∂Pb - k ∂yb/∂Pb),  k = (xb - xa) / (yb - ya)
"""
from __future__ import annotations

import os

import numpy as np


def v2() -> bool:
    """BURUN_NOSE_V2=0 verilmedikçe v2 sürekli kontur ve görünürlük iyileştirmeleri etkindir."""
    return os.environ.get("BURUN_NOSE_V2", "1") == "1"


def enabled() -> bool:
    return os.environ.get("BURUN_NOSE_CONTOUR", "edge" if v2() else "vertex") == "edge"


def edge_dp() -> bool:
    return os.environ.get("BURUN_NOSE_EDGE_DP", "1" if v2() else "0") == "1"


def profile_fit_camera() -> bool:
    return os.environ.get("BURUN_NOSE_PROFILE_CAM", "fit" if v2() else "search") == "fit"


def local_edges(faces: np.ndarray, nose_idx: np.ndarray, n_all: int) -> np.ndarray:
    """Tüm köşeleri burun bölgesinde olan üçgenlerin kenarları, yerel (nose_idx içi) numaralarla (m, 2)."""
    loc = -np.ones(n_all, np.int64)
    loc[nose_idx] = np.arange(len(nose_idx))
    tri = loc[faces]
    tri = tri[(tri >= 0).all(1)]
    e = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    return np.unique(np.sort(e, 1), axis=0)


def rows(p2: np.ndarray, edges: np.ndarray, ys: np.ndarray, direction: int):
    """p2: (n, 2) izdüşmüş burun köşeleri; ys: (k,) satırlar. Döner (geçerli, x, a, b, s, k) — her biri (k,)."""
    ys = np.asarray(ys, np.float64)
    if len(ys) == 0 or len(edges) == 0:
        z_b = np.zeros(len(ys), dtype=bool)
        z_f = np.zeros(len(ys), dtype=np.float64)
        z_i = np.zeros(len(ys), dtype=np.int64)
        return z_b, np.full(len(ys), np.nan), z_i, z_i, z_f, z_f
    xa, ya = p2[edges[:, 0], 0], p2[edges[:, 0], 1]
    xb, yb = p2[edges[:, 1], 0], p2[edges[:, 1], 1]
    dy = yb - ya
    ok_e = np.abs(dy) > 1e-9
    k_e = np.where(ok_e, (xb - xa) / np.where(ok_e, dy, 1.0), 0.0)
    out_x = np.full(len(ys), np.nan)
    out_a = np.zeros(len(ys), np.int64)
    out_b = np.zeros(len(ys), np.int64)
    out_s = np.zeros(len(ys))
    out_k = np.zeros(len(ys))
    for c0 in range(0, len(ys), 256):
        Y = ys[c0:c0 + 256, None]
        cross = ((ya - Y) * (yb - Y) <= 0) & ok_e
        s = np.where(cross, (Y - ya) / np.where(ok_e, dy, 1.0), 0.0)
        x = xa + s * (xb - xa)
        score = np.where(cross, x * direction, -np.inf)
        j = np.argmax(score, 1)
        r = np.arange(len(Y))
        has = np.isfinite(score[r, j])
        sl = slice(c0, c0 + len(Y))
        out_x[sl] = np.where(has, x[r, j], np.nan)
        out_a[sl], out_b[sl] = edges[j, 0], edges[j, 1]
        out_s[sl] = s[r, j]
        out_k[sl] = k_e[j]
    return np.isfinite(out_x), out_x, out_a, out_b, out_s, out_k


def grads(J: np.ndarray, a: np.ndarray, b: np.ndarray, s: np.ndarray, k: np.ndarray):
    """J: (n, 2, 3) burun köşelerinin izdüşüm türevi (px / m). Döner (ga, gb): (k, 3)."""
    ga = (1.0 - s)[:, None] * (J[a, 0] - k[:, None] * J[a, 1])
    gb = s[:, None] * (J[b, 0] - k[:, None] * J[b, 1])
    return ga, gb


def jac_cam(cam: dict, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Oturtma kamerası (dict): piksel izdüşümü, (N, 2, 3) analitik türev ve z derinliği."""
    R = np.asarray(cam["R"], np.float64)
    t = np.asarray(cam["t"], np.float64)
    pc = X @ R.T + t
    z = np.clip(pc[:, 2:3], 1e-4, None)
    p = cam["f"] * pc[:, :2] / z + np.array([cam["cx"], cam["cy"]], dtype=np.float64)
    J = np.zeros((len(X), 2, 3), dtype=np.float64)
    J[:, 0, 0] = 1.0
    J[:, 1, 1] = 1.0
    J[:, :, 2] = -pc[:, :2] / z
    J = cam["f"] / z[..., None] * J @ R
    return p, J, z[:, 0]


def jac_profile(cam, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Profil/kenar kamerası (perspektif + 2B benzerlik): piksel izdüşümü ve (N, 2, 3) türev."""
    p0, J0, _ = jac_cam({"R": cam.R, "t": cam.t, "f": cam.f, "cx": cam.cx, "cy": cam.cy}, X)
    s, r2, T = cam.sim
    return s * p0 @ r2.T + T, s * np.einsum("ij,njk->nik", r2, J0)


def landmark_weights(
    cam: dict,
    P_world: np.ndarray,
    lmk_normals: np.ndarray,
    kind: str = "image",
    vis_cos: float = 0.16,
) -> np.ndarray:
    """Burun noktaları için geometrik görünürlük (arkada kalan taraf = 0) ve açıya göre ağırlıklar."""
    R = np.asarray(cam["R"], np.float64)
    t = np.asarray(cam["t"], np.float64)
    pc = P_world @ R.T + t
    nc = lmk_normals @ R.T
    vdir = -pc / np.clip(np.linalg.norm(pc, axis=1, keepdims=True), 1e-6, None)
    ndotv = (nc * vdir).sum(1)
    vis = (ndotv > vis_cos) & (pc[:, 2] > 0.05)
    w = np.where(vis, np.clip((ndotv - vis_cos) / 0.25, 0.25, 1.0), 0.0)
    if not w.any():
        return w

    n_fwd = R @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
    yaw_deg = float(np.degrees(np.arctan2(n_fwd[0], -n_fwd[2])))
    pitch_deg = float(np.degrees(np.arcsin(np.clip(-n_fwd[1], -1.0, 1.0))))

    if abs(yaw_deg) < 18.0 and abs(pitch_deg) < 18.0:
        # Tam ön açıdan yan genişlik (burun kanatları / tabanı) Perspektifsiz okunur
        lateral = np.abs(P_world[:, 0]) > 0.008
        w = w * np.where(lateral, 1.45, 1.15)
    elif pitch_deg >= 14.0 and abs(yaw_deg) < 42.0:
        # Opsiyonel alt / yukarı bakan açı: alt burun ucu, kolumella ve burun deliklerini öne çıkar
        lower = P_world[:, 1] <= float(np.median(P_world[:, 1]))
        w = w * np.where(lower, 1.65, 1.0)

    if kind == "frame":
        w = w * 0.65
    return w
