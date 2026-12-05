"""BURUN SİLUETİNİN SATIR KONTURU — köşe değil, üçgen kenarı düzeyinde (BURUN_NOSE_CONTOUR=edge).

Eski yöntem: her görüntü satırında "± birkaç piksel içindeki en dış burun KÖŞESİ" model konturu sayılıyordu.
Burunda köşe aralığı 2–3 mm (görüntüde 5–8 px); çoğu satırda o bantta siluetin üstünde köşe yoktur ve
seçilen köşe siluetin İÇİNDE kalır. Fotoğraf konturu ile bu iç köşe arasındaki fark "model geride" diye
okunur ve burun dışa itilir: sistematik şişirme + satırdan satıra gürültü (NoW: 8 iyi / 9 kötü).

Bu modül siluetin her satırdaki gerçek yerini bulur: satır, burun üçgenlerinin kenarlarını keser; burnun
baktığı yöndeki en dış kesişim siluettir. Nokta iki köşenin arasında (s oranında) olduğu için türevi de
iki köşeye paylaştırılır; satır sabit tutulduğundan dikey hareketin etkisi eğimle düzeltilir:
  x(y) = xa + s (xb − xa),  s = (y − ya) / (yb − ya)
  ∂x/∂Pa = (1 − s) (∂xa/∂Pa − k ∂ya/∂Pa),  ∂x/∂Pb = s (∂xb/∂Pb − k ∂yb/∂Pb),  k = (xb − xa) / (yb − ya)
"""
from __future__ import annotations

import os

import numpy as np


def v2() -> bool:
    """BURUN_NOSE_V2=1: aşağıdaki üç düzeltmenin hepsi (tek anahtarla denemek / varsayılan yapmak için)."""
    return os.environ.get("BURUN_NOSE_V2", "0") == "1"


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
    """J: (n, 2, 3) burun köşelerinin izdüşüm türevi (px / m). Döner (ga, gb): (k, 3) — satırdaki x'in
    a ve b köşelerinin 3B yer değiştirmesine türevi."""
    ga = (1.0 - s)[:, None] * (J[a, 0] - k[:, None] * J[a, 1])
    gb = s[:, None] * (J[b, 0] - k[:, None] * J[b, 1])
    return ga, gb
