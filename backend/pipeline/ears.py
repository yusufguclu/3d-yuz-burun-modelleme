"""Kulaklar — çift kulak görüntüsünü giderme (C).

Model kulağı genel FLAME kulağı; kişinin gerçek kulağıyla aynı yerde ve boyda değil. Yan fotoğraflardaki
kulak (sarmal kenar, kepçe, tragus çizgileri) 3D kulağın üstüne birkaç mm kaymış olarak boyanıyor ve
geometrinin kendi gölgesiyle birlikte ikinci bir kulak gibi görünüyor. Burada kulak texel'lerinde
fotoğrafın ince ayrıntısı (kayık çizgiler) yumuşatılıyor; ten tonu ve geniş ton geçişleri korunuyor.
Kulağın şeklini sahne ışığındaki 3D gölge veriyor. Kulak kökünde birkaç mm'lik yumuşak geçiş var.

Kapatma: BURUN_EAR_SMOOTH=0.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import cv2
import numpy as np

FLAME_MASKS_PKL = Path(__file__).resolve().parents[2] / "assets" / "flame" / "FLAME_masks.pkl"
STRENGTH = 0.92        # kulağın ortasında yumuşatılmış rengin payı
SIGMA_FRAC = 0.09      # bulanıklık, kulağın UV'deki boyuna oranla
_W_CACHE: dict = {}


def _ear_vertices(template: np.ndarray) -> np.ndarray:
    if FLAME_MASKS_PKL.exists():
        m = pickle.load(FLAME_MASKS_PKL.open("rb"), encoding="latin1")
        parts = [np.asarray(m[k], np.int64) for k in ("left_ear", "right_ear") if k in m]
        if parts:
            return np.unique(np.concatenate(parts))
    # Yedek (maske dosyası yoksa): şablonda kulağın kutusu, iki yan
    x, y, z = template[:, 0], template[:, 1], template[:, 2]
    box = (np.abs(x) > 0.058) & (y > -0.048) & (y < 0.038) & (z > -0.078) & (z < -0.026)
    return np.flatnonzero(box)


def _vertex_weights(template: np.ndarray, faces: np.ndarray) -> np.ndarray:
    key = (len(template), len(faces))
    if key in _W_CACHE:
        return _W_CACHE[key]
    w0 = np.zeros(len(template))
    w0[_ear_vertices(template)] = 1.0
    e = np.unique(np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), 1), axis=0)
    deg = np.zeros(len(template))
    np.add.at(deg, e[:, 0], 1.0)
    np.add.at(deg, e[:, 1], 1.0)
    w = w0.copy()
    for _ in range(3):  # kulak kökünden dışarı doğru sönümlenen geçiş
        acc = np.zeros(len(template))
        np.add.at(acc, e[:, 0], w[e[:, 1]])
        np.add.at(acc, e[:, 1], w[e[:, 0]])
        w = np.maximum(w0, 0.8 * acc / np.maximum(deg, 1.0))
    _W_CACHE[key] = w
    return w


def apply(rgb: np.ndarray) -> tuple[np.ndarray, dict]:
    from .uv_cache import build_or_load_uv_raster_cache, build_or_load_uv_template, load_obj_geometry

    img = np.asarray(rgb)
    size = int(img.shape[0])
    if img.ndim != 3 or img.shape[1] != size:
        return rgb, {"uygulandi": False, "neden": f"beklenmeyen doku boyutu {img.shape}"}
    tpl = build_or_load_uv_template()
    rc = build_or_load_uv_raster_cache(tpl, size=size)
    template, faces = load_obj_geometry()
    wv = _vertex_weights(np.asarray(template, np.float64), np.asarray(tpl.base_faces))
    tri_v = tpl.vmapping[tpl.uv_faces[rc.tri_idx]]                      # (N, 3) taban köşe
    wt = (wv[tri_v] * rc.bary).sum(1)
    sel = wt > 0.02
    if np.count_nonzero(wt > 0.5) < 50:
        return rgb, {"uygulandi": False, "neden": "kulak texel'i bulunamadı"}
    W = np.zeros((size, size), np.float32)
    W[rc.py[sel], rc.px[sel]] = wt[sel]
    M = (W > 0.3).astype(np.float32)
    ys, xs = np.nonzero(M)
    rep = {"uygulandi": True, "texel": int(M.sum())}
    out = img.astype(np.float32).copy()
    # Her kulak ayrı: bağlı bileşen başına kendi boyuna göre bulanıklık
    n, lab = cv2.connectedComponents((M > 0).astype(np.uint8), connectivity=8)
    for k in range(1, n):
        comp = lab == k
        if comp.sum() < 50:
            continue
        cy, cx = np.nonzero(comp)
        ext = max(int(cy.max() - cy.min()), int(cx.max() - cx.min()), 8)
        sigma = max(1.5, SIGMA_FRAC * ext)
        y0, y1 = max(0, cy.min() - 4 * int(sigma) - 8), min(size, cy.max() + 4 * int(sigma) + 9)
        x0, x1 = max(0, cx.min() - 4 * int(sigma) - 8), min(size, cx.max() + 4 * int(sigma) + 9)
        win_m = (W[y0:y1, x0:x1] > 0.02).astype(np.float32)        # kök geçişi dahil kulak bölgesi
        win = out[y0:y1, x0:x1]
        num = cv2.GaussianBlur(win * win_m[..., None], (0, 0), sigma)
        den = cv2.GaussianBlur(win_m, (0, 0), sigma)[..., None]
        smooth = num / np.maximum(den, 1e-6)
        a = (STRENGTH * W[y0:y1, x0:x1])[..., None] * (win_m[..., None] > 0)
        a = a * (lab[y0:y1, x0:x1, None] == k) + a * (lab[y0:y1, x0:x1, None] == 0) * (W[y0:y1, x0:x1, None] <= 0.3)
        out[y0:y1, x0:x1] = win * (1.0 - a) + smooth * a
        rep.setdefault("kulaklar", []).append({"texel": int(comp.sum()), "sigma": round(float(sigma), 1)})
    res = np.clip(np.rint(out), 0, 255).astype(img.dtype)
    return res, rep
