"""Burun delikleri — doku üzerinde koyulaştırma (C).

FLAME'in burun altı neredeyse düz: burun deliği oyuğu yok. Ön fotoğraf burnun altını çok yatık açıyla
gördüğü için bu texel'ler düşük ağırlıkla ya da hiç görülmeden doluyor ve ten rengine dönüyor. Burada,
kişinin kendi burun noktalarından (uç, subnazale, kanat genişliği) burun altına kolumellanın iki
yanında birer oval tanımlanır ve UV dokusunda yumuşak kenarla koyulaştırılır. Fotoğraf zaten daha
koyuysa dokunulmaz. Doku UV'ye bağlı olduğu için burun düzenlenince delikler de birlikte hareket eder.

Kapatma: BURUN_NOSTRIL=0.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ANCHORS_JSON = Path(__file__).resolve().parents[2] / "assets" / "flame_anchors.json"
STRENGTH = 0.85            # en koyu noktada fotoğraf rengi yerine delik rengi oranı
DARK = np.array([0.24, 0.17, 0.16], np.float32)   # çevre tenine göre delik rengi (hafif kırmızımsı koyu)


def _anchors(verts: np.ndarray) -> dict[str, np.ndarray]:
    d = json.loads(ANCHORS_JSON.read_text(encoding="utf-8"))
    return {k: np.asarray(verts[int(v["vertex"])], np.float64)
            for k, v in d.get("anchors", {}).items() if v.get("vertex") is not None}


def nostril_weights(pos: np.ndarray, nrm: np.ndarray, P: dict[str, np.ndarray]) -> np.ndarray:
    """Her nokta için 0–1 delik ağırlığı (m, Y yukarı, +Z ileri)."""
    T, S = P["pronasale"], P["subnasale"]
    half = 0.5 * abs(float(P["alar_crest_l"][0] - P["alar_crest_r"][0]))
    L = max(float(T[2] - S[2]), 1e-3)                   # uç ile subnazale arası (ileri-geri)
    w = np.zeros(len(pos))
    for s in (-1.0, 1.0):
        c = np.array([T[0] + s * 0.43 * half, S[2] + 0.34 * L])
        d = np.array([-s * 0.25, 1.0])
        d /= np.linalg.norm(d)                          # uzun eksen: geriden-yandan öne-içe
        o = np.array([d[1], -d[0]])
        q = np.stack([pos[:, 0] - c[0], pos[:, 2] - c[1]], 1)
        r = np.sqrt((q @ d / (0.34 * L)) ** 2 + (q @ o / (0.20 * half)) ** 2)
        t = np.clip((1.0 - r) / 0.35, 0.0, 1.0)
        w = np.maximum(w, t * t * (3.0 - 2.0 * t))
    down = np.clip((-nrm[:, 1] - 0.25) / 0.30, 0.0, 1.0)                       # yalnız aşağı bakan yüzey
    colu = np.clip((np.abs(pos[:, 0] - T[0]) - 0.0022) / 0.0015, 0.0, 1.0)     # kolumella ten kalsın
    below_tip = np.clip((T[1] - 0.0015 - pos[:, 1]) / 0.002, 0.0, 1.0)
    in_nose = (pos[:, 1] > S[1] - 0.003) & (pos[:, 2] > S[2] - 0.002)
    return w * down * colu * below_tip * in_nose


def apply(rgb: np.ndarray, vertices: np.ndarray) -> tuple[np.ndarray, dict]:
    from .uv_cache import build_or_load_uv_raster_cache, build_or_load_uv_template, sample_texel_geometry

    img = np.asarray(rgb)
    size = int(img.shape[0])
    if img.ndim != 3 or img.shape[1] != size:
        return rgb, {"uygulandi": False, "neden": f"beklenmeyen doku boyutu {img.shape}"}
    verts = np.asarray(vertices, np.float32)
    P = _anchors(verts)
    if not all(k in P for k in ("pronasale", "subnasale", "alar_crest_l", "alar_crest_r")):
        return rgb, {"uygulandi": False, "neden": "burun çapaları yok"}
    tpl = build_or_load_uv_template()
    rc = build_or_load_uv_raster_cache(tpl, size=size)
    pos, nrm = sample_texel_geometry(verts, tpl, rc)
    nrm = np.asarray(nrm, np.float64)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True).clip(1e-12)
    w = nostril_weights(np.asarray(pos, np.float64), nrm, P)
    sel = w > 0.01
    if not np.any(sel):
        return rgb, {"uygulandi": False, "neden": "burun altında texel bulunamadı"}
    out = img.astype(np.float32).copy()
    cur = out[rc.py[sel], rc.px[sel]]
    # Çevre teni: burun altında deliğe yakın ama delik olmayan texel'lerin ortancası
    T = P["pronasale"]
    ring = (w < 0.01) & (np.abs(nrm[:, 1]) > 0) & (np.linalg.norm(np.asarray(pos)[:, [0, 2]] - T[[0, 2]], axis=1) < 0.022) \
        & (nrm[:, 1] < -0.3)
    skin = np.median(out[rc.py[ring], rc.px[ring]], axis=0) if np.count_nonzero(ring) > 50 else np.median(cur, axis=0)
    target = skin * DARK
    a = (STRENGTH * w[sel])[:, None]
    blend = cur * (1.0 - a) + target[None, :] * a
    out[rc.py[sel], rc.px[sel]] = np.minimum(cur, blend)           # fotoğraf zaten koyuysa dokunma
    res = np.clip(np.rint(out), 0, 255).astype(img.dtype)
    return res, {"uygulandi": True, "texel": int(np.count_nonzero(w > 0.5)),
                 "ten": [round(float(x), 1) for x in skin], "delik": [round(float(x), 1) for x in target]}
