"""Kafa derisindeki saç dokusu (texture.py) sentetik testleri. Kullanım: python -m backend.tests.test_hair_texture"""
from __future__ import annotations

import cv2
import numpy as np

try:
    import torch
except ImportError:  # torch yoksa yalnız CPU yolu sınanır
    torch = None

from backend.pipeline import texture
from backend.pipeline.texture import (
    CameraView,
    _compute_smooth_scalp_weights,
    _hair_keep_weight,
    _scalp_weights_torch,
    blend_multiview_texture,
)
from backend.pipeline.uv_cache import (
    DEFAULT_BASE_OBJ,
    ROOT,
    build_or_load_uv_raster_cache,
    build_or_load_uv_template,
    load_obj_geometry,
    sample_texel_geometry,
)

V0, F = load_obj_geometry(DEFAULT_BASE_OBJ)


# ---------------------------------------------------------------- ortak sentetik veri (Parça 1)

_SKIN = (200, 160, 140)
_HAIR_EVEN = (40, 30, 25)
_HAIR_ODD = (90, 70, 55)


def _synthetic_front_view(hair: bool) -> CameraView:
    """Şablon kafanın önden render'ı (900×1200). Üçgenler kamera derinliğine göre uzaktan yakına tek tek
    boyanır (ressam algoritması; tek fillPoly çağrısı çift-tek kuralıyla üst üste binen üçgenleri siler).
    Saç çizgisinin üstü (hair=True ise) sütuna göre çizgili saç, gerisi düz ten."""
    w, h = 900, 1200
    R = np.diag([1.0, -1.0, -1.0]).astype(np.float32)
    t = np.array([0.0, -0.01, 0.6], np.float32)
    f, cx, cy = 1500.0, 450.0, 600.0

    V = V0.astype(np.float64)
    pc = V @ R.T.astype(np.float64) + t.astype(np.float64)
    uv = f * pc[:, :2] / pc[:, 2:3] + np.array([cx, cy])
    faces = F.astype(np.int64)
    cen = V[faces].mean(axis=1)
    x, y, z = cen[:, 0], cen[:, 1], cen[:, 2]
    is_hair = hair & (y > 0.082 - 1.15 * x ** 2 - 0.16 * np.clip(0.010 - z, 0.0, 0.08))

    # 0 = arka plan, 1 = ten, 2 = saç; uzaktan yakına (kamera z'si büyükten küçüğe)
    label = np.zeros((h, w), np.uint8)
    order = np.argsort(-pc[faces, 2].mean(axis=1))
    pts = np.round(uv[faces] * 4.0).astype(np.int32)  # 2 bit alt piksel
    for i in order:
        cv2.fillPoly(label, [pts[i]], 2 if is_hair[i] else 1, cv2.LINE_8, 2)

    img = np.zeros((h, w, 3), np.uint8)
    img[label == 1] = _SKIN
    stripe = np.where((np.arange(w) // 6) % 2 == 0, 0, 1)[None, :].repeat(h, axis=0)
    hair_px = label == 2
    img[hair_px & (stripe == 0)] = _HAIR_EVEN
    img[hair_px & (stripe == 1)] = _HAIR_ODD

    return CameraView(
        view_id="synthetic_front",
        image_rgb=img,
        R=R,
        t=t,
        f=f,
        cx=cx,
        cy=cy,
        is_front=True,
        person_mask=(label > 0).astype(np.float32),
        hair_mask=hair_px.astype(np.float32),
        hair_color_rgb=np.array([65.0, 50.0, 40.0], np.float32) if hair else None,
    )


TPL = build_or_load_uv_template()
RC = build_or_load_uv_raster_cache(TPL, 2048)
POS, NRM = sample_texel_geometry(V0, TPL, RC)


def _paths() -> list[bool]:
    """Sınanacak doku yolları: CPU (False) ve CUDA varsa CUDA (True)."""
    return [False] + ([True] if torch is not None and torch.cuda.is_available() else [])


def _front_scalp_sel(pos: np.ndarray, nrm: np.ndarray) -> np.ndarray:
    """Önden iyi görülen tepe önü texel'leri."""
    return (_compute_smooth_scalp_weights(pos) > 0.5) & (nrm[:, 2] > 0.5) & (pos[:, 1] > 0.09)


def _back_sel(pos: np.ndarray) -> np.ndarray:
    """Önden hiç görülmeyen kafa arkası texel'leri."""
    return (pos[:, 2] < -0.10) & (pos[:, 1] > 0.02)


def _lum(rgb: np.ndarray) -> np.ndarray:
    rgb = np.asarray(rgb, np.float32)
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


# ---------------------------------------------------------------- testler

def test_buzzcut_output_unchanged():
    saved = texture._HAS_CUDA
    try:
        for cuda in _paths():                       # [False] + ([True] if torch.cuda.is_available())
            texture._HAS_CUDA = cuda
            tex, _ = blend_multiview_texture(V0, [_synthetic_front_view(hair=True)], buzzcut_scalp=True)
            gold = ROOT / "workspace" / "debug" / f"hair_golden_{'cuda' if cuda else 'cpu'}.npy"
            if not gold.exists():
                gold.parent.mkdir(parents=True, exist_ok=True)
                np.save(gold, tex)
                print(f"  altın dosya yazıldı: {gold.name}")
                continue
            diff = int(np.abs(tex.astype(int) - np.load(gold).astype(int)).max())
            print(f"  buzzcut {'cuda' if cuda else 'cpu'}: altınla en büyük fark {diff}")
            assert diff <= 1
    finally:
        texture._HAS_CUDA = saved


def test_hair_keep_weight():
    pos = np.array([[0.0, 0.13, -0.02],    # tepe
                    [0.0, 0.00, 0.09],     # yüz çekirdeği
                    [0.085, 0.0, -0.05]],  # kulak
                   np.float32)
    ear = np.array([0.0, 0.0, 1.0], np.float32)
    off = _hair_keep_weight(pos, ear, buzzcut_scalp=False)
    on = _hair_keep_weight(pos, ear, buzzcut_scalp=True)
    assert off[0] > 0.99 and on[0] < 0.01   # tepede saç: yeni kural tutar, eski atar
    assert off[1] > 0.99 and on[1] > 0.99   # yüz çekirdeği iki kipte korunur (odak 4)
    assert off[2] < 0.01 and on[2] < 0.01   # kulak kepçesine saç sızmaz (odak 3)


def test_scalp_weights_torch_matches_numpy():
    if torch is None or not torch.cuda.is_available():
        return
    ear = texture._build_uv_ear_mask(TPL, RC, POS, 2048)
    ref = _compute_smooth_scalp_weights(POS, ear_mask=ear)
    got = _scalp_weights_torch(torch.from_numpy(POS).cuda(), torch.from_numpy(ear).cuda()).cpu().numpy()
    assert np.abs(got - ref).max() <= 1e-5


def main():
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("OK")


if __name__ == "__main__":
    main()
