"""Kafa derisindeki saç dokusu (texture.py) sentetik testleri. Kullanım: python -m backend.tests.test_hair_texture"""
from __future__ import annotations

import inspect
import os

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
    _hair_keep_weight_torch,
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


def _at(tex: np.ndarray, sel: np.ndarray) -> np.ndarray:
    """Seçili texel'lerin dokudaki RGB'si."""
    return tex[RC.py[sel], RC.px[sel]].astype(np.float32)


_SKIPPED: list[str] = []  # atlanan denetimler; main() sonunda görünür yazılır, geçti sayılmaz


def _skip(what: str, line: str) -> None:
    _SKIPPED.append(what)
    print(f"  {line}")


def _cuda_ok(what: str) -> bool:
    if torch is not None and torch.cuda.is_available():
        return True
    _skip(what, f"{what}: atlandı (CUDA yok)")
    return False


# ---------------------------------------------------------------- testler

def test_buzzcut_output_unchanged():
    """Buzzcut kipi a14c924'teki (değişmemiş texture.py) çıktıyla aynı kalır. Altın dosya yoksa test kendini
    tabanlamaz, atlanır; altınlar yalnız HAIR_GOLDEN_WRITE=1 ile (değişmemiş kodda) yazılır."""
    write = os.environ.get("HAIR_GOLDEN_WRITE") == "1"
    saved = texture._HAS_CUDA
    try:
        for cuda in _paths():                       # [False] + ([True] if torch.cuda.is_available())
            name = "cuda" if cuda else "cpu"
            gold = ROOT / "workspace" / "debug" / f"hair_golden_{name}.npy"
            if not write and not gold.exists():
                _skip(f"buzzcut {name}", f"ATLANDI: altın dosya yok ({gold}); üretmek için HAIR_GOLDEN_WRITE=1")
                continue
            texture._HAS_CUDA = cuda
            tex, _ = blend_multiview_texture(V0, [_synthetic_front_view(hair=True)], buzzcut_scalp=True)
            if write:
                gold.parent.mkdir(parents=True, exist_ok=True)
                np.save(gold, tex)
                print(f"  altın dosya yazıldı: {gold}")
                continue
            diff = int(np.abs(tex.astype(int) - np.load(gold).astype(int)).max())
            print(f"  buzzcut {name}: altınla en büyük fark {diff}")
            assert diff <= 1
        if not _paths()[1:]:
            _skip("buzzcut cuda", "buzzcut cuda: atlandı (CUDA yok)")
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
    if not _cuda_ok("test_scalp_weights_torch_matches_numpy"):
        return
    ear = texture._build_uv_ear_mask(TPL, RC, POS, 2048)
    ref = _compute_smooth_scalp_weights(POS, ear_mask=ear)
    got = _scalp_weights_torch(torch.from_numpy(POS).cuda(), torch.from_numpy(ear).cuda()).cpu().numpy()
    assert np.abs(got - ref).max() <= 1e-5


def test_hair_keep_torch_matches_numpy():
    """CUDA yolundaki saç tutma ağırlığı CPU kuralıyla (`_hair_keep_weight`) iki kipte de aynı."""
    if not _cuda_ok("test_hair_keep_torch_matches_numpy"):
        return
    ear = texture._build_uv_ear_mask(TPL, RC, POS, 2048)
    pos_t, ear_t = torch.from_numpy(POS).cuda(), torch.from_numpy(ear).cuda()
    scalp_np = _compute_smooth_scalp_weights(POS, ear_mask=ear)
    scalp_t = _scalp_weights_torch(pos_t, ear_t)
    for buzzcut in (True, False):
        ref = _hair_keep_weight(POS, ear, buzzcut_scalp=buzzcut, scalp_w=scalp_np)
        got = _hair_keep_weight_torch(pos_t, ear_t, buzzcut, scalp_t).cpu().numpy()
        diff = float(np.abs(got - ref).max())
        print(f"  hair_keep torch-numpy (buzzcut={buzzcut}): en büyük fark {diff:.2e}")
        assert diff <= 1e-5


def test_scalp_shows_photo_hair():
    """Gerçek saç kipinde önden görülen tepe fotoğraftaki çizgili saçı gösterir; buzzcut düz sentetik renk."""
    sel = _front_scalp_sel(POS, NRM)
    saved = texture._HAS_CUDA
    try:
        for cuda in _paths():
            texture._HAS_CUDA = cuda
            t_off, s_off = blend_multiview_texture(V0, [_synthetic_front_view(True)], buzzcut_scalp=False)
            t_on, s_on = blend_multiview_texture(V0, [_synthetic_front_view(True)], buzzcut_scalp=True)
            print(
                f"  {'cuda' if cuda else 'cpu'}: scalp_photo_pct foto {s_off['scalp_photo_pct']} / buzzcut "
                f"{s_on['scalp_photo_pct']}, tepe önü parlaklık std foto {_lum(_at(t_off, sel)).std():.1f} / "
                f"buzzcut {_lum(_at(t_on, sel)).std():.1f}"
            )
            assert s_on["scalp_photo_pct"] <= 1.0
            # Tek ön görünüm kafa derisinin (a > 0.5) ancak %18,9'unu görebilir (n·v > 0); kameraya bakan her texel
            # görülse bile üst sınır %21,6. Ölçülen %7,9 (açı ağırlığı n·v³): eşik +5 puan
            assert s_off["scalp_photo_pct"] >= s_on["scalp_photo_pct"] + 5.0
            assert _lum(_at(t_off, sel)).std() > 12.0   # çizgili gerçek saç
            assert _lum(_at(t_on, sel)).std() < 8.0     # eski kip: düz renk
            assert s_off["hair_mode"] == "photo"
    finally:
        texture._HAS_CUDA = saved


def test_scalp_seen_pct():
    """scalp_seen_pct yalnız gerçekten görülen kafa derisini sayar; scalp_photo_pct görülmeyen texel'lerin
    dolgu rampasındaki α < 0.5 bandını da saydığı için ondan büyük ya da eşittir."""
    saved = texture._HAS_CUDA
    try:
        for cuda in _paths():
            texture._HAS_CUDA = cuda
            _, s = blend_multiview_texture(V0, [_synthetic_front_view(True)], buzzcut_scalp=False)
            print(f"  {'cuda' if cuda else 'cpu'}: scalp_seen_pct {s['scalp_seen_pct']} / "
                  f"scalp_photo_pct {s['scalp_photo_pct']}")
            assert 0.0 < s["scalp_seen_pct"] <= s["scalp_photo_pct"]
    finally:
        texture._HAS_CUDA = saved


def test_photo_mode_defaults():
    """Varsayılan her katmanda gerçek saç kipi: blend, CUDA harmanı ve dolgu aynı varsayılanı taşır."""
    for fn in (texture.blend_multiview_texture, texture._blend_multiview_cuda, texture._fill_unseen_and_dilate):
        assert inspect.signature(fn).parameters["buzzcut_scalp"].default is False, fn.__name__


def test_unseen_back_filled_with_hair_tone():
    saved = texture._HAS_CUDA
    try:
        for cuda in _paths():
            texture._HAS_CUDA = cuda
            t, _ = blend_multiview_texture(V0, [_synthetic_front_view(True)], buzzcut_scalp=False)
            back = _lum(_at(t, _back_sel(POS))).mean()
            print(f"  {'cuda' if cuda else 'cpu'}: görülmeyen kafa arkası ort. parlaklık {back:.1f}")
            assert 25.0 <= back <= 90.0   # siyah değil, görülen saçın tonunda
    finally:
        texture._HAS_CUDA = saved


def test_bald_head_fills_with_skin():
    """Kel kafada görülmeyen tepe saç rengiyle değil kafa derisinde görülen tenle dolar (odak 2)."""
    saved = texture._HAS_CUDA
    try:
        for cuda in _paths():
            texture._HAS_CUDA = cuda
            t, _ = blend_multiview_texture(V0, [_synthetic_front_view(False)], buzzcut_scalp=False)
            back = _lum(_at(t, _back_sel(POS))).mean()
            print(f"  {'cuda' if cuda else 'cpu'}: kel kafa arkası ort. parlaklık {back:.1f}")
            assert back >= 140.0
    finally:
        texture._HAS_CUDA = saved


def main():
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("OK" if not _SKIPPED else f"OK ({len(_SKIPPED)} denetim atlandı, geçti sayılmaz: {', '.join(_SKIPPED)})")


if __name__ == "__main__":
    main()
