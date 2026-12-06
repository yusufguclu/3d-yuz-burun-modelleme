"""Saç hacmi (hair_volume.py) sentetik testleri. Kullanım: python -m backend.tests.test_hair_volume"""
from __future__ import annotations

import pickle

import numpy as np

from backend.pipeline.hair_volume import scalp_weights
from backend.pipeline.uv_cache import DEFAULT_BASE_OBJ, ROOT, load_obj_geometry

V0, F = load_obj_geometry(DEFAULT_BASE_OBJ)


def test_scalp_weights():
    idx, w = scalp_weights()
    m = pickle.load(open(ROOT / "assets/flame/FLAME_masks.pkl", "rb"), encoding="latin1")
    face_like = np.concatenate([m[k] for k in ("face", "forehead", "left_ear", "right_ear", "neck")])
    assert len(idx) > 300 and w.min() >= 0.0 and w.max() <= 1.0
    assert not np.isin(idx, face_like).any()              # alın/yüz/kulak oynamaz (odak 4)
    assert w[np.argmax(V0[idx, 1])] > 0.99                # tepe tam ağırlıklı


def main():
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("OK")


if __name__ == "__main__":
    main()
