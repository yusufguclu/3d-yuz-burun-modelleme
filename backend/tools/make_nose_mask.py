"""FLAME burun bölgesi için nose_mask.json üretir.

Kaynak: FLAME_masks.pkl içindeki "nose" köşeleri (379). Her köşeye bölge kenarında 0'a,
çekirdekte 1'e inen bir ağırlık verilir: kenardan (maske dışındaki en yakın köşeden) mesh
üzerindeki yüzey mesafesi (mm) smoothstep ile 0..1'e çevrilir. Burun modları (SVD öncesi
ağırlık) ve serbest burun düzeltmesi bu ağırlığı kullanır; böylece yanak ve dudakta basamak
oluşmaz.

Ek olarak her burun köşesinin ayna eşi (x -> -x) verilir: simetrik düzeltme ve C'nin
"deviation" aracı için.

Kullanım (repo kökünden):  python backend/tools/make_nose_mask.py
Çıktı: assets/nose_mask.json
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_flame_base import PKL, ROOT, load_flame  # noqa: E402

MASKS = ROOT / "assets" / "flame" / "FLAME_masks.pkl"
OUT = ROOT / "assets" / "nose_mask.json"
FALLOFF_MM = 6.0  # kenardan bu kadar içeride ağırlık 1 olur


def edge_graph(v, f):
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e = np.unique(np.sort(e, axis=1), axis=0)
    w = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1) * 1000.0  # mm
    a = coo_matrix((w, (e[:, 0], e[:, 1])), shape=(len(v), len(v)))
    return (a + a.T).tocsr()


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    v, f = load_flame(PKL)
    with open(MASKS, "rb") as fh:
        masks = pickle.load(fh, encoding="latin1")
    nose = np.sort(np.asarray(masks["nose"], dtype=np.int64))

    inside = np.zeros(len(v), bool)
    inside[nose] = True
    g = edge_graph(v, f)
    # maske dışındaki tüm köşelerden çok kaynaklı en kısa yol = kenardan içeri mesafe
    d_mm = dijkstra(g, indices=np.where(~inside)[0], min_only=True)[nose]
    weights = smoothstep(d_mm / FALLOFF_MM)

    # ayna eşi: x -> -x yansımasına en yakın burun köşesi
    tree = cKDTree(v[nose])
    mirrored = v[nose] * np.array([-1.0, 1.0, 1.0])
    dist, j = tree.query(mirrored)
    mirror = nose[j]

    tip = int(nose[np.argmax(v[nose, 2])])
    out = {
        "source": "FLAME 2023 Open + FLAME_masks.pkl 'nose'",
        "units": "m (FLAME şablonu)",
        "falloff_mm": FALLOFF_MM,
        "count": int(len(nose)),
        "vertices": nose.tolist(),
        "weights": np.round(weights, 4).tolist(),
        "mirror": mirror.tolist(),
        "tip_vertex": tip,
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    print(f"{len(nose)} burun köşesi; kenardan maks. içeri mesafe {d_mm.max():.1f} mm")
    print(f"ağırlık = 1: {(weights >= 0.999).sum()}, 0 < w < 1: {((weights > 0) & (weights < 0.999)).sum()}")
    print(f"ayna eşleme hatası: ortalama {dist.mean() * 1000:.2f} mm, maks. {dist.max() * 1000:.2f} mm")
    print(f"burun ucu (maks. z) köşesi: {tip}, konum mm {np.round(v[tip] * 1000, 1).tolist()}")
    print(f"-> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
