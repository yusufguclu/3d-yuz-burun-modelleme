"""MediaPipe -> FLAME nokta eşlemesi: FLAME'in 105 noktalı resmi eşlemesine burun noktalarını ekler.

Resmi eşleme (mediapipe_landmark_embedding.npz) burunda yalnız 8 nokta içeriyor. Burun
kemeri, uç ve kanatlar için yetmez. Yöntem:
  1. MediaPipe kanonik yüz ağı (468 köşe, Apache-2.0) ile FLAME şablonu arasında, resmi
     eşlemedeki 105 noktayı çapa alarak benzerlik dönüşümü (Umeyama) bulunur.
  2. Kalan farklar RBF (ince plaka) bükmesiyle giderilir: çapalarda tam oturur, arada yumuşaktır.
  3. Bükülmüş kanonik köşelerden FLAME burun maskesine düşenler (üçgeninin en az bir köşesi
     maskede) FLAME yüzeyine izdüşürülür (üçgen + barisentrik). Resmi eşleme olduğu gibi kalır.
  4. is_nose: üçgeni burun maskesine değen ya da NOSE_EXTRA'daki noktalar (kanat tabanı,
     subnazale maskenin hemen dışında kalıyor ama burun oturtmasında ağırlık almalı).
Doğruluk: resmi burun noktaları tek tek dışarıda bırakılıp tahmin edilir (leave-one-out).

Kullanım (repo kökünden):  python backend/tools/make_landmark_mapping.py
Girdi: assets/mediapipe/canonical_face_model.obj (repoya girmez)
Çıktı: assets/landmark_mapping.json
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.interpolate import RBFInterpolator

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_flame_base import PKL, ROOT, load_flame  # noqa: E402

EMB = ROOT / "assets" / "flame" / "mediapipe_landmark_embedding.npz"
MASKS = ROOT / "assets" / "flame" / "FLAME_masks.pkl"
CANON = ROOT / "assets" / "mediapipe" / "canonical_face_model.obj"
OUT = ROOT / "assets" / "landmark_mapping.json"
MAX_PROJ_MM = 3.0  # bükülmüş nokta yüzeyden bundan uzaksa eklenmez
# Maskenin hemen dışındaki ama burna ait MediaPipe noktaları: subnazale, kanat tabanı, delik kenarı
NOSE_EXTRA = {2, 97, 98, 99, 326, 327, 328, 240, 460}


def load_canonical(path):
    v = [list(map(float, ln.split()[1:4])) for ln in path.read_text().splitlines() if ln.startswith("v ")]
    return np.asarray(v) / 100.0  # cm -> m


def umeyama(src, dst):
    """dst ≈ s R src + t (yansımasız)."""
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    u, sig, vt = np.linalg.svd(b.T @ a / len(src))
    d = np.diag([1, 1, np.sign(np.linalg.det(u @ vt))])
    r = u @ d @ vt
    s = np.trace(np.diag(sig) @ d) / a.var(0).sum()
    return s, r, md - s * r @ ms


class Surface:
    """FLAME yüzeyinde en yakın nokta (open3d): nokta, üçgen, barisentrik, uzaklık."""

    def __init__(self, v, f):
        self.v, self.f = v, f
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(o3d.core.Tensor(v.astype(np.float32)), o3d.core.Tensor(f.astype(np.uint32)))

    def closest(self, p):
        r = self.scene.compute_closest_points(o3d.core.Tensor(p.astype(np.float32)))
        tri = r["primitive_ids"].numpy().astype(np.int64)
        uv = r["primitive_uvs"].numpy().astype(np.float64)
        bary = np.stack([1 - uv[:, 0] - uv[:, 1], uv[:, 0], uv[:, 1]], axis=1)
        cp = bary_point(self.v, self.f, tri, bary)
        return cp, np.linalg.norm(cp - p, axis=1), tri, bary


def bary_point(v, f, face_idx, bary):
    return np.einsum("nk,nkj->nj", bary, v[f[face_idx]])


def warp(src_anchor, dst_anchor, pts):
    s, r, t = umeyama(src_anchor, dst_anchor)
    a = (s * src_anchor @ r.T) + t
    rbf = RBFInterpolator(a, dst_anchor - a, kernel="thin_plate_spline", smoothing=1e-8)
    p = s * pts @ r.T + t
    return p + rbf(p), (s, r, t), a


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    v, f = load_flame(PKL)
    v = v.astype(np.float64)
    f = f.astype(np.int64)
    emb = np.load(EMB)
    e_face, e_bary, e_ids = emb["lmk_face_idx"].astype(np.int64), emb["lmk_b_coords"], emb["landmark_indices"]
    with open(MASKS, "rb") as fh:
        nose = set(np.asarray(pickle.load(fh, encoding="latin1")["nose"]).tolist())
    canon = load_canonical(CANON)
    assert e_ids.max() < len(canon), "resmi eşlemede iris noktası var; kanonik ağda yok"

    anchor_flame = bary_point(v, f, e_face, e_bary)
    anchor_canon = canon[e_ids]

    # 1) Global benzerlik hatası (yalnız bilgi)
    s, r, t = umeyama(anchor_canon, anchor_flame)
    res = np.linalg.norm(s * anchor_canon @ r.T + t - anchor_flame, axis=1) * 1000
    print(f"benzerlik dönüşümü: ölçek {s:.4f}, çapa hatası ort. {res.mean():.2f} mm, maks. {res.max():.2f} mm")

    # 2) Leave-one-out: resmi burun noktaları
    surf = Surface(v, f)
    e_nose = np.array([any(int(x) in nose for x in f[fi]) or int(i) in NOSE_EXTRA for i, fi in zip(e_ids, e_face)])
    loo = []
    for i in np.where(e_nose)[0]:
        keep = np.arange(len(e_ids)) != i
        p, _, _ = warp(anchor_canon[keep], anchor_flame[keep], anchor_canon[i:i + 1])
        cp, _, _, _ = surf.closest(p)
        loo.append(np.linalg.norm(cp[0] - anchor_flame[i]) * 1000)
    loo = np.array(loo)
    print(f"leave-one-out (resmi {len(loo)} burun noktası): ort. {loo.mean():.2f} mm, maks. {loo.max():.2f} mm")

    # 3) Tüm kanonik köşeleri bük, FLAME yüzeyine izdüşür
    p, _, _ = warp(anchor_canon, anchor_flame, canon)
    cp, dist, tri, bary = surf.closest(p)
    lands_in_nose = np.array([any(int(x) in nose for x in f[ti]) for ti in tri])
    existing = set(e_ids.tolist())
    new_ids = [i for i in range(len(canon))
               if lands_in_nose[i] and i not in existing and dist[i] * 1000 <= MAX_PROJ_MM]
    rejected = [i for i in range(len(canon)) if lands_in_nose[i] and i not in existing and dist[i] * 1000 > MAX_PROJ_MM]

    ids = e_ids.tolist() + new_ids
    faces = e_face.tolist() + tri[new_ids].tolist()
    barys = e_bary.tolist() + bary[new_ids].tolist()
    source = ["flame_embedding"] * len(e_ids) + ["canonical_warp"] * len(new_ids)
    is_nose = [any(int(x) in nose for x in f[fi]) or int(i) in NOSE_EXTRA for i, fi in zip(ids, faces)]

    out = {
        "description": "MediaPipe Face Landmarker nokta id -> FLAME üçgeni + barisentrik koordinat",
        "flame": "FLAME 2023 Open (5023 köşe, 9976 üçgen)",
        "count": len(ids),
        "nose_count": int(sum(is_nose)),
        "mediapipe_ids": [int(x) for x in ids],
        "faces": [int(x) for x in faces],
        "bary": np.round(np.asarray(barys), 6).tolist(),
        "source": source,
        "is_nose": [bool(x) for x in is_nose],
        "loo_nose_error_mm": {"mean": round(float(loo.mean()), 2), "max": round(float(loo.max()), 2)},
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    print(f"eklenen burun noktası: {len(new_ids)} (yüzeye uzaklık ort. {dist[new_ids].mean() * 1000:.2f} mm); "
          f"uzak olduğu için atlanan: {len(rejected)}")
    print(f"toplam {len(ids)} nokta, burunda {sum(is_nose)}")
    print(f"eklenen id'ler: {sorted(new_ids)}")
    print(f"-> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
