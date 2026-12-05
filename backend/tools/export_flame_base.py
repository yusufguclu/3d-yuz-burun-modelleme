"""FLAME 2023 Open ortalama kafasını (beta = 0, ifade = 0, poz = 0) OBJ ve GLB olarak dışa aktarır.

Arayüz testi ve doku önbelleği için temel model. FLAME .pkl repoya girmez; assets/flame/ altına
indirilmiş olmalı. Birim metre; eksenler FLAME'in kendisi: Y yukarı, Z ileri (yüzün baktığı yön),
+X kişinin solu.

UV: flame2023_Open.pkl UV içermez. Kaynak --uv ile seçilir:
  flame  : FLAME sitesindeki UV'li şablon (assets/flame/ altında .obj ya da vt/ft içeren .npz)
  hybrid : yüz + burun tek ada (LSCM), kafanın geri kalanı xatlas — lisans riski yok, burunda dikiş yok
  xatlas : yalnız xatlas (burun ~16 adaya bölünür; önerilmez)
  none   : UV'siz (eski davranış)
UV varken GLB, UV dikişlerinde köşeleri çoğaltır. Her GLB köşesinin FLAME köşe numarası
`_FLAME_INDEX` özniteliğinde (float) durur; Three.js'te geometry.attributes._flame_index.
UV ayrıca assets/flame_uv.json'a yazılır (vt, ft, glb_to_flame) — B'nin doku önbelleği için.

Kullanım (repo kökünden):
  python backend/tools/export_flame_base.py --uv hybrid
  python backend/tools/export_flame_base.py --uv flame --uv-file assets/flame/head_template.obj
Çıktı: assets/flame_base.obj, assets/flame_base.glb, (UV varsa) assets/flame_uv.json
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
from pipeline.mesh_glb import split_seams, vertex_normals, write_glb  # noqa: E402
PKL = ROOT / "assets" / "flame" / "flame2023_Open.pkl"
OUT_OBJ = ROOT / "assets" / "flame_base.obj"
OUT_GLB = ROOT / "assets" / "flame_base.glb"
OUT_UV = ROOT / "assets" / "flame_uv.json"


class _ChumpyStub:
    """chumpy kurmadan .pkl açmak için: chumpy nesneleri yalnız taşınır, kullanılmaz."""

    def __init__(self, *a, **k):
        pass

    def __setstate__(self, state):
        self.__dict__.update(state if isinstance(state, dict) else {"state": state})


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith("chumpy"):
            return _ChumpyStub
        return super().find_class(module, name)


def load_flame(path):
    with open(path, "rb") as fh:
        d = _Unpickler(fh, encoding="latin1").load()
    v = np.asarray(d["v_template"], dtype=np.float32)
    f = np.asarray(d["f"], dtype=np.uint32)
    return v, f


# ---------------------------------------------------------------- UV kaynakları

def uv_from_file(path, f):
    """FLAME UV'li şablon: OBJ (v/vt yüzleri) ya da vt+ft içeren npz. Döner: vt (M,2), ft (F,3)."""
    path = Path(path)
    if path.suffix == ".npz":
        d = np.load(path)
        if {"uvs", "uv_faces", "vmapping"} <= set(d.files):  # B'nin uv_cache.py biçimi (ortak UV)
            vt, ft = np.asarray(d["uvs"], np.float32), np.asarray(d["uv_faces"], np.int64)
            fv = np.asarray(d["vmapping"], np.int64)[ft]
        else:
            vt, ft = np.asarray(d["vt"], np.float32), np.asarray(d["ft"], np.int64)
            fv = np.asarray(d["f"], np.int64) if "f" in d.files else None
    else:
        vt, ft, fv = [], [], []
        for ln in path.read_text().splitlines():
            if ln.startswith("vt "):
                vt.append([float(x) for x in ln.split()[1:3]])
            elif ln.startswith("f "):
                c = [p.split("/") for p in ln.split()[1:]]
                if len(c) != 3:
                    sys.exit(f"{path}: yalnız üçgen yüzler destekleniyor")
                fv.append([int(p[0]) - 1 for p in c])
                ft.append([int(p[1]) - 1 for p in c])
        vt, ft, fv = np.asarray(vt, np.float32), np.asarray(ft, np.int64), np.asarray(fv, np.int64)
    if fv is not None and not np.array_equal(fv, f.astype(np.int64)):
        ft = _reorder_to_flame(fv, ft, f.astype(np.int64))
    return vt, ft


def _reorder_to_flame(fv, ft, f):
    """UV dosyasının üçgenleri FLAME sırasında değilse (ör. B'nin UV'si adalara göre gruplu) FLAME
    sırasına ve köşe dönüşüne getirir. Üçgen kümesi FLAME'inkiyle aynı değilse durur."""
    index = {tuple(sorted(t)): i for i, t in enumerate(fv.tolist())}
    out = np.empty_like(ft)
    for i, tri in enumerate(f.tolist()):
        j = index.get(tuple(sorted(tri)))
        if j is None or len(index) != len(f):
            sys.exit("UV dosyasının üçgenleri FLAME 2023 Open ile eşleşmiyor; topoloji farklı")
        for r in range(3):  # aynı yönelimde döndür
            if np.roll(fv[j], -r).tolist() == tri:
                out[i] = np.roll(ft[j], -r)
                break
        else:
            sys.exit(f"UV dosyasında {i}. üçgenin yönü FLAME'e ters")
    return out


def uv_from_xatlas(v, f):
    import xatlas

    atlas = xatlas.Atlas()
    atlas.add_mesh(v, f)
    pack = xatlas.PackOptions()
    pack.resolution = 2048
    pack.padding = 8
    pack.bilinear = True
    atlas.generate(pack_options=pack)
    vmap, ft, vt = atlas[0]
    if not np.array_equal(vmap[ft], f.astype(vmap.dtype)):
        sys.exit("xatlas yüz sırasını değiştirdi; beklenmeyen durum")
    return vt.astype(np.float32), ft.astype(np.int64)


MASKS = ROOT / "assets" / "flame" / "FLAME_masks.pkl"
FACE_DENSITY = 3.0  # yüz adasının doğrusal texel yoğunluğu, kafanın geri kalanına göre


def lscm(v, f, pins):
    """Least Squares Conformal Maps (Lévy 2002). v (N,3), f (F,3) yerel indeksli; pins {köşe: (u, v)}."""
    from scipy.sparse import coo_matrix, vstack, hstack
    from scipy.sparse.linalg import spsolve

    p0, p1, p2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    e1, e2 = p1 - p0, p2 - p0
    x = e1 / np.linalg.norm(e1, axis=1, keepdims=True)
    nrm = np.cross(e1, e2)
    y = np.cross(nrm, x)
    y /= np.linalg.norm(y, axis=1, keepdims=True)
    q = np.zeros((len(f), 3, 2))  # üçgen başına yerel 2B koordinat
    q[:, 1, 0] = np.linalg.norm(e1, axis=1)
    q[:, 2, 0] = (e2 * x).sum(1)
    q[:, 2, 1] = (e2 * y).sum(1)
    dt = np.sqrt(np.abs(q[:, 1, 0] * q[:, 2, 1]))  # sqrt(2 * alan)
    rows, cols, wr, wi = [], [], [], []
    for k in range(3):
        a, b = q[:, (k + 2) % 3], q[:, (k + 1) % 3]
        rows.append(np.arange(len(f)))
        cols.append(f[:, k])
        wr.append((a[:, 0] - b[:, 0]) / dt)
        wi.append((a[:, 1] - b[:, 1]) / dt)
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    mr = coo_matrix((np.concatenate(wr), (rows, cols)), shape=(len(f), len(v))).tocsc()
    mi = coo_matrix((np.concatenate(wi), (rows, cols)), shape=(len(f), len(v))).tocsc()
    a = vstack([hstack([mr, -mi]), hstack([mi, mr])]).tocsc()  # [u; v] gerçek sistemi
    pin_idx = np.array(list(pins))
    pin_val = np.array([pins[i] for i in pin_idx])
    fixed = np.concatenate([pin_idx, pin_idx + len(v)])
    free = np.setdiff1d(np.arange(2 * len(v)), fixed)
    rhs = -a[:, fixed] @ np.concatenate([pin_val[:, 0], pin_val[:, 1]])
    af = a[:, free]
    sol = np.zeros(2 * len(v))
    sol[fixed] = np.concatenate([pin_val[:, 0], pin_val[:, 1]])
    sol[free] = spsolve((af.T @ af).tocsc(), af.T @ rhs)
    return np.stack([sol[:len(v)], sol[len(v):]], 1)


def uv_from_hybrid(v, f):
    """Yüz (burun dahil) tek ada (LSCM), kafanın geri kalanı xatlas; ikisi tek 2048 atlasa paketlenir."""
    import xatlas
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    with open(MASKS, "rb") as fh:
        masks = pickle.load(fh, encoding="latin1")
    region = np.zeros(len(v), bool)
    region[np.asarray(masks["face"])] = True  # burun dışı yüzeyi dahil; burun deliği içi değil
    fsel = region[f].all(1)
    f = f.astype(np.int64)
    ff, fr = f[fsel], f[~fsel]

    # --- yüz adası: LSCM; iğneler dış sınırın en solu ve en sağı (x ekseni -> u)
    fverts, floc = np.unique(ff, return_inverse=True)
    floc = floc.reshape(-1, 3)
    vf = v[fverts].astype(np.float64)
    e = np.sort(np.concatenate([floc[:, [0, 1]], floc[:, [1, 2]], floc[:, [2, 0]]]), 1)
    ue, cnt = np.unique(e, axis=0, return_counts=True)
    be = ue[cnt == 1]
    _, lab = connected_components(coo_matrix((np.ones(len(be)), (be[:, 0], be[:, 1])),
                                             shape=(len(vf), len(vf))), directed=False)
    bverts = np.unique(be)
    outer = bverts[lab[bverts] == np.bincount(lab[bverts]).argmax()]  # en uzun sınır döngüsü
    i0, i1 = outer[np.argmin(vf[outer, 0])], outer[np.argmax(vf[outer, 0])]
    d = np.linalg.norm(vf[i1] - vf[i0])
    uvf = lscm(vf, floc, {int(i0): (0.0, 0.0), int(i1): (d, 0.0)})
    t = uvf[floc]
    signed = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    if (signed < 0).sum() > len(signed) / 2:  # ayna görüntüsü çıktıysa çevir
        uvf[:, 0] *= -1
        signed = -signed
    flips = int((signed <= 0).sum())
    if np.corrcoef(uvf[:, 1], vf[:, 1])[0, 1] < 0:  # yüz dik dursun (alın üstte); 180° dönme yönü korur
        uvf *= -1
    # dünya ölçeğine getir (UV alanı = 3B alan), sonra yüz yoğunluğunu artır
    tri3 = vf[floc]
    a3 = 0.5 * np.linalg.norm(np.cross(tri3[:, 1] - tri3[:, 0], tri3[:, 2] - tri3[:, 0]), axis=1).sum()
    uvf *= np.sqrt(a3 / (0.5 * np.abs(signed).sum())) * FACE_DENSITY

    # --- geri kalan: xatlas, sonra dünya ölçeğine
    rverts, rloc = np.unique(fr, return_inverse=True)
    rloc = rloc.reshape(-1, 3)
    at = xatlas.Atlas()
    at.add_mesh(v[rverts], rloc)
    at.generate()
    rmap, rft, rvt = at[0]
    if not np.array_equal(rmap[rft], rloc.astype(rmap.dtype)):
        sys.exit("xatlas yüz sırasını değiştirdi; beklenmeyen durum")
    rvt = rvt * np.array([at.width, at.height]) / at.texels_per_unit

    # --- tek atlasa paketle (adalar UV bağlantısından çıkar, ölçek korunur)
    pk = xatlas.Atlas()
    pk.add_uv_mesh(uvf.astype(np.float32), floc.astype(np.uint32))
    pk.add_uv_mesh(rvt.astype(np.float32), rft.astype(np.uint32))
    po = xatlas.PackOptions()
    po.resolution = 2048
    po.padding = 8
    po.bilinear = True
    po.rotate_charts = False  # yüz adası dik kalsın (B ve C dokuyu okurken)
    po.rotate_charts_to_axis = False
    pk.generate(pack_options=po)
    (fm, fft, fvt), (rm, rft2, rvt2) = pk[0], pk[1]

    vt = np.concatenate([fvt, rvt2]).astype(np.float32)
    ft = np.zeros((len(f), 3), np.int64)
    ft[np.where(fsel)[0]] = fft
    ft[np.where(~fsel)[0]] = rft2 + len(fvt)
    # paketleyici köşeleri yeniden sıralar: (eski yerel köşe -> yeni UV) eşlemesi yüzlerle tutarlı mı
    if not (np.array_equal(fm[fft], floc.astype(fm.dtype)) and np.array_equal(rm[rft2], rft.astype(rm.dtype))):
        sys.exit("xatlas paketleme yüz sırasını değiştirdi; beklenmeyen durum")
    print(f"yüz adası: {len(ff)} üçgen, LSCM ters dönen üçgen: {flips}; geri kalan {len(fr)} üçgen xatlas")
    return vt, ft


# ---------------------------------------------------------------- yazıcılar

def write_obj(path, v, n, f, vt=None, ft=None):
    lines = ["# FLAME 2023 Open ortalama kafa (beta=0). Birim: metre. Y yukarı, Z ileri, +X kişinin solu.",
             "# FLAME: flame.is.tue.mpg.de, CC-BY-4.0",
             "o flame_base"]
    lines += [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in v]
    lines += [f"vn {x:.6f} {y:.6f} {z:.6f}" for x, y, z in n]
    if vt is None:
        lines += [f"f {a}//{a} {b}//{b} {c}//{c}" for a, b, c in f + 1]
    else:
        lines += [f"vt {u:.6f} {w:.6f}" for u, w in vt]
        lines += [f"f {a}/{ta}/{a} {b}/{tb}/{b} {c}/{tc}/{c}" for (a, b, c), (ta, tb, tc) in zip(f + 1, ft + 1)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # Windows konsolu (cp1252)
    ap = argparse.ArgumentParser()
    ap.add_argument("--uv", choices=["flame", "hybrid", "xatlas", "none"], default="none")
    ap.add_argument("--uv-file", help="--uv flame için UV dosyası: .obj, vt/ft .npz ya da B'nin uv_template_*.npz'i")
    args = ap.parse_args()

    v, f = load_flame(PKL)
    n = vertex_normals(v, f)
    if args.uv == "none":
        write_obj(OUT_OBJ, v, n, f)
        write_glb(OUT_GLB, v, n, f)
        print(f"{len(v)} köşe, {len(f)} üçgen, UV yok")
    else:
        if args.uv == "flame":
            if not args.uv_file:
                sys.exit("--uv flame için --uv-file gerekli")
            vt, ft = uv_from_file(args.uv_file, f)
            source = f"dosya: {Path(args.uv_file).name}"
        elif args.uv == "hybrid":
            vt, ft = uv_from_hybrid(v, f)
            source = f"hybrid: yüz (burun dahil) LSCM tek ada (yoğunluk x{FACE_DENSITY}), geri kalan xatlas; 2048, padding 8"
        else:
            vt, ft = uv_from_xatlas(v, f)
            source = "xatlas (2048, padding 8)"
        write_obj(OUT_OBJ, v, n, f, vt, ft)
        gv, gn, guv, gf, g2f = split_seams(v, n, f, vt, ft)
        write_glb(OUT_GLB, gv, gn, gf, guv, g2f)
        OUT_UV.write_text(json.dumps({
            "source": source, "flame_vertices": int(len(v)), "faces": int(len(f)),
            "uv_count": int(len(vt)), "glb_vertices": int(len(gv)),
            "vt": np.round(vt, 6).tolist(), "ft": ft.tolist(), "glb_to_flame": g2f.tolist(),
        }, separators=(",", ":")), encoding="utf-8")
        print(f"UV kaynağı: {source}")
        print(f"{len(v)} FLAME köşesi, {len(vt)} UV noktası, GLB'de {len(gv)} köşe (dikişte çoğaltılmış), {len(f)} üçgen")
        print(f"-> {OUT_UV.relative_to(ROOT)}")
    print(f"boyut (m): {np.round(v.max(0) - v.min(0), 4).tolist()}")
    print(f"-> {OUT_OBJ.relative_to(ROOT)}\n-> {OUT_GLB.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
