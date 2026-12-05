"""Tarama kipi (D): gerçek 3B taramaya karşı burun doğruluğu; yalnız SAYISAL özet.

eval_faces.py klasörde `tarama/scan.obj` + `tarama/lmk.pp` (NoW doğrulama seti biçimi: 7 nokta, MeshLab
PickedPoints) bulursa bu kipi kullanır. Profil hakemine gerek yoktur; tüm fotoğraflar akışa girer.

Yöntem:
1. Oturtma bir kez; her ayarda refine_nose derin kopya üzerinde (eval_faces ile aynı ayarlar).
2. Hizalama BURUN_NOSE=0 modeliyle bir kez bulunur ve tüm ayarlarda sabit kalır (hakem kamerası gibi):
   - 7 nokta → benzerlik (ölçek dahil). Taramadaki noktaların sırası belirsiz olduğundan göz/ağız sağ-sol
     ve burun noktası (uç 1 / 4 / subnazale 2) adaylarından artığı en küçük olan seçilir.
   - Sonra yalnız BURUN DIŞI yüz köşeleriyle benzerlik ICP'si (burun hatası hizalamada saklanmasın).
   - Ölçek de serbest: mutlak boy hatası ayrı sütun ("ölçek"); burun biçimi ondan bağımsız ölçülür.
3. Burun bölgesi taramada bir kez seçilir: en yakın model köşesi FLAME burun maskesinde olan ve modele
   10 mm'den yakın tarama köşeleri. Uzaklık: tarama noktası → model yüzeyi (model ~0,5 mm'ye
   bölünür), işaret model normaliyle (+ = tarama modelin dışında, yani model burada eksik/geride).
4. Sırt: burun noktalarından nasion–pronasale arası ve orta hatta (|x| < 6 mm) olanlar; işaretli ortalama.
5. Kemer: x = 0 kesitinde (orta hat profili) kök–uç kirişinden ORTALAMA işaretli sapma (+ = kemer),
   taramada ve modelde AYNI iki yükseklikte (kök = taramada nasion çevresindeki en derin nokta,
   uç = pronasale çevresindeki en önde nokta).
Gizlilik: tarama, mesh, nokta ya da kesit dizisi basılmaz/kaydedilmez; yalnız skaler.
"""
from __future__ import annotations

import copy
import re
import time
import uuid
from itertools import product
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from pipeline import nose
from pipeline.context import Context

ICP_ITERS = 30
NOSE_MAX_MM = 10.0
SUBDIV_M = 0.0005


# ------------------------------------------------------------------ okuma

def load_obj(path: Path) -> tuple[np.ndarray, np.ndarray]:
    vs, fs = [], []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("v "):
                vs.append(line.split()[1:4])
            elif line.startswith("f "):
                idx = [int(t.split("/")[0]) for t in line.split()[1:]]
                for k in range(1, len(idx) - 1):  # çokgen → üçgen yelpazesi
                    fs.append((idx[0], idx[k], idx[k + 1]))
    V = np.asarray(vs, np.float64)
    F = np.asarray(fs, np.int64)
    F = np.where(F > 0, F - 1, F + len(V))
    return V, F


def load_pp(path: Path) -> np.ndarray:
    t = Path(path).read_text(encoding="utf-8", errors="replace")
    pts = []
    for attrs in re.findall(r"<point\b([^>]*)/?>", t):
        g = {k: float(v) for k, v in re.findall(r'\b([xyz])="([^"]+)"', attrs)}
        pts.append((g["x"], g["y"], g["z"]))
    return np.asarray(pts, np.float64)


# ------------------------------------------------------------------ geometri yardımcıları

def umeyama(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """dst ≈ s R src + t (3B benzerlik)."""
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    U, S, Vt = np.linalg.svd(b.T @ a)
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    s = float((S * np.diag(D)).sum() / (a ** 2).sum())
    return s, R, md - s * R @ ms


def apply(sim, X):
    s, R, t = sim
    return s * X @ R.T + t


def model_lmk7_candidates(verts: np.ndarray) -> dict[str, np.ndarray]:
    """NoW'un 7 noktası (göz köşeleri ×4, burun, ağız köşeleri ×2) için model aday sıraları."""
    from pipeline.flame import get_flame

    fl = get_flame()
    F = fl.faces_np[fl.lmk.faces]
    L = (verts[F] * fl.lmk.bary[..., None]).sum(1)
    ids = list(np.asarray(fl.lmk.mp_ids))
    P = lambda mp: L[ids.index(mp)]  # noqa: E731
    out = {}
    for nose_id, flip in product((1, 4, 2), (False, True)):
        eyes = [33, 133, 362, 263]
        mouth = [61, 291]
        if flip:
            eyes, mouth = eyes[::-1], mouth[::-1]
        out[f"burun{nose_id}{'-ayna' if flip else ''}"] = np.stack([P(i) for i in eyes] + [P(nose_id)] + [P(i) for i in mouth])
    return out


def section_profile(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """x = 0 düzlemi kesiti (model çerçevesi), (N, 2) [y, z]. Yalnız bellekte."""
    import trimesh

    segs = trimesh.intersections.mesh_plane(trimesh.Trimesh(V, F, process=False), [1.0, 0, 0], [0.0, 0, 0])
    if segs is None or len(segs) == 0:
        return np.zeros((0, 2))
    # kesit parçaları 0,2 mm aralıkla örneklenir (uç noktalar seyrek: aynı yükseklikte yalnız ense kalmasın)
    a, b = segs[:, 0, 1:3], segs[:, 1, 1:3]
    n = np.maximum(1, np.ceil(np.linalg.norm(b - a, axis=1) / 0.0002)).astype(int)
    t = np.concatenate([np.linspace(0, 1, k + 1) for k in n])
    rep = np.repeat(np.arange(len(segs)), n + 1)
    return a[rep] + (b[rep] - a[rep]) * t[:, None]


def front_z(prof: np.ndarray, y: float, half: float = 0.0008) -> float | None:
    """y çevresindeki (±half m) kesit noktalarının en öndeki z'si (yüzün önü = büyük z)."""
    m = np.abs(prof[:, 0] - y) <= half
    return float(prof[m, 1].max()) if m.any() else None


def chord_hump_mm(prof: np.ndarray, y_nas: float, y_tip: float) -> float:
    """Kök (y_nas) – uç (y_tip) kirişinden en büyük işaretli sapma, mm (+ = önde/kemer)."""
    zn, zt = front_z(prof, y_nas), front_z(prof, y_tip)
    if zn is None or zt is None:
        raise ValueError("kesitte kök/uç yüksekliği yok")
    ys = np.arange(min(y_nas, y_tip) + 0.001, max(y_nas, y_tip) - 0.001, 0.0005)
    zs = [front_z(prof, y, 0.0004) for y in ys]
    pts = np.array([(y, z) for y, z in zip(ys, zs) if z is not None and z > min(zn, zt) - 0.03])
    if len(pts) < 5:
        raise ValueError("sırt kesiti çok kısa")
    a, b = np.array([y_nas, zn]), np.array([y_tip, zt])
    u = b - a
    n = np.array([-u[1], u[0]]) / np.linalg.norm(u)
    if n[1] < 0:  # +z (ön) yönüne
        n = -n
    dev = (pts - a) @ n
    # en büyük |sapma| kök çentiğinde kalıyor ve kemere duyarsız (sentetikte ölçüldü): sırt boyunca ortalama
    return float(dev.mean() * 1000)


# ------------------------------------------------------------------ hizalama ve puan

class ScanRef:
    """Taramanın model çerçevesine sabit hizalaması + bir kez seçilen burun bölgesi."""

    def __init__(self, scan_V, scan_F, lmk7, base_verts, faces):
        nose_idx, face_idx, an = nose._static()
        self.an = an
        cands = model_lmk7_candidates(base_verts)
        best = None
        for name, M in cands.items():
            sim = umeyama(lmk7, M)  # tarama → model
            r = np.linalg.norm(apply(sim, lmk7) - M, axis=1).mean()
            if best is None or r < best[0]:
                best = (r, name, sim)
        self.lmk_mm, self.lmk_variant, sim = best[0] * 1000, best[1], best[2]
        # birim: model metre; tarama mm ise s ≈ 0.001
        self.unit_to_m = 0.001 if sim[0] < 0.01 else 1.0
        nose_set = set(np.asarray(nose_idx).tolist())
        face_only = np.array([i for i in np.asarray(face_idx) if i not in nose_set])
        # burun bandının hemen çevresini de hizalamaya katma (kanat/yanak birleşimi)
        nb = base_verts[np.asarray(nose_idx)]
        tree_n = cKDTree(nb)
        far = tree_n.query(base_verts[face_only])[0] > 0.008
        src_idx = face_only[far]
        target = base_verts[src_idx]
        tree_s = cKDTree(scan_V)
        for _ in range(ICP_ITERS):
            st = apply(sim, scan_V)
            tree_t = cKDTree(st)
            d, j = tree_t.query(target)
            ok = d < max(0.003, np.percentile(d, 90))
            sim = umeyama(scan_V[j[ok]], target[ok])
        self.sim = sim
        st = apply(sim, scan_V)
        self.scan_m = st
        self.scan_F = scan_F
        self.scale = 1.0 / (sim[0] / self.unit_to_m)  # model boyu / tarama boyu (1 = doğru ölçek)
        d, j = cKDTree(target).query(st)
        self.align_mm = float(np.mean(d[d < 0.005]) * 1000) if (d < 0.005).any() else None
        # burun bölgesi: en yakın model köşesi burun maskesinde, modele < 10 mm
        dv, jv = cKDTree(base_verts).query(st)
        in_nose = np.isin(jv, np.asarray(nose_idx)) & (dv < NOSE_MAX_MM / 1000)
        self.nose_pts = st[in_nose]
        y_n, y_t = base_verts[an["nasion"], 1], base_verts[an["pronasale"], 1]
        self.dorsum = (self.nose_pts[:, 1] < y_n) & (self.nose_pts[:, 1] > y_t) & (np.abs(self.nose_pts[:, 0]) < 0.006)
        # burun dışı yüz noktaları (hizalama kalitesi)
        in_face = np.isin(jv, src_idx) & (dv < 0.005)
        self.face_pts = st[in_face]
        # kemer yükseklikleri taramadan: kök = nasion ±1 cm içinde en derin, uç = pronasale ±1 cm içinde en önde
        prof = section_profile(st, scan_F)
        self.scan_prof = prof
        self.y_nas = self.y_tip = None
        if len(prof):
            ys = np.arange(y_n - 0.010, y_n + 0.008, 0.0005)
            zs = [(y, front_z(prof, y, 0.0004)) for y in ys]
            zs = [(y, z) for y, z in zs if z is not None]
            yt = np.arange(y_t - 0.010, y_t + 0.010, 0.0005)
            zt = [(y, front_z(prof, y, 0.0004)) for y in yt]
            zt = [(y, z) for y, z in zt if z is not None]
            if zs and zt:
                self.y_nas = min(zs, key=lambda e: e[1])[0]
                self.y_tip = max(zt, key=lambda e: e[1])[0]

    def score(self, verts: np.ndarray, faces: np.ndarray) -> dict:
        import trimesh

        m = trimesh.Trimesh(verts, faces, process=False)
        v2, f2 = trimesh.remesh.subdivide_to_size(m.vertices, m.faces, max_edge=SUBDIV_M)
        dm = trimesh.Trimesh(v2, f2, process=False)
        n = dm.vertex_normals
        tree = cKDTree(dm.vertices)

        def signed(P):
            d, j = tree.query(P)
            return (P - dm.vertices[j]).__mul__(n[j]).sum(1) * 1000, d * 1000

        out = {}
        if len(self.nose_pts):
            s, _ = signed(self.nose_pts)
            out.update(burun_ort=round(float(np.abs(s).mean()), 2), burun_p95=round(float(np.percentile(np.abs(s), 95)), 2),
                       burun_isaretli=round(float(s.mean()), 2), burun_nokta=int(len(s)))
            if self.dorsum.any():
                out["sirt_isaretli"] = round(float(s[self.dorsum].mean()), 2)
                out["sirt_ort"] = round(float(np.abs(s[self.dorsum]).mean()), 2)
        if len(self.face_pts):
            s, _ = signed(self.face_pts)
            out["yuz_disi_ort"] = round(float(np.abs(s).mean()), 2)
        if self.y_nas is not None:
            try:
                ks = chord_hump_mm(self.scan_prof, self.y_nas, self.y_tip)
                km = chord_hump_mm(section_profile(verts, faces), self.y_nas, self.y_tip)
                out.update(kemer_tarama=round(ks, 2), kemer_model=round(km, 2), kemer_fark=round(km - ks, 2))
            except Exception as exc:
                out["kemer_hata"] = f"{type(exc).__name__}: {exc}"
        return out


def evaluate_scan(name: str, views, scan_dir: Path, settings, tmp: Path, extra_rows=None, scan=None) -> dict:
    """Bir kişi: oturtma bir kez, her ayar derin kopya; tarama hizası BURUN_NOSE=0 modeliyle sabit.
    scan: (V, F, lmk7) verilirse dosyadan okunmaz (sentetik sınama)."""
    from eval_faces import _gate_summary, setting_env
    from pipeline import fit
    from pipeline.flame import get_flame

    faces = get_flame().faces_np
    res = {"kisi": name, "katlar": [], "tarama": {}, "fotograflar": {}}
    for v in views:
        q = v.qc or {}
        res["fotograflar"][v.index] = {
            "dosya": v.filename, "tur": v.kind, "yuva": v.slot, "yaw": q.get("yaw"), "pitch": q.get("pitch"),
            "yuz": q.get("face_found"), "roller": ",".join(v.roles or []), "profil": [], "kenar": [], "hata": q.get("error")}
    T = res["tarama"]
    if not any(v.kind in ("image", "frame") and v.slot == "front" and v.qc.get("face_found") for v in views):
        T["atlandi"] = "yüzü bulunan ön fotoğraf yok (akış burada durur)"
        return res
    ctx = Context(model_id=f"eval-{uuid.uuid4().hex[:8]}", out_dir=tmp / "out", work_dir=tmp / "work")
    ctx.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    g = fit.fit_geometry(views, ctx)
    T["fit_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    if g is None:
        T["atlandi"] = f"oturtma yok: {ctx.debug.get('fit')}"
        return res
    g.glb_path = None
    base = np.asarray(g.vertices, np.float64)
    if scan is None:
        sV, sF = load_obj(scan_dir / "scan.obj")
        lm = load_pp(scan_dir / "lmk.pp")
    else:
        sV, sF, lm = scan
    t1 = time.perf_counter()
    ref = ScanRef(sV, sF, lm, base, faces)
    T.update(hiza_ms=round((time.perf_counter() - t1) * 1000, 1), nokta_artik_mm=round(ref.lmk_mm, 2),
             nokta_sirasi=ref.lmk_variant, hiza_mm=None if ref.align_mm is None else round(ref.align_mm, 2),
             olcek=round(ref.scale, 3), burun_nokta=int(len(ref.nose_pts)), sirt_nokta=int(ref.dorsum.sum()),
             kemer_yukseklik=ref.y_nas is not None)
    rows = []
    for sname, env, mc in settings:
        with setting_env(env, mc):
            gg = copy.deepcopy(g)
            t2 = time.perf_counter()
            gg = nose.refine_nose(gg, views, ctx)
            ms = round((time.perf_counter() - t2) * 1000, 1)
        rep = gg.metrics.get("nose")
        row = {"ayar": sname, **_gate_summary(rep), "refine_ms": ms}
        row.update(ref.score(np.asarray(gg.vertices, np.float64), faces))
        rows.append(row)
        if sname == "varsayılan" and rep:
            by_vid = {f"{v.slot or 'view'}#{v.index}": v.index for v in views}
            for p in rep.get("profiles", []):
                i = by_vid.get(p.get("view"))
                if i is None:
                    continue
                if p.get("kind") == "kenar":
                    res["fotograflar"][i]["kenar"].append(p.get("points") if "skip" not in p else f"hata: {p['skip']}")
                else:
                    res["fotograflar"][i]["profil"].append(f"red ({p['skip']})" if "skip" in p else f"kabul {p.get('cam_mm')} mm")
    if extra_rows is not None:
        for label, vv in extra_rows(base):
            r = {"ayar": label, "kahin": True}
            try:
                r.update(ref.score(vv, faces))
            except Exception as exc:
                r["neden"] = f"{type(exc).__name__}: {exc}"
            rows.append(r)
    T["satirlar"] = rows
    return res


def _f(x, w=6):
    if x is None:
        return "—".rjust(w)
    if isinstance(x, bool):
        return ("evet" if x else "hayır").rjust(w)
    if isinstance(x, float):
        return f"{x:.2f}".rjust(w)
    return str(x).rjust(w)


TT_COLS = ["kisi", "ayar", "burun_ort", "burun_p95", "burun_isaretli", "sirt_isaretli", "kemer_tarama", "kemer_model",
           "kemer_fark", "yuz_disi_ort", "uygulandi", "modlar", "serbest", "profil_kabul", "profil_red", "kenar_gorunum",
           "neden", "serbest_neden", "refine_ms", "olcek", "hiza_mm", "nokta_artik_mm"]


def table_rows(results) -> list[dict]:
    rows = []
    for r in results:
        T = r.get("tarama") or {}
        if not T:
            continue
        if T.get("atlandi"):
            rows.append({"kisi": r["kisi"], "neden": T["atlandi"]})
            continue
        for s in T["satirlar"]:
            rows.append({"kisi": r["kisi"], "olcek": T.get("olcek"), "hiza_mm": T.get("hiza_mm"),
                         "nokta_artik_mm": T.get("nokta_artik_mm"), **s})
    return rows


def print_table(results) -> None:
    scan_res = [r for r in results if r.get("tarama")]
    if not scan_res:
        return
    print("\n=== Tablo 2T: kişi × ayar, gerçek taramaya karşı (mm; hizalama BURUN_NOSE=0 modeliyle sabit) ===")
    print("  burun = taramanın burun bölgesi → model yüzeyi; işaret + = model burada eksik/geride; sırt = orta hat kök–uç")
    agg: dict[str, list] = {}
    for r in scan_res:
        T = r["tarama"]
        print(f"\n[{r['kisi']}]", end=" ")
        if T.get("atlandi"):
            print(f"atlandı: {T['atlandi']}")
            continue
        print(f"hizalama: 7 nokta artığı {_f(T.get('nokta_artik_mm'), 0)} mm ({T.get('nokta_sirasi')}), burun dışı yüz "
              f"{_f(T.get('hiza_mm'), 0)} mm, ölçek {_f(T.get('olcek'), 0)}, burun noktası {T.get('burun_nokta')}, "
              f"sırt {T.get('sirt_nokta')}" + ("" if T.get("kemer_yukseklik") else ", KEMER YÜKSEKLİĞİ YOK"))
        print(f"  {'ayar':30} {'|d|':>6} {'%95':>6} {'işaret':>6} {'sırt±':>6} {'kemerT':>6} {'kemerM':>6} {'k.fark':>6} "
              f"{'dışı':>6} {'uyg.':>5} {'mod':>5} {'serb':>5} {'p+/-':>5} {'kenar':>5} {'ms':>7}  neden")
        for s in T["satirlar"]:
            why = "; ".join(x for x in (s.get("neden"), s.get("serbest_neden"),
                                        s.get("kemer_hata") and f"kemer: {s['kemer_hata']}") if x)
            pr = f"{s.get('profil_kabul', '')}/{s.get('profil_red', '')}" if "profil_kabul" in s else "—"
            print(f"  {s['ayar'][:30]:30} {_f(s.get('burun_ort'))} {_f(s.get('burun_p95'))} {_f(s.get('burun_isaretli'))} "
                  f"{_f(s.get('sirt_isaretli'))} {_f(s.get('kemer_tarama'))} {_f(s.get('kemer_model'))} {_f(s.get('kemer_fark'))} "
                  f"{_f(s.get('yuz_disi_ort'))} {_f(s.get('uygulandi'), 5)} {_f(s.get('modlar'), 5)} {_f(s.get('serbest'), 5)} "
                  f"{pr:>5} {_f(s.get('kenar_gorunum'), 5)} {_f(s.get('refine_ms'), 7)}  {why}")
            agg.setdefault(s["ayar"], []).append(s)
    if len(scan_res) > 1:
        print(f"\n=== Tablo 2T özet: {len(scan_res)} kişi, ayar başına ortalama (medyan) ===")
        print(f"  {'ayar':30} {'n':>3} {'|d|':>12} {'%95':>12} {'sırt±':>12} {'|k.fark|':>12} {'uygulandı':>9}")
        for a, ss in agg.items():
            def mm(k, absval=False):
                v = [abs(s[k]) if absval else s[k] for s in ss if s.get(k) is not None]
                return f"{np.mean(v):5.2f} ({np.median(v):4.2f})" if v else "—".rjust(12)
            print(f"  {a[:30]:30} {len(ss):3d} {mm('burun_ort'):>12} {mm('burun_p95'):>12} {mm('sirt_isaretli'):>12} "
                  f"{mm('kemer_fark', True):>12} {sum(1 for s in ss if s.get('uygulandi')):>4}/{len(ss):<4}")
