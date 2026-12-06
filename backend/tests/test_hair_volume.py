"""Saç hacmi (hair_volume.py) sentetik testleri. Kullanım: python -m backend.tests.test_hair_volume"""
from __future__ import annotations

import os
import pickle
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.sparse import identity
from scipy.sparse.linalg import spsolve

from backend.pipeline import hair_volume, silhouette
from backend.pipeline.hair_volume import HeadObs, scalp_weights, smoothstep
from backend.pipeline.context import Context, Geometry, View
from backend.pipeline.hair_volume import inflate_scalp as _inflate_scalp
from backend.pipeline.hair_volume import refine_hair
from backend.pipeline.uv_cache import DEFAULT_BASE_OBJ, ROOT, compute_vertex_normals, load_obj_geometry

V0, F = load_obj_geometry(DEFAULT_BASE_OBJ)
N0 = compute_vertex_normals(V0, F)
with open(ROOT / "assets/flame/FLAME_masks.pkl", "rb") as _fh:
    _MASKS = pickle.load(_fh, encoding="latin1")


# ---------------------------------------------------------------- ortak sentetik veri (Parça 2)

def _cam(yaw_deg: float) -> dict:
    return {"R": silhouette.R_FRONT @ silhouette._rot_y(yaw_deg), "t": np.array([0.0, -0.01, 0.6]),
            "f": 1500.0, "cx": 450.0, "cy": 600.0, "width": 900, "height": 1200}


def _project(V, R, t, f, cx, cy):
    pc = np.asarray(V, np.float64) @ np.asarray(R).T + np.asarray(t)
    return f * pc[:, :2] / pc[:, 2:3] + np.array([cx, cy]), pc[:, 2]


def _mask(V, cam: dict) -> np.ndarray:
    """İzdüşüm + üçgenlerin birleşimi. silhouette.render_mask kullanılmaz: tek fillPoly çağrısı çift-tek
    kuralıyla doldurur, başın önü ile arkası üst üste binince maske delik delik olur. Her üçgen ayrı
    doldurulur (render_mask ile aynı 2 bit alt piksel); çözücünün çizicisinden bağımsız gerçek veri."""
    p, z = _project(V, cam["R"], cam["t"], cam["f"], cam["cx"], cam["cy"])
    m = np.zeros((cam["height"], cam["width"]), np.uint8)
    faces = F.astype(np.int64)
    for tri in np.round(p[faces[(z[faces] > 0).all(1)]] * 4).astype(np.int32):
        cv2.fillConvexPoly(m, tri, 1, cv2.LINE_8, 2)
    return m.astype(bool)


def _obs(V, yaws) -> list[HeadObs]:
    out = []
    for yaw in yaws:
        c = _cam(yaw)
        out.append(HeadObs(f"yaw{yaw:+.0f}", _mask(V, c), c["R"], c["t"], c["f"], c["cx"], c["cy"]))
    return out


def _true_volume():
    """(V_true, idx, w, δ): tepede 12 mm, kulak altına doğru sönen bilinen saç hacmi (δ metre)."""
    idx, w = scalp_weights()
    d = 0.012 * smoothstep((V0[idx, 1] + 0.04) / 0.10)
    V_true = V0.copy()
    V_true[idx] += (w * d)[:, None] * N0[idx]
    return V_true, idx, w, d


def _add_side_curtains(o: HeadObs, V, width_px: int) -> None:
    """Omuza inen uzun saç: kulak köşelerinin bu görünümdeki en üst satırından görüntü altına kadar,
    maskesi olan her satırda baş maskesini o satırın en sol ve en sağ pikselinin ötesine width_px
    uzatır (perde baş çizgisine satır satır yapışık; kulak üstünden de geçer)."""
    ears = np.concatenate([_MASKS["left_ear"], _MASKS["right_ear"]]).astype(np.int64)
    p, _ = _project(np.asarray(V)[ears], o.R, o.t, o.f, o.cx, o.cy)
    top = max(0, int(np.floor(p[:, 1].min())))
    width = o.mask.shape[1]
    for r in range(top, o.mask.shape[0]):
        xs = np.flatnonzero(o.mask[r])
        if len(xs):
            o.mask[r, max(0, xs[0] - width_px):xs[0]] = True
            o.mask[r, xs[-1] + 1:min(width, xs[-1] + 1 + width_px)] = True


def inflate_scalp(verts, faces, obs, **kw):
    """hair_volume.inflate_scalp'ı çağırır; çağrı süresini ve rapor özetini yazdırır."""
    t0 = time.perf_counter()
    V, rep = _inflate_scalp(verts, faces, obs, **kw)
    ms = 1000.0 * (time.perf_counter() - t0)
    iou = " ".join(f"{a:.4f}->{b:.4f}" for a, b in zip(rep["iou_before"], rep["iou_after"]))
    print(f"  inflate_scalp {ms:.0f} ms | views={rep['views']} applied={rep['applied']} "
          f"IoU {iou or '-'} | max {rep['max_mm']:.2f} mean {rep['mean_mm']:.2f} lap {rep['lap_mm']:.2f} "
          f"(w·δ {rep['lap_applied_mm']:.2f}) mm | capped={rep.get('capped')} "
          f"({100.0 * rep.get('capped_frac', 0.0):.1f}%)"
          + (f" | forced, kapı: {rep['gate']}" if rep.get("forced") else "")
          + (f" | {rep['reason']}" if rep.get("reason") else ""))
    return V, rep


def _uniform_volume(mm: float) -> np.ndarray:
    """Kafa derisinin her yerinde aynı kalınlıkta saç (uygulanan w·δ, δ = mm sabit)."""
    idx, w = scalp_weights()
    V = V0.copy()
    V[idx] += (w * mm / 1000.0)[:, None] * N0[idx]
    return V


def _smooth_field(c_mm: float = 15.0, lam: float = 50.0) -> np.ndarray:
    """Kafa derisinde düzgün δ alanı (m): argmin ‖δ − c‖² + λ ‖L δ‖² (dış komşular 0, sınırda yumuşak söner)."""
    L = hair_volume._scalp_laplacian()
    n = L.shape[0]
    return spsolve((identity(n) + lam * (L.T @ L)).tocsc(), np.full(n, c_mm / 1000.0))


# ---------------------------------------------------------------- akış (refine_hair) için sentetik sahne

def _view(i: int, kind: str, slot, yaw: float, sharp: float | None = None, image: bool = True) -> View:
    return View(index=i, filename=f"v{i}", path=Path(f"v{i}"), kind=kind, slot=slot, yaw=yaw,
                image=np.zeros((4, 3, 3), np.uint8) if image else None,
                qc={"sharpness": sharp} if sharp is not None else {})


def _camera(i: int, yaw: float) -> dict:
    return dict(_cam(yaw), view_index=i)


class _FakeObserve:
    """observe_head yerine: segmentasyon yok, verilen mesh'in o kameradaki sentetik maskesi; çağrıları sayar."""

    def __init__(self, V, exc: Exception | None = None):
        self.V, self.exc, self.calls = V, exc, 0

    def __call__(self, view_id, rgb, cam, max_side=512):
        self.calls += 1
        if self.exc is not None:
            raise self.exc
        return HeadObs(view_id, _mask(self.V, cam), cam["R"], cam["t"], cam["f"], cam["cx"], cam["cy"])


def _run_refine(g: Geometry, views, observe, env: str | None = "1") -> Geometry:
    """refine_hair'i sahte segmentasyonla çalıştırır (model dosyası olmasa da); BURUN_HAIR=env
    (varsayılan "1": saç hacmi akışta varsayılan kapalı, bu yardımcı açık yolu sınar)."""
    saved = (hair_volume.observe_head, silhouette.available, os.environ.get("BURUN_HAIR"))
    hair_volume.observe_head = observe
    silhouette.available = lambda: True
    if env is None:
        os.environ.pop("BURUN_HAIR", None)
    else:
        os.environ["BURUN_HAIR"] = env
    try:
        return refine_hair(g, views, _ctx(False))
    finally:
        hair_volume.observe_head, silhouette.available = saved[0], saved[1]
        if saved[2] is None:
            os.environ.pop("BURUN_HAIR", None)
        else:
            os.environ["BURUN_HAIR"] = saved[2]


# ---------------------------------------------------------------- testler

def test_scalp_weights():
    idx, w = scalp_weights()
    m = pickle.load(open(ROOT / "assets/flame/FLAME_masks.pkl", "rb"), encoding="latin1")
    face_like = np.concatenate([m[k] for k in ("face", "forehead", "left_ear", "right_ear", "neck")])
    assert len(idx) > 300 and w.min() >= 0.0 and w.max() <= 1.0
    assert not np.isin(idx, face_like).any()              # alın/yüz/kulak oynamaz (odak 4)
    assert w[np.argmax(V0[idx, 1])] > 0.99                # tepe tam ağırlıklı


def test_recovers_known_volume():
    V_true, idx, w, d_true = _true_volume()
    V, rep = inflate_scalp(V0, F, _obs(V_true, (0.0, 45.0, -45.0)))
    assert rep["applied"] and min(rep["iou_after"]) >= 0.98
    assert all(a >= b for a, b in zip(rep["iou_after"], rep["iou_before"]))
    d_est = np.einsum("ij,ij->i", V[idx] - V0[idx], N0[idx])
    strong = w > 0.5
    assert np.median(np.abs(d_est[strong] - (w * d_true)[strong])) <= 0.0025
    others = np.setdiff1d(np.arange(5023), idx)
    assert np.abs(V[others] - V0[others]).max() == 0.0


def test_bald_no_change():                                    # odak 2
    V, rep = inflate_scalp(V0, F, _obs(V0, (0.0, 45.0, -45.0)))
    assert (not rep["applied"]) or np.linalg.norm(V - V0, axis=1).max() <= 0.001


def test_long_hair_capped():                                  # odak 1
    V_true, idx, _, _ = _true_volume()
    obs = _obs(V_true, (0.0, 45.0, -45.0))
    for o in obs:  # kulak hizasından aşağı iki yanda 60 px saç perdesi
        _add_side_curtains(o, V0, width_px=60)
    V, rep = inflate_scalp(V0, F, obs)
    disp = np.linalg.norm(V - V0, axis=1)
    assert rep["max_mm"] <= 35.0
    assert disp[V0[:, 1] < -0.02].max() <= 0.005
    # perde çözücüye ulaşıyor: kulak hizası süzgeci kapatılınca kulak/ense bölgesi belirgin şişer,
    # yani yukarıdaki sınırı koruyan HAIR_DATA_MIN_Y'dir
    saved = hair_volume.HAIR_DATA_MIN_Y
    try:
        hair_volume.HAIR_DATA_MIN_Y = -1.0
        V_off, _ = inflate_scalp(V0, F, obs)
    finally:
        hair_volume.HAIR_DATA_MIN_Y = saved
    assert np.linalg.norm(V_off - V0, axis=1)[V0[:, 1] < -0.02].max() > 0.008


def test_voluminous_hair_applied():
    idx, w = scalp_weights()
    d = 0.030 * smoothstep((V0[idx, 1] + 0.04) / 0.10)      # tepede 30 mm
    V_true = V0.copy()
    V_true[idx] += (w * d)[:, None] * N0[idx]
    V, rep = inflate_scalp(V0, F, _obs(V_true, (0.0, 45.0, -45.0)))
    assert rep["applied"] and rep["max_mm"] <= 35.0
    assert all(a >= b for a, b in zip(rep["iou_after"], rep["iou_before"]))


def test_thick_hair_capped_applied():
    """Tavanı (35 mm) aşan düzgün kalın saç: δ tavana dayanır; tavanın kenarı buruşma sayılmaz, uygulanır."""
    for mm in (40.0, 50.0, 60.0):
        V, rep = inflate_scalp(V0, F, _obs(_uniform_volume(mm), (0.0, 45.0, -45.0)))
        assert rep["applied"] and not rep["forced"], mm
        assert rep["capped"] and 0.0 < rep["capped_frac"] < 1.0, mm
        assert rep["max_mm"] <= hair_volume.MAX_MM + 1e-6 and rep["lap_mm"] <= hair_volume.MAX_LAP_MM, mm
        assert all(a >= b for a, b in zip(rep["iou_after"], rep["iou_before"])), mm


def test_roughness_flags_spike():
    """Pürüz ölçüsü: düzgün alanda küçük, tek köşelik sivri uçta büyük; tavana dayanan bölge ve SAT_RING
    halkası ölçüye girmez (tavanın kenarındaki Laplace sınırın kendisinden, buruşmadan değil)."""
    L = hair_volume._scalp_laplacian()
    idx, _ = scalp_weights()
    y = V0[idx, 1]
    none = np.zeros(len(idx), bool)
    lim = hair_volume.MAX_LAP_MM
    smooth = _smooth_field()
    assert hair_volume._roughness_mm(smooth, L, none) < lim
    assert not hair_volume._saturation_exclude(smooth).any()
    # tepe tavanda: basamak kenarında Laplace büyük, ama tavan ve halkası dışlanınca düzgün
    capped = smooth.copy()
    capped[y > 0.10] = hair_volume.MAX_MM / 1000.0
    excl = hair_volume._saturation_exclude(capped)
    assert excl[y > 0.10].all() and not excl.all()
    assert hair_volume._roughness_mm(capped, L, none) > lim
    assert hair_volume._roughness_mm(capped, L, excl) < lim
    # tavandan uzak bir iç köşede (tüm komşuları kafa derisinde) 20 mm sivri uç kapıya takılır
    interior = np.flatnonzero(np.isclose(np.asarray(L.sum(axis=1)).ravel(), 0.0) & ~excl)
    v = interior[np.argmin(capped[interior])]
    spiked = capped.copy()
    spiked[v] += 0.020
    excl_s = hair_volume._saturation_exclude(spiked)
    assert not excl_s[v]
    assert hair_volume._roughness_mm(spiked, L, excl_s) > lim


def test_force_applies_rejected():
    """force (BURUN_HAIR=force) kapıya takılan adayı yine uygular, forced=True ve kapının kararını yazar;
    iki görünüm kapısı force ile de geçilmez."""
    V_true, idx, _, _ = _true_volume()
    obs = _obs(V_true, (0.0, 45.0, -45.0))
    others = np.setdiff1d(np.arange(5023), idx)
    saved = hair_volume.MAX_LAP_MM
    try:
        hair_volume.MAX_LAP_MM = 0.1      # 12 mm düzgün hacim bile pürüz kapısına takılsın
        V, rep = inflate_scalp(V0, F, obs)
        assert not rep["applied"] and not rep["forced"] and "Laplace" in rep["reason"]
        assert np.array_equal(V, V0)
        V, rep = inflate_scalp(V0, F, obs, force=True)
        assert rep["applied"] and rep["forced"] and "Laplace" in rep["gate"]
        assert np.linalg.norm(V - V0, axis=1).max() > 0.005
        assert np.array_equal(V[others], V0[others])
        # akışta: BURUN_HAIR=force refine_hair'de açık sayılır ve inflate_scalp'a force olarak geçer
        cams = [_camera(i, yaw) for i, yaw in enumerate((0.0, 45.0, -45.0))]
        views = [_view(0, "image", "front", 0.0), _view(1, "image", "left_45", 45.0),
                 _view(2, "image", "right_45", -45.0)]
        g = _run_refine(Geometry(vertices=V0.copy(), faces=F, cameras=cams, metrics={}), views,
                        _FakeObserve(V_true), env="force")
        rep = g.metrics["hair"]
        assert rep["applied"] and rep["forced"] and "Laplace" in rep["gate"] and "ms" in rep
        assert np.linalg.norm(g.vertices - V0, axis=1).max() > 0.005
    finally:
        hair_volume.MAX_LAP_MM = saved
    V, rep = inflate_scalp(V0, F, _obs(V_true, (0.0,)), force=True)
    assert not rep["applied"] and not rep["forced"] and "görünüm" in rep["reason"]
    assert np.array_equal(V, V0)


def test_needs_two_views():                                   # odak 5
    V_true, *_ = _true_volume()
    V, rep = inflate_scalp(V0, F, _obs(V_true, (0.0,)))
    assert not rep["applied"] and "görünüm" in rep["reason"]
    assert np.array_equal(V, V0)


def _ctx(safe: bool) -> Context:
    tmp = ROOT / "workspace" / "debug" / "hair_test"
    return Context("hair_test", out_dir=tmp, work_dir=tmp, safe_mode=safe)


def test_refine_hair_switches():
    """Saç hacmi varsayılan kapalı (burnu bozduğu ölçüldü); BURUN_HAIR=1 ya da force açar, 0 kapatır."""
    g = Geometry(vertices=V0.copy(), faces=F, cameras=[], metrics={})
    saved = os.environ.get("BURUN_HAIR")
    try:
        os.environ.pop("BURUN_HAIR", None)
        assert np.array_equal(refine_hair(g, [], _ctx(False)).vertices, V0)
        assert g.metrics["hair"]["reason"] == "kapalı (varsayılan; açmak için BURUN_HAIR=1)"
        os.environ["BURUN_HAIR"] = "0"
        refine_hair(g, [], _ctx(False))
        assert g.metrics["hair"]["reason"] == "kapalı (BURUN_HAIR=0)"
        os.environ["BURUN_HAIR"] = "1"
        refine_hair(g, [], _ctx(True))
        assert g.metrics["hair"]["reason"] == "güvenli mod"
        refine_hair(g, [], _ctx(False))
        assert g.metrics["hair"]["reason"] == "kamera yok"
        assert np.array_equal(g.vertices, V0)
    finally:
        if saved is None:
            os.environ.pop("BURUN_HAIR", None)
        else:
            os.environ["BURUN_HAIR"] = saved


def test_pick_views_order():
    """Görünüm seçimi: ön fotoğraf ilk, sonra |yaw| büyükten, en çok MAX_VIEWS; 2'den az fotoğrafta video
    kareleri önce yaw açıklığını büyütene, sonra keskinliğe göre 3'e tamamlanır."""
    def pick(views, yaws):
        cams = [_camera(i, y) for i, y in yaws.items()]
        g = Geometry(vertices=V0.copy(), faces=F, cameras=cams, metrics={})
        return [v.index for v, _ in hair_volume._pick_views(g, views)]

    yaws = {0: 2.0, 1: -40.0, 2: 42.0, 3: -85.0, 4: 80.0, 6: 70.0, 7: 10.0}
    views = [_view(0, "image", "front", 2.0), _view(1, "image", "right_45", -40.0),
             _view(2, "image", "left_45", 42.0), _view(3, "image", "right_90", -85.0),
             _view(4, "image", "left_90", 80.0),
             _view(5, "image", "right_45", -60.0),                 # kamerası yok: seçilmez
             _view(6, "image", "left_45", 70.0, image=False),      # görüntüsü yok: seçilmez
             _view(7, "frame", "video", 10.0, sharp=500.0)]        # yeterli fotoğraf var: kare eklenmez
    assert pick(views, yaws) == [0, 3, 4, 2]
    assert hair_volume.MAX_VIEWS == 4
    # ön yuvası yoksa en küçük |yaw|'lı fotoğraf ilk
    views = [_view(0, "image", "right_45", -40.0), _view(1, "image", None, 10.0), _view(2, "image", "left_90", 80.0)]
    assert pick(views, {0: -40.0, 1: 10.0, 2: 80.0}) == [1, 2, 0]
    # tek fotoğraf: kareler önce yaw açıklığına (kamera dönüşünden), sonra keskinliğe göre
    yaws = {0: 0.0, 1: 0.0, 2: 30.0, 3: -35.0, 4: 5.0}
    views = [_view(0, "image", "front", 0.0), _view(1, "frame", "video", 0.0, sharp=100.0),
             _view(2, "frame", "video", 30.0, sharp=10.0), _view(3, "frame", "video", -35.0, sharp=5.0),
             _view(4, "frame", "video", 5.0, sharp=200.0)]
    assert pick(views, yaws) == [0, 3, 2]
    # hiç fotoğraf yok: ilk kare en keskini (açıklık henüz yok), sonra açıklığı büyütenler
    assert pick(views[1:], yaws) == [4, 3, 2]


def test_refine_hair_yaw_gate_before_segmentation():
    """Kamera açıları yetersizse segmentasyona (görünüm başına ~100 ms) hiç girilmez."""
    views = [_view(0, "image", "front", 0.0), _view(1, "image", "right_45", -10.0)]
    g = Geometry(vertices=V0.copy(), faces=F, cameras=[_camera(0, 0.0), _camera(1, -10.0)], metrics={})
    obs = _FakeObserve(V0)
    _run_refine(g, views, obs)
    assert obs.calls == 0 and g.metrics["hair"]["reason"] == "en az iki farklı açıdan görünüm gerekli"
    assert not g.metrics["hair"]["applied"] and np.array_equal(g.vertices, V0)
    # tek fotoğraf, kare yok
    g = Geometry(vertices=V0.copy(), faces=F, cameras=[_camera(0, 0.0)], metrics={})
    _run_refine(g, views[:1], obs)
    assert obs.calls == 0 and g.metrics["hair"]["reason"] == "en az iki farklı açıdan görünüm gerekli"


def test_refine_hair_exception_safe():
    """Saç hacmindeki her hata yakalanır: köşeler aynen kalır, neden "<Tür>: <ileti>"."""
    views = [_view(0, "image", "front", 0.0), _view(1, "image", "left_45", 45.0)]
    g = Geometry(vertices=V0.copy(), faces=F, cameras=[_camera(0, 0.0), _camera(1, 45.0)], metrics={})
    obs = _FakeObserve(V0, exc=RuntimeError("deneme"))
    _run_refine(g, views, obs)
    assert obs.calls == 1
    assert np.array_equal(g.vertices, V0)
    assert not g.metrics["hair"]["applied"] and g.metrics["hair"]["reason"] == "RuntimeError: deneme"


def main():
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("OK")


if __name__ == "__main__":
    main()
