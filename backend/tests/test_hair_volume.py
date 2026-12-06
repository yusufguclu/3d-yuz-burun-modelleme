"""Saç hacmi (hair_volume.py) sentetik testleri. Kullanım: python -m backend.tests.test_hair_volume"""
from __future__ import annotations

import os
import pickle
import time

import cv2
import numpy as np

from backend.pipeline import hair_volume, silhouette
from backend.pipeline.hair_volume import HeadObs, scalp_weights, smoothstep
from backend.pipeline.context import Context, Geometry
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


def inflate_scalp(verts, faces, obs):
    """hair_volume.inflate_scalp'ı çağırır; çağrı süresini ve rapor özetini yazdırır."""
    t0 = time.perf_counter()
    V, rep = _inflate_scalp(verts, faces, obs)
    ms = 1000.0 * (time.perf_counter() - t0)
    iou = " ".join(f"{a:.4f}->{b:.4f}" for a, b in zip(rep["iou_before"], rep["iou_after"]))
    print(f"  inflate_scalp {ms:.0f} ms | views={rep['views']} applied={rep['applied']} "
          f"IoU {iou or '-'} | max {rep['max_mm']:.2f} mean {rep['mean_mm']:.2f} lap {rep['lap_mm']:.2f} "
          f"(w·δ {rep['lap_applied_mm']:.2f}) mm"
          + (f" | {rep['reason']}" if rep.get("reason") else ""))
    return V, rep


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


def test_needs_two_views():                                   # odak 5
    V_true, *_ = _true_volume()
    V, rep = inflate_scalp(V0, F, _obs(V_true, (0.0,)))
    assert not rep["applied"] and "görünüm" in rep["reason"]
    assert np.array_equal(V, V0)


def _ctx(safe: bool) -> Context:
    tmp = ROOT / "workspace" / "debug" / "hair_test"
    return Context("hair_test", out_dir=tmp, work_dir=tmp, safe_mode=safe)


def test_refine_hair_switches():
    g = Geometry(vertices=V0.copy(), faces=F, cameras=[], metrics={})
    os.environ["BURUN_HAIR"] = "0"
    try:
        assert np.array_equal(refine_hair(g, [], _ctx(False)).vertices, V0)
        assert g.metrics["hair"]["reason"] == "kapalı (BURUN_HAIR=0)"
    finally:
        os.environ.pop("BURUN_HAIR")
    refine_hair(g, [], _ctx(True))
    assert g.metrics["hair"]["reason"] == "güvenli mod"
    refine_hair(g, [], _ctx(False))
    assert g.metrics["hair"]["reason"] == "kamera yok"
    assert np.array_equal(g.vertices, V0)


def main():
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("OK")


if __name__ == "__main__":
    main()
