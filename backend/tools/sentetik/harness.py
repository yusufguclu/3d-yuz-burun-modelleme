"""Sentetik burun deneyi: bilinen burunlu FLAME benzeri kafa, sahte fotoğraflar, refine_nose ayarları.
Gerçek yüz yok. FLAME .pkl yok -> sahte şekil tabanı (burun üzerinde düzgün alanlar)."""
import copy, json, os, sys, time
from pathlib import Path
import numpy as np, cv2, torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "backend"))
from pipeline import nose, silhouette, flame as flame_mod  # noqa: E402
from pipeline.context import View, Geometry, Context  # noqa: E402

A = ROOT / "assets"
W, H = 900, 1200


def load_obj(p):
    v, f = [], []
    for l in open(p):
        if l.startswith("v "): v.append([float(x) for x in l.split()[1:4]])
        elif l.startswith("f "): f.append([int(t.split("/")[0]) - 1 for t in l.split()[1:4]])
    return np.array(v), np.array(f)

V0, F = load_obj(A / "flame_base.obj")
MASK = json.loads((A / "nose_mask.json").read_text())
NIDX = np.array(MASK["vertices"]); NW = np.array(MASK["weights"], np.float32)
ANC = {k: v["vertex"] for k, v in json.loads((A / "flame_anchors.json").read_text())["anchors"].items()}
LM = json.loads((A / "landmark_mapping.json").read_text())


def vnormals(v):
    t = v[F]; fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); n = np.zeros_like(v)
    for i in range(3): np.add.at(n, F[:, i], fn)
    return n / np.linalg.norm(n, axis=1, keepdims=True).clip(1e-12)

N0 = vnormals(V0)


class FakeLmk:
    mp_ids = np.array(LM["mediapipe_ids"]); faces = np.array(LM["faces"])
    bary = np.array(LM["bary"], np.float32); is_nose = np.array(LM["is_nose"], bool); source = []


class FakeFlame:
    def __init__(self, K=40, seed=1):
        self.faces_np = F; self.nose_vertices = NIDX; self.nose_weights = NW; self.lmk = FakeLmk()
        rng = np.random.default_rng(seed)
        P = V0[NIDX]
        sd = np.zeros((len(V0), 3, K), np.float32)
        tip, nas = V0[ANC["pronasale"]], V0[ANC["nasion"]]
        for k in range(K):
            if k % 4 == 3:   # genişlik alanı
                c = P[rng.integers(len(P))]; g = np.exp(-((P - c) ** 2).sum(1) / (2 * 0.008 ** 2))
                sd[NIDX, 0, k] = 0.003 * g * np.sign(P[:, 0]) * np.minimum(1, np.abs(P[:, 0]) / 0.004)
            else:
                t = rng.uniform(0, 1.15); c = nas + t * (tip - nas) + np.array([0, 0, 0]); c[0] = rng.normal(0, 0.004)
                s = rng.uniform(0.005, 0.012)
                g = np.exp(-((P - c) ** 2).sum(1) / (2 * s ** 2))
                d = N0[NIDX] if k % 4 != 2 else np.tile([0, -1.0, 0], (len(P), 1))
                sd[NIDX, :, k] = (0.0025 * g)[:, None] * d
        self.shapedirs = torch.as_tensor(sd)

FLAME = FakeFlame()
flame_mod.get_flame = lambda device="cpu": FLAME
FACE_IDX = np.flatnonzero((V0[:, 2] > -0.03) & (V0[:, 1] > V0[ANC["subnasale"], 1] - 0.07) & (V0[:, 1] < V0[ANC["nasion"], 1] + 0.05))
nose._static.cache_clear() if hasattr(nose._static, "cache_clear") else None
nose._static = lambda: (NIDX[NW > 0.0], FACE_IDX, {k: int(v) for k, v in ANC.items()})


def gt_head(hump_mm, tip_mm, droop_mm=0.0, tip_sigma=0.007):
    P = V0[NIDX]; rh, tip = V0[ANC["rhinion"]], V0[ANC["pronasale"]]
    gh = np.exp(-((P[:, 1] - rh[1]) ** 2) / (2 * 0.007 ** 2) - (P[:, 0] ** 2) / (2 * 0.008 ** 2))
    gt = np.exp(-((P - tip) ** 2).sum(1) / (2 * tip_sigma ** 2))
    D = N0[NIDX] * (hump_mm * gh + tip_mm * gt)[:, None] * 1e-3
    D[:, 1] -= droop_mm * 1e-3 * gt
    V = V0.copy(); V[NIDX] += NW[:, None] * D
    return V


def camera(yaw, pitch=0.0, dist=0.6, f=1125.0):
    target = V0[ANC["pronasale"]] - np.array([0, 0.01, 0.07])
    th, ph = np.radians(yaw), np.radians(pitch)
    C = target + dist * np.array([np.sin(th) * np.cos(ph), np.sin(ph), np.cos(th) * np.cos(ph)])
    z = (target - C) / np.linalg.norm(target - C); y = np.array([0, -1.0, 0]); y -= z * (y @ z); y /= np.linalg.norm(y)
    x = np.cross(y, z); R = np.stack([x, y, z]); t = -R @ C
    return {"R": R.tolist(), "t": t.tolist(), "f": f, "cx": W / 2, "cy": H / 2, "width": W, "height": H}


def project(V, cam):
    R, t = np.array(cam["R"]), np.array(cam["t"]); pc = V @ R.T + t
    return cam["f"] * pc[:, :2] / pc[:, 2:3] + [cam["cx"], cam["cy"]], pc[:, 2]


def render(V, cam, seed=0, clutter=True):
    rng = np.random.default_rng(seed)
    uv, z = project(V, cam); n = vnormals(V)
    C = -np.array(cam["R"]).T @ np.array(cam["t"])
    light = np.array([0.4, 0.6, 1.0]); light /= np.linalg.norm(light)
    vs = np.clip(n @ light, 0, 1) * 0.65 + 0.35
    facing = ((C - V[F].mean(1)) * vnormals(V)[F].mean(1)).sum(1) > 0
    img = np.zeros((H, W, 3), np.float32); zb = np.full((H, W), np.inf); cat = np.zeros((H, W), np.uint8)
    skin = np.array([205, 155, 130], np.float32)
    order = np.where(facing)[0]
    for fi in order:
        a, b, c = F[fi]; P = uv[[a, b, c]]
        x0, y0 = np.floor(P.min(0)).astype(int); x1, y1 = np.ceil(P.max(0)).astype(int)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W - 1), min(y1, H - 1)
        if x1 < x0 or y1 < y0: continue
        xs, ys = np.meshgrid(np.arange(x0, x1 + 1, dtype=float), np.arange(y0, y1 + 1, dtype=float))
        d = (P[1, 0] - P[0, 0]) * (P[2, 1] - P[0, 1]) - (P[2, 0] - P[0, 0]) * (P[1, 1] - P[0, 1])
        if abs(d) < 1e-12: continue
        w1 = ((xs - P[0, 0]) * (P[2, 1] - P[0, 1]) - (P[2, 0] - P[0, 0]) * (ys - P[0, 1])) / d
        w2 = ((P[1, 0] - P[0, 0]) * (ys - P[0, 1]) - (xs - P[0, 0]) * (P[1, 1] - P[0, 1])) / d
        w0 = 1 - w1 - w2; ins = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        if not ins.any(): continue
        iy, ix = np.where(ins); gy, gx = iy + y0, ix + x0
        zz = (w0 * z[a] + w1 * z[b] + w2 * z[c])[iy, ix]; sh = (w0 * vs[a] + w1 * vs[b] + w2 * vs[c])[iy, ix]
        cl = zz < zb[gy, gx]; gy, gx = gy[cl], gx[cl]
        zb[gy, gx] = zz[cl]; img[gy, gx] = skin * sh[cl][:, None]; cat[gy, gx] = silhouette.FACE_SKIN
    hit = np.isfinite(zb)
    if clutter:
        bg = cv2.resize(cv2.GaussianBlur(rng.uniform(70, 220, (H // 40, W // 40, 3)).astype(np.float32), (0, 0), 1.0), (W, H), interpolation=cv2.INTER_LINEAR)
    else:
        bg = np.full((H, W, 3), 230, np.float32)
    img[~hit] = bg[~hit]
    tex = cv2.GaussianBlur(rng.normal(0, 6, (H, W)).astype(np.float32), (0, 0), 2.0)
    img[hit] += tex[hit][:, None]
    img += rng.normal(0, 2.0, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8), cat


CATS = {}
_orig_categories = silhouette.categories
def _cats(rgb):
    if id(rgb) not in CATS: raise RuntimeError("kategori maskesi yok (görüntü yeniden boyutlandı)")
    return CATS[id(rgb)]
silhouette.categories = _cats
silhouette.available = lambda: True


def landmarks_px(Vlmk, cam, rng, noise=1.5):
    lf = F[np.array(LM["faces"])]; lb = np.array(LM["bary"])
    p3 = (Vlmk[lf] * lb[..., None]).sum(1)
    uv, _ = project(p3, cam)
    uv = uv + rng.normal(0, noise, uv.shape)
    L = np.zeros((478, 3)); mp = np.array(LM["mediapipe_ids"])
    L[mp, 0] = uv[:, 0] / W; L[mp, 1] = uv[:, 1] / H
    rest = np.setdiff1d(np.arange(478), mp)
    allp, _ = project(Vlmk, cam)
    L[rest, 0] = np.median(uv[:, 0]) / W
    L[rest[:2], 1] = [uv[:, 1].min() / H - 0.03, uv[:, 1].max() / H + 0.02]
    L[rest[2:], 1] = np.median(uv[:, 1]) / H
    return L


def make_case(hump, tip, attenuation=0.48, side_yaw=62.0, side_face=False, seed=0, clutter=True, droop=0.0, tip_sigma=0.007):
    rng = np.random.default_rng(seed)
    Vgt = gt_head(hump, tip, droop, tip_sigma)
    Vfit = V0 + attenuation * (Vgt - V0)       # oturtmanın ortalamaya çektiği kafa
    Vlm = V0 + 0.5 * (Vgt - V0)                # MediaPipe noktaları da ortalamaya yatkın
    views, cams = [], []
    CATS.clear()
    spec = [(0, "front", True), (45, "right_45", True), (-45, "left_45", True),
            (side_yaw, "right_90", side_face), (-side_yaw, "left_90", side_face)]
    for i, (yaw, slot, face) in enumerate(spec):
        cam = camera(yaw, pitch=rng.normal(0, 2))
        img, cat = render(Vgt, cam, seed=seed * 10 + i, clutter=clutter)
        roles = (["landmarks"] if face else []) + (["silhouette"] if slot.endswith("90") else [])
        v = View(index=i, filename=f"{slot}.png", path=None, kind="image", slot=slot, roles=roles, image=img, yaw=yaw)
        CATS[id(img)] = cat
        if face:
            v.landmarks = landmarks_px(Vlm, cam, rng)
            c = dict(cam); c.update({"view_id": f"v{i}", "view_index": i, "slot": slot, "kind": "image"})
            cams.append(c)
        views.append(v)
    g = Geometry(glb_path=None, vertices=Vfit.astype(np.float32), faces=F, anchors={}, cameras=cams,
                 metrics={"fit": {"f35": 1125 / H * 36}}, source="fit")
    return Vgt, g, views


def hump_of(V):
    """Orta hat profilinde kök–uç kirişinden ortalama öne çıkma (mm)."""
    P = V[NIDX]; mid = (np.abs(V0[NIDX, 0]) < 0.002)
    nas, tip = V[ANC["nasion"]], V[ANC["pronasale"]]
    yz = P[mid][:, 1:]; a, b = nas[1:], tip[1:]
    t = ((yz - a) @ (b - a)) / ((b - a) @ (b - a))
    sel = (t > 0.15) & (t < 0.85)
    d = yz[sel] - (a + t[sel, None] * (b - a))
    nrm = np.array([-(b - a)[1], (b - a)[0]]); nrm /= np.linalg.norm(nrm)
    if nrm[1] < 0: nrm = -nrm   # +Z yönü öne
    return float((d @ nrm).mean() * 1000)


def score(V, Vgt):
    core = NW > 0.5
    e = np.linalg.norm(V[NIDX] - Vgt[NIDX], axis=1)[core] * 1000
    return {"err": round(float(e.mean()), 3), "err95": round(float(np.percentile(e, 95)), 2),
            "hump_diff": round(hump_of(V) - hump_of(Vgt), 2)}


def run(setting_env, Vgt, g, views):
    old = {k: os.environ.get(k) for k in setting_env}
    os.environ.update(setting_env)
    try:
        gg = copy.deepcopy(g)
        t0 = time.time()
        ctx = Context(model_id="s", out_dir=Path("/tmp"), work_dir=Path("/tmp"))
        gg = nose.refine_nose(gg, views, ctx)
        rep = gg.metrics.get("nose", {})
        return score(np.asarray(gg.vertices, np.float64), Vgt), rep, time.time() - t0
    finally:
        for k, v in old.items():
            if v is None: os.environ.pop(k, None)
            else: os.environ[k] = v
