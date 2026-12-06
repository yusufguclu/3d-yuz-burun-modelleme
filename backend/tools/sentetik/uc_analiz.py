"""Burun ucu analizi: uç bölgesinde (pronasale çevresi 6 mm) model − gerçek, yüzey normali yönünde (+ = model önde)."""
import sys, os, copy, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness as h, numpy as np
from pathlib import Path
from pipeline import nose
from pipeline.context import Context
tipv = h.V0[h.ANC["pronasale"]]
TIP = h.NIDX[np.linalg.norm(h.V0[h.NIDX] - tipv, axis=1) < 0.006]
DORS = h.NIDX[(np.abs(h.V0[h.NIDX, 0]) < 0.004) & (h.V0[h.NIDX, 1] > tipv[1] + 0.012)]
def signed(V, Vgt, idx):
    return float((((V - Vgt)[idx]) * h.N0[idx]).sum(1).mean() * 1000)
SET = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {"ince_ayarsiz": {"BURUN_NOSE": "0"}, "V2": {"BURUN_NOSE_V2": "1"}}
sf = os.environ.get("SIDE_FACE", "1") == "1"
cases = [(0.0, 3.0, 0.0), (1.0, 3.0, 1.5), (-1.0, 3.5, 0.0), (0.5, 2.5, -1.0), (0.0, 4.0, 1.0), (1.5, 2.0, 0.5)]
acc = {k: [] for k in SET}
for i, (hu, tp, dr) in enumerate(cases):
    Vgt, g, views = h.make_case(hu, tp, seed=40 + i, side_face=sf, droop=dr, tip_sigma=0.0045)
    line = f"kemer{hu:+.1f} uç{tp:+.1f} düşük{dr:+.1f} |"
    for k, env in SET.items():
        s, rep, dt = h.run(env, Vgt, g, views)
        old = {kk: os.environ.get(kk) for kk in env}; os.environ.update(env)
        gg = nose.refine_nose(copy.deepcopy(g), views, Context(model_id="s", out_dir=Path("/tmp"), work_dir=Path("/tmp")))
        for kk, vv in old.items():
            if vv is None: os.environ.pop(kk, None)
            else: os.environ[kk] = vv
        V = np.asarray(gg.vertices, float)
        t, d = signed(V, Vgt, TIP), signed(V, Vgt, DORS)
        acc[k].append((t, d)); line += f"  {k}: uç {t:+.2f} sırt {d:+.2f}"
    print(line, flush=True)
for k, v in acc.items():
    v = np.array(v); print(f"{k:16s} uç işaretli ort {v[:,0].mean():+.2f} |uç| {np.abs(v[:,0]).mean():.2f}   sırt işaretli {v[:,1].mean():+.2f} |sırt| {np.abs(v[:,1]).mean():.2f}")
