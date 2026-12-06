"""Sentetik burun karşılaştırması: python backend/tools/sentetik/karsilastir.py  (SIDE_FACE=1: yan fotoğraflarda yüz bulunur).
Gerçek yüz ve FLAME .pkl gerekmez; sahte şekil tabanı ve çizilmiş kafalar (harness.py)."""
import sys,os,json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import harness as h, numpy as np
NEW={"BURUN_NOSE_CONTOUR":"edge","BURUN_NOSE_EDGE_DP":"1","BURUN_NOSE_PROFILE_CAM":"fit"}
SET = {"ince_ayarsiz":{"BURUN_NOSE":"0"}, "varsayilan":{}, "yeni":NEW, "yeni_FREE0":{**NEW,"BURUN_NOSE_FREE":"0"}}
SET.update(json.loads(sys.argv[1]) if len(sys.argv)>1 else {})
sf = os.environ.get("SIDE_FACE","0")=="1"
cases=[(2.5,1.5),(1.5,0.0),(0.0,1.0),(-1.5,0.5),(-2.5,-1.0),(1.0,-1.5),(3.0,0.0),(-2.0,2.0)]
res={k:[] for k in SET}
for i,(hu,tp) in enumerate(cases):
    Vgt,g,views=h.make_case(hu,tp,seed=20+i, side_face=sf)
    line=f"kemer{hu:+.1f} uc{tp:+.1f} |"
    for k,env in SET.items():
        s,rep,dt=h.run(env,Vgt,g,views); res[k].append(s); line+=f" {k}: {s['err']:.2f}/{s['hump_diff']:+.2f}"
    print(line, flush=True)
print("ORTALAMA (burun hatası / |kemer farkı|, iyi/kötü sayısı ince ayarsıza göre):")
b=[x['err'] for x in res['ince_ayarsiz']]
for k,v in res.items():
    e=[x['err'] for x in v]; good=sum(1 for a,c in zip(e,b) if a<c-0.05); bad=sum(1 for a,c in zip(e,b) if a>c+0.05)
    print(f"  {k:14s} {np.mean(e):.3f}  {np.mean([abs(x['hump_diff']) for x in v]):.2f}   iyi {good} / kötü {bad}")
