"""NoW doğrulama setini eval_faces.py tarama kipine hazırlar (D). İçerik okunmaz, yalnız kopyalanır.

Gerekenler (NoW sitesinden, lisansı kabul ederek; yalnız araştırma amaçlı):
  NoWDataset.zip, scans.zip, scanslmksonlypp.zip, imagepathsvalidation.txt
Çıktı (gitignore'daki data/ altında):
  data/now/<kişi>/IMG_*.jpg          yalnız multiview_neutral (kişi başı 5–7 foto)
  data/now/<kişi>/tarama/scan.obj    gerçek 3B tarama
  data/now/<kişi>/tarama/lmk.pp      7 nokta (göz köşeleri, burun, ağız köşeleri)
Kullanım (repo kökünden):
  backend/.venv/Scripts/python.exe backend/tools/now_hazirla.py C:/Users/<ad>/Downloads
  backend/.venv/Scripts/python.exe backend/tools/eval_faces.py data/now/*
"""
import argparse
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PRE = "NoW_Dataset/final_release_version/iphone_pictures/"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("indirilenler", help="dört NoW dosyasının bulunduğu klasör")
    ap.add_argument("--kategori", default="multiview_neutral",
                    help="multiview_neutral (varsayılan) | multiview_expressions | multiview_occlusions | selfie")
    ap.add_argument("--cikti", default=str(ROOT / "data" / "now"))
    args = ap.parse_args()
    D, out = Path(args.indirilenler), Path(args.cikti)
    paths = [p for p in (D / "imagepathsvalidation.txt").read_text().split() if f"/{args.kategori}/" in p]
    with zipfile.ZipFile(D / "NoWDataset.zip") as z:
        for p in paths:
            s, _, f = p.split("/")
            dst = out / s / f
            dst.parent.mkdir(parents=True, exist_ok=True)
            with z.open(PRE + p) as a, open(dst, "wb") as b:
                shutil.copyfileobj(a, b)
    for zp, ext, name in (("scans.zip", ".obj", "scan.obj"), ("scanslmksonlypp.zip", ".pp", "lmk.pp")):
        with zipfile.ZipFile(D / zp) as zz:
            for n in zz.namelist():
                if n.endswith(ext):
                    s = next(x for x in n.split("/") if x.startswith("FaMoS"))
                    dst = out / s / "tarama" / name
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    with zz.open(n) as a, open(dst, "wb") as b:
                        shutil.copyfileobj(a, b)
    print(f"{len({p.split('/')[0] for p in paths})} kişi, {len(paths)} fotoğraf ({args.kategori}) → {out}")


if __name__ == "__main__":
    main()
