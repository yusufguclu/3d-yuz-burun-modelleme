"""Kendi fotoğraflarınızla yaw / yuva / boyut kontrolü — YALNIZ sayısal çıktı.

Görüntü göstermez, hiçbir yere göndermez. Sağ-sol işaretini (config.YAW_SIGN) doğrulamak için:
kişinin KENDİ sağına döndüğü fotoğrafta slot 'right_45' çıkmalı; ters çıkarsa YAW_SIGN'ı değiştirin.

Kullanım (backend/ klasöründe):
    .venv\\Scripts\\python scripts\\check_photos.py ..\\data\\kisi1\\*.HEIC ..\\data\\kisi1\\video.MOV
"""
from __future__ import annotations

import glob
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline import io, landmarks, pose, qc  # noqa: E402


def main(args: list[str]) -> int:
    paths: list[Path] = []
    for a in args:
        paths += [Path(p) for p in (glob.glob(a) or [a])]
    if not paths:
        print(__doc__)
        return 1
    print(f"landmarker: {'hazır' if landmarks.available() else 'YOK -> ' + str(landmarks.load_error())}")
    print(f"pose: {'hazır' if pose.available() else 'YOK -> ' + str(pose.load_error())}")
    print(f"{'dosya':32} {'tür':6} {'boyut':>11} {'yaw':>7} {'pitch':>6} {'roll':>6} {'yuva':9} {'ms':>6}  uyarılar")
    for p in paths:
        kind = io.file_kind(p.name)
        t0 = time.perf_counter()
        try:
            if kind == "video":
                r = qc.analyze_video(p, keep_images=True)
                ms = (time.perf_counter() - t0) * 1000
                print(f"{p.name[:32]:32} video  {r['width']}x{r['height']:<5} "
                      f"yaw[{r.get('yaw_min')}..{r.get('yaw_max')}] kare {r['sampled']} yüzlü {r['with_face']} "
                      f"seçilen {len(r['selected'])} (profil adayı {r['profile_candidates']}) {ms:6.0f}  "
                      f"{[w['code'] for w in r['warnings']]}")
                print("    kare başına yaw (yüz bulunanlar):", r["yaws"])
                print("    seçilen kovalar:", [(e["bucket"], e["yaw"], e["sharpness"]) for e in r["selected"]])
                # Pose doğrulaması: seçilen karelerde Pose'un tarafı yüz modelininkiyle aynı mı?
                for e in r["selected"]:
                    pr = pose.profile_side(e["_image"])
                    txt = "kişi yok" if pr is None else f"{pr['side']:5} oran {pr['ratio']:5} profil={pr['is_profile']}"
                    verdict = ""
                    if pr is not None and e["side"] != "front":
                        verdict = "  UYUMLU" if pr["side"] == e["side"] else "  UYUMSUZ"
                    print(f"    kova {e['bucket']:>6} yaw {str(e['yaw']):>6} taraf {e['side']:5} | pose: {txt}{verdict}")
                continue
            rgb = io.load_image(p)
            r = qc.analyze_image(rgb)
            r.pop("_face", None)
            r["metrics"]["f35"] = io.read_f35(p)
            ms = (time.perf_counter() - t0) * 1000
            size = f"{r['width']}x{r['height']}"
            print(f"{p.name[:32]:32} {str(kind):6} {size:>11} {str(r['yaw']):>7} {str(r['pitch']):>6} "
                  f"{str(r['roll']):>6} {str(r['slot_guess']):9} {ms:6.0f}  "
                  f"{[w['code'] for w in r['warnings']]}{' ENGEL' if r['blocking'] else ''} {r['metrics']}")
            if r.get("pose"):
                print(f"    pose: {r['pose']}")
        except Exception as exc:
            print(f"{p.name[:32]:32} HATA {type(exc).__name__}: {exc}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
