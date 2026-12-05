"""Geliştirme aracı (A): videodaki profil karelerinden siluet; yalnız SAYISAL özet yazar.

Görseller yalnız yerelde workspace/debug/<klasör>/ altına (gitignore'da):
  profile_<taraf>.jpg : kare + kişi maskesi kenarı (yeşil) + ön kontur (kırmızı)

Kullanım (repo kökünden):  python backend/tools/profile_dev.py data/yuz-tuna
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
from pipeline import qc, silhouette  # noqa: E402


def profile_frames(video: Path) -> list[dict]:
    res = qc.analyze_video(video, keep_images=True)
    out = []
    for e in res.get("selected", []):
        if not e.get("face") or abs(e.get("yaw") or 0) >= 60:
            out.append(e)
    print(f"video: {res['sampled']} kare örneklendi, {res['with_face']} karede yüz; yaw {res.get('yaw_min')}…{res.get('yaw_max')}°;"
          f" profil adayı {len(out)}")
    return out


def draw(path, rgb, obs: silhouette.ProfileObs):
    img = rgb[..., ::-1].copy()
    cnts, _ = cv2.findContours(obs.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(img, cnts, -1, (0, 200, 0), 1)
    for x, y in obs.contour.astype(int):
        if obs.face_rows[0] <= y <= obs.face_rows[1]:
            cv2.circle(img, (x, y), 1, (0, 0, 255), -1)
    cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 92])


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    args = ap.parse_args()
    folder = Path(args.folder)
    out = ROOT / "workspace" / "debug" / folder.name
    out.mkdir(parents=True, exist_ok=True)
    video = next(p for p in folder.iterdir() if p.suffix.lower() in {".mp4", ".mov", ".m4v"})
    for e in profile_frames(video):
        rgb = e["_image"]
        obs = silhouette.observe(f"{e['side']}@{e['t']:.1f}", rgb)
        c = obs.contour
        fc = c[(c[:, 1] >= obs.face_rows[0]) & (c[:, 1] <= obs.face_rows[1])]
        tip = fc[np.argmax(fc[:, 0] * obs.direction)]
        print(f"  {obs.view_id}: {obs.wh[0]}x{obs.wh[1]}, yaw önce {e.get('yaw')}, yüz {'var' if e.get('face') else 'yok'}, "
              f"bakış {'sağa' if obs.direction > 0 else 'sola'}, yüz satırları {obs.face_rows}, "
              f"en uç nokta (burun ucu adayı) x={tip[0]:.0f} y={tip[1]:.0f}, baş alanı %{100 * obs.mask.mean():.0f}, "
              f"yüz satırlarında kenara değen kontur %{100 * obs.border[(c[:, 1] >= obs.face_rows[0]) & (c[:, 1] <= obs.face_rows[1])].mean():.0f}")
        prof = fc[::max(1, len(fc) // 16)]
        print("     kontur (y: x):", " ".join(f"{y:.0f}:{x:.0f}" for x, y in prof))
        cv2.imwrite(str(out / f"profile_{e['side']}_frame.jpg"), rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
        draw(out / f"profile_{e['side']}.jpg", rgb, obs)
    print(f"görsel kontrol (yalnız yerelde): {out.relative_to(ROOT)}\\profile_*.jpg")


if __name__ == "__main__":
    main()
