"""Geliştirme aracı (A): bir klasördeki fotoğraflara FLAME oturtur; yalnız SAYISAL özet yazar.

Önce detect_landmarks.py çalışmış olmalı (workspace/debug/<klasör>/landmarks.npz).
Görsel kontrol dosyaları yalnız yerelde, workspace/debug/<klasör>/ altına yazılır (gitignore'da):
  overlay_<yuva>.jpg  : yeşil = MediaPipe noktası, kırmızı = oturtulmuş FLAME noktası, gri = mesh
  fit_<mod>.obj       : oturtulmuş kafa (UV'li; flame_base ile aynı topoloji)

Kullanım (repo kökünden):  python backend/tools/fit_folder.py data/yuz-tuna
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
from pipeline.fitting import FitView, fit_multiview  # noqa: E402
from pipeline.flame import get_flame  # noqa: E402
from pipeline import scale  # noqa: E402


def load_cache(folder: Path) -> list[FitView]:
    d = np.load(ROOT / "workspace" / "debug" / folder.name / "landmarks.npz")
    slots = sorted({k.split("__")[0] for k in d.files}, key=lambda s: (s != "front", s))
    out = []
    for s in slots:
        w, h = d[f"{s}__wh"].tolist()
        pts = d[f"{s}__pts"][:, :2] * np.array([w, h], np.float32)
        f35 = float(d[f"{s}__f35"]) or None
        out.append(FitView(s, pts, (int(w), int(h)), f35))
    return out


def write_obj(path, verts, flame):
    uv = json.loads((ROOT / "assets" / "flame_uv.json").read_text())
    lines = [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in verts]
    lines += [f"vt {u:.6f} {v:.6f}" for u, v in uv["vt"]]
    lines += [f"f {a}/{ta} {b}/{tb} {c}/{tc}" for (a, b, c), (ta, tb, tc) in
              zip(flame.faces_np + 1, np.asarray(uv["ft"]) + 1)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_overlay(path, img_path, view, cam, verts, psi_lm, flame):
    import cv2
    from PIL import Image, ImageOps

    img = np.asarray(ImageOps.exif_transpose(Image.open(img_path)).convert("RGB"))[..., ::-1].copy()
    R, t = np.asarray(cam["R"]), np.asarray(cam["t"])
    K = np.array([[cam["f"], 0, cam["cx"]], [0, cam["f"], cam["cy"]], [0, 0, 1]])

    def proj(p):
        pc = p @ R.T + t
        return (pc[:, :2] / pc[:, 2:3]) * cam["f"] + np.array([cam["cx"], cam["cy"]]), pc[:, 2]

    vp, _ = proj(verts)
    n = flame.vertex_normals(__import__("torch").as_tensor(verts)).numpy() @ R.T
    for a, b, c in flame.faces_np:  # yalnız kameraya bakan üçgenler
        if (n[[a, b, c], 2] < 0).all():
            cv2.polylines(img, [vp[[a, b, c]].astype(np.int32)], True, (170, 170, 170), 1, cv2.LINE_AA)
    lp, _ = proj(psi_lm)
    r = max(3, img.shape[0] // 500)
    for p in view.pts_px[flame.lmk.mp_ids]:
        cv2.circle(img, tuple(int(x) for x in p), r, (0, 220, 0), -1, cv2.LINE_AA)
    for p in lp:
        cv2.circle(img, tuple(int(x) for x in p), r, (0, 0, 255), -1, cv2.LINE_AA)
    s = 1600 / max(img.shape[:2])
    cv2.imwrite(str(path), cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 90])


def report(tag, res):
    print(f"\n[{tag}] süre {res.timings_ms['total']:.0f} ms (başlangıç {res.timings_ms['init']:.0f}, "
          f"rijit {res.timings_ms['rigid']:.0f}, tam {res.timings_ms['full']:.0f}); f35 = {res.f35:.1f} mm; "
          f"|β| = {np.linalg.norm(res.beta):.2f}")
    for p in res.per_view:
        print(f"  {p['name']:8s} görünür {p['visible']:3d}/{p['visible'] + p['hidden']}, hata ort. {p['err_px_mean']:5.1f} px "
              f"({p['err_pct_face']:.2f}% yüz, ≈{p['err_mm_mean']:.2f} mm), burun {p['err_px_nose']:5.1f} px "
              f"(≈{p['err_mm_nose']:.2f} mm), uzaklık {p['distance_m']:.2f} m")
    size = res.vertices.max(0) - res.vertices.min(0)
    print(f"  kafa boyutu (m): {np.round(size, 3).tolist()}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    folder = Path(args.folder)
    out = ROOT / "workspace" / "debug" / folder.name
    views = load_cache(folder)
    flame = get_flame(args.device)
    import torch

    runs = [("tek görünüm (ön)", "front", [v for v in views if v.name == "front"]), ("çok açılı", "multi", views)]
    for tag, key, vs in runs:
        res = fit_multiview(vs, flame, device=args.device)
        report(tag, res)
        info = scale.measure(vs, res.cameras, res.vertices)
        _, _, info = scale.apply(res.vertices, res.cameras, info)
        print(f"  iris ölçeği: IPD yakın {info.get('ipd_near_mm')} mm, uzak {info.get('ipd_far_mm')} mm "
              f"(dikey çapla {info.get('ipd_far_mm_vertical')} mm) "
              f"(kullanılan: {info['used']}); FLAME IPD {info['ipd_model_mm']} mm -> ölçek {info['scale']}"
              + (f"; UYARI: {info['warning']}" if info.get("warning") else ""))
        write_obj(out / f"fit_{key}.obj", res.vertices, flame)
        l0, ls, le = flame.landmark_basis(len(res.beta), res.psi.shape[1])
        by_name = {v.name: v for v in vs}  # atlanan görünüm olabilir
        for i, cam in enumerate(res.cameras):
            v = by_name[cam["view_id"]]
            lm = (l0 + ls @ torch.as_tensor(res.beta) + le @ torch.as_tensor(res.psi[i])).numpy()
            img = next(p for p in folder.iterdir() if p.stem == v.name)
            write_overlay(out / f"overlay_{key}_{v.name}.jpg", img, v, cam, res.vertices, lm, flame)
    print(f"\ngörsel kontrol (yalnız yerelde): {out.relative_to(ROOT)}\\overlay_*.jpg, fit_*.obj")


if __name__ == "__main__":
    main()
