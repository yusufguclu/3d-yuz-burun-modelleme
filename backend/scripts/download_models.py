"""MediaPipe modellerini backend/models/ altına indirir (bir kez, internetle).

Kaynak: MediaPipe resmi sayfalarının "Models" tablolarındaki bağlantılar
(Face Landmarker, Pose Landmarker, Image Segmenter). Var olan dosyalar yeniden indirilmez.
Kullanım (backend/ klasöründe):  .venv\\Scripts\\python scripts\\download_models.py
"""
from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODELS = {
    # Yüz noktaları + dönüşüm matrisi (yaw)
    "face_landmarker.task":
        "https://huggingface.co/litert-community/MediaPipe-FaceLandmarker/resolve/main/face_landmarker.task",
    # Vücut noktaları: profil fotoğrafında yüz bulunamayınca burun/kulak konumundan taraf
    "pose_landmarker_full.task":
        "https://huggingface.co/litert-community/MediaPipe-PoseLandmarker-Full/resolve/main/pose_landmarker_full.task",
    # B'nin doku maskesi: 0 arka plan, 1 saç, 2 vücut teni, 3 yüz teni, 4 giysi, 5 diğer
    "selfie_multiclass_256x256.tflite":
        "https://huggingface.co/litert-community/MediaPipe-ImageSegmenter-Selfie-Multiclass/resolve/main/selfie_multiclass_256x256.tflite",
}


def fetch(name: str, url: str) -> None:
    dst = MODELS_DIR / name
    if dst.exists() and dst.stat().st_size > 0:
        print(f"zaten var: {dst} ({dst.stat().st_size} bayt)")
        return
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".part")
    req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 16):
            f.write(chunk)
    tmp.replace(dst)
    sha = hashlib.sha256(dst.read_bytes()).hexdigest()
    print(f"indirildi: {dst} ({dst.stat().st_size} bayt, sha256 {sha})")


def main() -> int:
    for name, url in MODELS.items():
        fetch(name, url)
    return 0


if __name__ == "__main__":
    sys.exit(main())
