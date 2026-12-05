"""MediaPipe Face Landmarker modelini backend/models/ altına indirir (bir kez, internetle).

Kaynak: MediaPipe Face Landmarker resmi sayfasının "Models" tablosundaki bağlantı.
Kullanım (backend/ klasöründe):  .venv\\Scripts\\python scripts\\download_models.py
"""
from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

URL = "https://huggingface.co/litert-community/MediaPipe-FaceLandmarker/resolve/main/face_landmarker.task"
DST = Path(__file__).resolve().parent.parent / "models" / "face_landmarker.task"


def main() -> int:
    if DST.exists() and DST.stat().st_size > 0:
        print(f"zaten var: {DST} ({DST.stat().st_size} bayt)")
        return 0
    DST.parent.mkdir(parents=True, exist_ok=True)
    tmp = DST.with_suffix(".part")
    req = urllib.request.Request(URL, headers={"User-Agent": "python-urllib"})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 16):
            f.write(chunk)
    tmp.replace(DST)
    sha = hashlib.sha256(DST.read_bytes()).hexdigest()
    print(f"indirildi: {DST} ({DST.stat().st_size} bayt, sha256 {sha})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
