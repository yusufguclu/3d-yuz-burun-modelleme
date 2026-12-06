"""Ortak sabitler: klasörler, yuvalar, yaw eşikleri, güvenli mod.

Tüm ekip bu dosyadaki sabitlere uyar; bir eşik değişecekse burada değişir.
"""
from __future__ import annotations

import os
from pathlib import Path

APP_VERSION = "v0.1-dev"

# --- Klasörler -------------------------------------------------------------
BACKEND_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BACKEND_DIR.parent

# Üretilen modeller: /outputs/{id}/... olarak sunulur (.gitignore'da).
OUTPUT_ROOT = REPO_ROOT / "outputs"
# Yüklenen ham dosyalar: hiçbir zaman sunulmaz (.gitignore'daki workspace/ altında).
# data/ bilerek kullanılmıyor: orada ekibin test çekimleri durur ve purge onu silmemeli.
UPLOAD_ROOT = REPO_ROOT / "workspace" / "uploads"
# Yüklü modeller (model + burun ayarları, fotoğraf yok): /saved/{id}/... olarak sunulur.
# Açılış temizliği dokunmaz; yalnız /api/purge ("Verileri sil") siler.
SAVED_ROOT = REPO_ROOT / "workspace" / "saved"

ASSETS_DIR = REPO_ROOT / "assets"
TEMPLATE_GLB = ASSETS_DIR / "flame_base.glb"  # A'nın Adım 0 dosyası
FRONTEND_DIST = REPO_ROOT / "frontend" / "dist"

MODELS_DIR = BACKEND_DIR / "models"
FACE_LANDMARKER_TASK = MODELS_DIR / "face_landmarker.task"
# Kapatma anahtarı: BURUN_LANDMARKER=0 → yüz noktaları hiç çalışmaz (kontrolsüz devam).
LANDMARKER_ENABLED = os.environ.get("BURUN_LANDMARKER", "1").strip() != "0"

# --- Girdi -----------------------------------------------------------------
IMAGE_EXTS = {".heic", ".heif", ".jpg", ".jpeg", ".png", ".webp"}
VIDEO_EXTS = {".mov", ".mp4", ".m4v"}
# Yüz noktaları için görüntünün uzun kenarı en çok bu kadar (hız için, PLAN 9. bölüm).
LANDMARK_MAX_SIDE = 1280

# --- Yuvalar ---------------------------------------------------------------
SLOTS = ["front", "right_45", "left_45", "right_90", "left_90", "bottom", "video"]
SLOT_LABELS_TR = {
    "front": "Ön",
    "right_45": "Sağ 45°",
    "left_45": "Sol 45°",
    "right_90": "Sağ 90° (profil)",
    "left_90": "Sol 90° (profil)",
    "bottom": "Alt açı (burun altı)",
    "video": "Video",
}
# Eski yazımlar da kabul edilir (right45 → right_45 vb.).
SLOT_ALIASES = {s.replace("_", ""): s for s in SLOTS if "_" in s}


def normalize_slot(value: str | None) -> str | None:
    if value is None:
        return None
    v = str(value).strip().lower().replace("-", "_")
    if not v or v in ("null", "none"):
        return None
    return SLOT_ALIASES.get(v, v)

# Yaw eşikleri (derece, mutlak değer). 15–25 arası "ara bölge": en yakın yuvaya
# atanır ve uyarı döner.
YAW_FRONT_MAX = 15.0
YAW_DIAGONAL_MIN = 25.0
YAW_DIAGONAL_MAX = 60.0  # bunun üstü profil (90)
PITCH_BOTTOM_MIN = 15.0  # kameranın aşağıdan yukarıya (çene/burun altına) baktığı alt açı eşiği

# SAĞ-SOL İŞARETİ — TEK YER BURASI.
# Ham yaw MediaPipe dönüşüm matrisinden gelir: atan2(R[0,2], R[2,2]).
# POZİTİF yaw = fotoğrafı çekilen kişinin yüzünün SAĞ tarafı görünür ("right_45"/"right_90": sağ yanak/kulak).
# NEGATİF yaw = kişinin SOL tarafı görünür ("left_45"/"left_90": sol yanak/kulak).
# Gerçek çekimlerde kişi sol yanağını gösterince (left_45/90) ham yaw negatif çıktığından işaret +1.
YAW_SIGN = 1.0

# --- Güvenli mod -----------------------------------------------------------
# Açıkken: siluet ve video kapalı; yalnız nokta oturtma + ön ağırlıklı doku (PLAN 9. bölüm).
# Ortam değişkeni BURUN_SAFE_MODE=1 ya da `python app.py --safe-mode`; istek başına da
# /api/reconstruct formunda safe_mode=true gönderilebilir.
SAFE_MODE = os.environ.get("BURUN_SAFE_MODE", "0").strip().lower() in {"1", "true", "yes", "evet"}
