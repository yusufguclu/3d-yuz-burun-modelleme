"""Yüklü modeller deposu: workspace/saved/<id>/{model.glb, model.json, state.json, thumb.jpg}.

Yalnızca standart kütüphane; `pipeline` paketini import etmez (kök klasör dışarıdan gelir).
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
import shutil
import threading
from datetime import datetime, timezone
from pathlib import Path

log = logging.getLogger("burun.saved")

ID_RE = re.compile(r"^[0-9a-f]{32}$")
_NAME_RE = re.compile(r"^Model (\d+)$")
NAME_MAX = 60
NOSE_MAX_KEYS = 32
NOSE_KEY_MAX = 40
THUMB_MAX = 300 * 1024


class SavedModelError(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _write_atomic(path: Path, data: bytes) -> None:
    """Önce <ad>.tmp'ye yaz, sonra yerine taşı."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _write_json(path: Path, obj) -> None:
    _write_atomic(path, json.dumps(obj, ensure_ascii=False, indent=2).encode("utf-8"))


def _clean_nose_values(raw) -> dict[str, float]:
    bad = SavedModelError(400, "bad_nose_values", "Burun değerleri geçersiz.")
    if not isinstance(raw, dict) or len(raw) > NOSE_MAX_KEYS:
        raise bad
    out: dict[str, float] = {}
    for k, v in raw.items():
        if not isinstance(k, str) or not (0 < len(k) <= NOSE_KEY_MAX):
            raise bad
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise bad
        if v != 0:  # sıfır = değişiklik yok, saklanmaz
            out[k] = float(v)
    return out


class SavedModels:
    def __init__(self, root: Path, url_prefix: str = "/saved"):
        self.root = Path(root)
        self.url_prefix = url_prefix.rstrip("/")
        self._lock = threading.Lock()

    # --- yardımcılar ---
    def _dir(self, model_id: str) -> Path:
        if not isinstance(model_id, str) or not ID_RE.match(model_id):
            raise SavedModelError(404, "not_found", "Model bulunamadı.")
        d = self.root / model_id
        if not (d / "state.json").is_file():
            raise SavedModelError(404, "not_found", "Model bulunamadı.")
        return d

    def _read_state(self, d: Path) -> dict:
        return json.loads((d / "state.json").read_text(encoding="utf-8"))

    def _entry(self, model_id: str, d: Path, st: dict) -> dict:
        nose = st.get("nose_values") or {}
        base = f"{self.url_prefix}/{model_id}"
        return {
            "id": model_id,
            "name": st.get("name", ""),
            "created_at": st.get("created_at", ""),
            "updated_at": st.get("updated_at", ""),
            "nose_values": nose,
            "change_count": len(nose),
            "model_url": f"{base}/model.glb",
            "model_json_url": f"{base}/model.json",
            "thumb_url": f"{base}/thumb.jpg" if (d / "thumb.jpg").is_file() else None,
        }

    def _next_number(self) -> int:
        counter = 0
        try:
            counter = int((self.root / ".sayac").read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            pass
        highest = 0
        for d in self.root.iterdir():
            if not ID_RE.match(d.name):
                continue
            try:
                m = _NAME_RE.match(self._read_state(d).get("name", ""))
            except (OSError, ValueError, AttributeError):
                continue
            if m:
                highest = max(highest, int(m.group(1)))
        n = max(counter, highest) + 1
        _write_atomic(self.root / ".sayac", str(n).encode("ascii"))
        return n

    # --- genel arayüz ---
    def save_from_output(self, model_id: str, out_dir: Path, app_version: str = "") -> bool:
        """Çıktı klasöründeki modeli depoya kopyalar. Yer tutucu/eksik/hatalıysa False döner."""
        with self._lock:
            tmp_dir = None
            try:
                if not ID_RE.match(model_id):
                    return False
                out_dir = Path(out_dir)
                glb, meta = out_dir / "model.glb", out_dir / "model.json"
                if not glb.is_file() or not meta.is_file():
                    return False
                info = json.loads(meta.read_text(encoding="utf-8"))
                if isinstance(info, dict) and info.get("geometry_source") == "placeholder":
                    return False
                final = self.root / model_id
                if final.exists():
                    return False
                self.root.mkdir(parents=True, exist_ok=True)
                tmp_dir = self.root / f"{model_id}.tmp"
                shutil.rmtree(tmp_dir, ignore_errors=True)
                tmp_dir.mkdir()
                shutil.copyfile(glb, tmp_dir / "model.glb")
                shutil.copyfile(meta, tmp_dir / "model.json")
                now = _now()
                _write_json(tmp_dir / "state.json", {
                    "name": f"Model {self._next_number()}",
                    "created_at": now,
                    "updated_at": now,
                    "nose_values": {},
                    "app_version": app_version,
                })
                os.replace(tmp_dir, final)
                return True
            except Exception as e:  # hiçbir hata dışarı sızmaz
                log.warning("model kaydedilemedi (%s): %s", model_id, e)
                if tmp_dir is not None:
                    shutil.rmtree(tmp_dir, ignore_errors=True)
                return False

    def list(self) -> list[dict]:
        """Kayıtlı modeller, yeniden eskiye. Yarım/bozuk klasörler atlanır."""
        with self._lock:
            entries: list[dict] = []
            if not self.root.is_dir():
                return entries
            for d in self.root.iterdir():
                if not ID_RE.match(d.name) or not d.is_dir():
                    continue
                try:
                    entries.append(self._entry(d.name, d, self._read_state(d)))
                except (OSError, ValueError, AttributeError):
                    log.warning("bozuk kayıt atlandı: %s", d.name)
            entries.sort(key=lambda e: e["created_at"], reverse=True)
            return entries

    def get(self, model_id: str) -> dict:
        with self._lock:
            d = self._dir(model_id)
            return self._entry(model_id, d, self._read_state(d))

    def update(self, model_id: str, payload: dict) -> dict:
        with self._lock:
            d = self._dir(model_id)
            if not isinstance(payload, dict):
                raise SavedModelError(400, "bad_payload", "Geçersiz istek.")
            st = self._read_state(d)
            if "name" in payload:
                name = payload["name"]
                if not isinstance(name, str) or not (1 <= len(name.strip()) <= NAME_MAX):
                    raise SavedModelError(400, "bad_name", "Ad 1-60 karakter olmalı.")
                st["name"] = name.strip()
            if "nose_values" in payload:
                st["nose_values"] = _clean_nose_values(payload["nose_values"])
            st["updated_at"] = _now()
            _write_json(d / "state.json", st)
            return self._entry(model_id, d, st)

    def set_thumb(self, model_id: str, data: bytes) -> None:
        with self._lock:
            d = self._dir(model_id)
            if not data.startswith(b"\xff\xd8\xff"):
                raise SavedModelError(400, "bad_thumb", "Küçük resim JPEG olmalı.")
            if len(data) > THUMB_MAX:
                raise SavedModelError(400, "thumb_too_big", "Küçük resim çok büyük.")
            _write_atomic(d / "thumb.jpg", data)

    def delete(self, model_id: str) -> None:
        with self._lock:
            d = self._dir(model_id)
            shutil.rmtree(d)
