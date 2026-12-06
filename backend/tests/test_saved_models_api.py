"""Yüklü modeller uçları: app.py fonksiyonları doğrudan çağrılır (httpx/TestClient yok, sentetik veri)."""
from __future__ import annotations

import io
import json
import logging
import shutil
import sys
from pathlib import Path

from fastapi import UploadFile

BACKEND_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BACKEND_DIR.parent
sys.path.insert(0, str(BACKEND_DIR))

import app  # noqa: E402

logging.getLogger("burun.app").setLevel(logging.WARNING)  # model günlüğü test çıktısına karışmasın

TEST_ROOT = REPO_ROOT / "workspace" / "_test_yuklu"
OUTPUTS = TEST_ROOT / "outputs"
UPLOADS = TEST_ROOT / "uploads"
SAVED = TEST_ROOT / "saved"
TEMPLATE_GLB = REPO_ROOT / "assets" / "flame_base.glb"

_source = {"value": "fit"}


def _fake_run(views, ctx):
    shutil.copyfile(TEMPLATE_GLB, ctx.out_dir / "model.glb")
    (ctx.out_dir / "model.json").write_text(json.dumps({"geometry_source": _source["value"]}), encoding="utf-8")
    return {"model_id": ctx.model_id, "geometry_source": _source["value"], "stage_times_ms": {},
            "total_ms": 1.0, "warnings": [], "views": []}


def _upload() -> UploadFile:
    return UploadFile(filename="on.jpg", file=io.BytesIO(b"x"))


def _reconstruct(source: str = "fit") -> dict:
    _source["value"] = source
    return app.reconstruct(files=[_upload()], manual_slots=None, slots=None, safe_mode=None)


def _reset() -> None:
    shutil.rmtree(TEST_ROOT, ignore_errors=True)
    for d in (OUTPUTS, UPLOADS, SAVED):
        d.mkdir(parents=True)
    app.saved = app.SavedModels(SAVED)


def _expect_api_error(fn, status: int) -> None:
    try:
        fn()
    except app.ApiError as e:
        assert e.status == status, (e.status, e.code)
        return
    raise AssertionError("ApiError bekleniyordu")


def test_reconstruct_saves_model():
    _reset()
    r = _reconstruct()
    assert r["saved"] is True
    assert [e["id"] for e in app.list_models()["models"]] == [r["model_id"]]


def test_reconstruct_placeholder_not_saved():
    _reset()
    r = _reconstruct("placeholder")
    assert r["saved"] is False
    assert app.list_models()["models"] == []


def test_startup_purge_keeps_saved():
    _reset()
    _reconstruct()
    assert any(OUTPUTS.iterdir())
    app.purge_all()
    assert len(app.list_models()["models"]) == 1
    assert not any(OUTPUTS.iterdir())


def test_api_purge_removes_saved():
    _reset()
    _reconstruct()
    app.purge()
    assert app.list_models()["models"] == []
    assert not any(SAVED.iterdir())  # .sayac da gider


def test_route_errors_map_to_api_error():
    _reset()
    model_id = _reconstruct()["model_id"]
    _expect_api_error(lambda: app.update_model("../x", {}), 404)
    _expect_api_error(lambda: app.update_model(model_id, {"nose_values": {"a": "1"}}), 400)
    entry = app.update_model(model_id, {"nose_values": {"dorsal_hump": -2.0}})
    assert entry["change_count"] == 1
    assert app.delete_model(model_id) == {"ok": True}
    assert app.list_models()["models"] == []


def main() -> None:
    original = (app.config.OUTPUT_ROOT, app.config.UPLOAD_ROOT, getattr(app.config, "SAVED_ROOT", None),
                app.runner.run, getattr(app, "saved", None))
    app.config.OUTPUT_ROOT, app.config.UPLOAD_ROOT = OUTPUTS, UPLOADS
    app.config.SAVED_ROOT = SAVED
    app.runner.run = _fake_run
    try:
        test_reconstruct_saves_model()
        test_reconstruct_placeholder_not_saved()
        test_startup_purge_keeps_saved()
        test_api_purge_removes_saved()
        test_route_errors_map_to_api_error()
    finally:
        (app.config.OUTPUT_ROOT, app.config.UPLOAD_ROOT, app.config.SAVED_ROOT,
         app.runner.run, app.saved) = original
        shutil.rmtree(TEST_ROOT, ignore_errors=True)
    print("OK")


if __name__ == "__main__":
    main()
