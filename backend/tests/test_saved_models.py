"""SavedModels depolama sınıfı testleri (yalnızca sentetik veri, geçici klasör)."""
from __future__ import annotations

import json
import logging
import tempfile
from pathlib import Path

from backend.saved_models import ID_RE, SavedModelError, SavedModels

ID1 = "a" * 32
ID2 = "b" * 32
ID3 = "c" * 32
ID4 = "d" * 32
ID_UNKNOWN = "e" * 32


def _fake_output(tmp: Path, source: str = "fit", name: str = "out") -> Path:
    out = tmp / name
    out.mkdir()
    (out / "model.glb").write_bytes(b"glTF-sentetik")
    (out / "model.json").write_text(json.dumps({"geometry_source": source}), encoding="utf-8")
    return out


def _store(tmp: Path) -> tuple[SavedModels, Path]:
    root = tmp / "saved"
    return SavedModels(root), root


def _expect_error(fn, status: int) -> None:
    try:
        fn()
    except SavedModelError as e:
        assert e.status == status, (e.status, e.code)
        return
    raise AssertionError("SavedModelError bekleniyordu")


def test_save_and_list():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        store, root = _store(tmp)
        out = _fake_output(tmp)
        ok = store.save_from_output(ID1, out)
        assert ok is True
        [e] = store.list()
        assert e["id"] == ID1 and e["name"] == "Model 1" and e["change_count"] == 0
        assert e["model_url"] == f"/saved/{ID1}/model.glb" and e["thumb_url"] is None
        assert e["model_json_url"] == f"/saved/{ID1}/model.json"
        assert (root / ID1 / "model.json").exists() and (root / ID1 / "state.json").exists()
        assert ID_RE.match(ID1)


def test_placeholder_not_saved():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        store, root = _store(tmp)
        assert store.save_from_output(ID1, _fake_output(tmp, "placeholder")) is False
        assert store.list() == [] and not (root / ID1).exists()


def test_missing_output_returns_false():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        store, root = _store(tmp)
        empty = tmp / "bos"
        empty.mkdir()
        assert store.save_from_output(ID1, empty) is False and not (root / ID1).exists()
        assert not (root / f"{ID1}.tmp").exists()


def test_numbering_never_repeats():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        store, root = _store(tmp)
        for i, mid in enumerate((ID1, ID2, ID3)):
            assert store.save_from_output(mid, _fake_output(tmp, name=f"o{i}"))
        assert sorted(e["name"] for e in store.list()) == ["Model 1", "Model 2", "Model 3"]
        store.delete(ID3)
        store2 = SavedModels(root)  # yeniden başlatma
        assert store2.save_from_output(ID4, _fake_output(tmp, name="o4"))
        assert store2.get(ID4)["name"] == "Model 4"


def test_update_nose_values_and_name():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        store, root = _store(tmp)
        store.save_from_output(ID1, _fake_output(tmp))
        e = store.update(ID1, {"nose_values": {"dorsal_hump": -2.0, "tip_width": 0, "radix": 1}})
        assert e["nose_values"] == {"dorsal_hump": -2.0, "radix": 1.0} and e["change_count"] == 2
        e = store.update(ID1, {"name": "  Ayşe Gül Öztürk  "})
        assert e["name"] == "Ayşe Gül Öztürk"
        assert "Ayşe" in (root / ID1 / "state.json").read_text(encoding="utf-8")
        assert store.get(ID1)["nose_values"] == {"dorsal_hump": -2.0, "radix": 1.0}


def test_update_rejects_bad_input():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        store, _ = _store(tmp)
        store.save_from_output(ID1, _fake_output(tmp))
        for bad in ({"name": "   "}, {"name": "x" * 61}, {"nose_values": {"a": "1"}},
                    {"nose_values": {"a": float("nan")}}, {"nose_values": {"a": True}},
                    {"nose_values": {f"k{i}": 1 for i in range(33)}}, {"nose_values": []},
                    {"nose_values": {"k" * 41: 1}}):
            _expect_error(lambda b=bad: store.update(ID1, b), 400)
        assert store.get(ID1)["name"] == "Model 1"


def test_bad_or_unknown_id_is_404():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        store, _ = _store(tmp)
        store.save_from_output(ID1, _fake_output(tmp))
        for bad in ("../outputs", ID1.upper(), "abc", ID_UNKNOWN):
            _expect_error(lambda b=bad: store.get(b), 404)
            _expect_error(lambda b=bad: store.update(b, {"name": "x"}), 404)
            _expect_error(lambda b=bad: store.set_thumb(b, b"\xff\xd8\xff0"), 404)
            _expect_error(lambda b=bad: store.delete(b), 404)


def test_thumb():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        store, _ = _store(tmp)
        store.save_from_output(ID1, _fake_output(tmp))
        store.set_thumb(ID1, b"\xff\xd8\xff" + b"0" * 100)
        assert store.get(ID1)["thumb_url"] == f"/saved/{ID1}/thumb.jpg"
        _expect_error(lambda: store.set_thumb(ID1, b"\x89PNG\r\n\x1a\n" + b"0" * 50), 400)
        _expect_error(lambda: store.set_thumb(ID1, b"\xff\xd8\xff" + b"0" * (300 * 1024 - 2)), 400)


def test_delete():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        store, root = _store(tmp)
        store.save_from_output(ID1, _fake_output(tmp))
        store.delete(ID1)
        assert store.list() == [] and not (root / ID1).exists()


def test_list_skips_broken_folders():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        store, root = _store(tmp)
        store.save_from_output(ID1, _fake_output(tmp))
        (root / ID2).mkdir()  # state.json yok
        (root / ID3).mkdir()
        (root / ID3 / "state.json").write_text("{bozuk", encoding="utf-8")
        (root / "rastgele").mkdir()
        log = logging.getLogger("burun.saved")
        seen: list[str] = []
        handler = logging.Handler()
        handler.emit = lambda record: seen.append(record.getMessage())
        log.addHandler(handler)
        log.propagate = False  # uyarı test çıktısına karışmasın
        try:
            assert [e["id"] for e in store.list()] == [ID1]
        finally:
            log.removeHandler(handler)
            log.propagate = True
        assert any(ID2 in m for m in seen) and any(ID3 in m for m in seen)


def test_list_order_newest_first():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        store, root = _store(tmp)
        store.save_from_output(ID1, _fake_output(tmp, name="o1"))
        store.save_from_output(ID2, _fake_output(tmp, name="o2"))
        for mid, ts in ((ID1, "2020-01-01T00:00:00+00:00"), (ID2, "2021-01-01T00:00:00+00:00")):
            p = root / mid / "state.json"
            st = json.loads(p.read_text(encoding="utf-8"))
            st["created_at"] = ts
            p.write_text(json.dumps(st), encoding="utf-8")
        assert [e["id"] for e in store.list()] == [ID2, ID1]


def main():
    test_save_and_list()
    test_placeholder_not_saved()
    test_missing_output_returns_false()
    test_numbering_never_repeats()
    test_update_nose_values_and_name()
    test_update_rejects_bad_input()
    test_bad_or_unknown_id_is_404()
    test_thumb()
    test_delete()
    test_list_skips_broken_folders()
    test_list_order_newest_first()
    print("OK")


if __name__ == "__main__":
    main()
