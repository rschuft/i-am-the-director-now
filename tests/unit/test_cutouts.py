"""The actors' photos Generate sends, as they are or cut out (``imagegen/cutouts.py``): the cut-out geometry, the
driver's ``cutout`` command and the setting. Post-S13 W37: the setting was the reference sheet's "Photos for the
views" (C2f); the sheet maker was removed, Generate (which read it from the start) keeps it, in the Cast."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from i_am_the_director_now.cast import geometry as geo
from i_am_the_director_now.imagegen import cutouts, driver, sources, start_jobs


def test_cut_photo_keeps_the_photo_size_and_the_box_place(tmp_path) -> None:
    path = tmp_path / "p.png"
    Image.new("RGB", (100, 80), (10, 20, 30)).save(path)
    photo = sources.SourcePhoto("photo_0000000000000001", 0, geo.FACE, path, geo.Box(60, -10, 60, 50), None)
    assert cutouts.region(photo, (100, 80)) == (60, 0, 100, 40)  # clamped to the photo
    items = cutouts.write_inputs(tmp_path / "cut", [photo])
    with Image.open(items[0]["src"]) as box:
        assert box.size == (40, 40)
    Image.new("RGB", (40, 40), (200, 0, 0)).save(items[0]["dest"])
    out = cutouts.cut_photo(photo, Path(items[0]["dest"]))
    assert out.size == (100, 80)
    assert out.getpixel((70, 10)) == (200, 0, 0) and out.getpixel((10, 10)) == sources.BACKGROUND
    assert out.getpixel((70, 60)) == sources.BACKGROUND  # below the box
    Image.new("RGB", (39, 40)).save(items[0]["dest"])
    with pytest.raises(ValueError, match="not the box's 40x40"):
        cutouts.cut_photo(photo, Path(items[0]["dest"]))
    outside = sources.SourcePhoto("photo_0000000000000002", 0, geo.FACE, path, geo.Box(120, 0, 10, 10), None)
    with pytest.raises(ValueError, match="outside the photo"):
        cutouts.region(outside, (100, 80))
    assert cutouts.normalized_mode("cutout") == "cutout" and cutouts.normalized_mode(None) == cutouts.DEFAULT_MODE


def test_the_driver_runs_the_cut_out_command(tmp_path, monkeypatch) -> None:
    called = []
    monkeypatch.setattr(cutouts, "run", lambda request, events: called.append((request, events.path)))
    request, events = tmp_path / "cutouts.json", tmp_path / "events.jsonl"
    assert driver.main(["driver", "cutout", str(request), str(events)]) == 0
    assert called == [(request, events)]
    assert driver.main(["driver", "cutout", str(request)]) == 2


class _Prefs:
    def __init__(self, stored: dict | None = None) -> None:
        self.stored = dict(stored or {})

    def load_preferences(self) -> dict:
        return dict(self.stored)

    def save_preferences(self, changes: dict) -> None:
        self.stored.update(changes)


def _runner(tmp_path, store, installed: bool) -> start_jobs.StartImageRunner:
    from types import SimpleNamespace

    settings = SimpleNamespace(venv_dir=tmp_path / "venv", logs_dir=tmp_path / "logs")
    return start_jobs.StartImageRunner(settings, SimpleNamespace(), root=tmp_path / "start-images", store=store,
                                       scan=lambda s: None, cutout_installed=lambda s: installed)  # fmt: skip


def test_the_setting_is_generates_its_default_is_cut_out_and_its_key_is_kept(tmp_path) -> None:
    store = _Prefs()
    runner = _runner(tmp_path, store, installed=False)
    view = runner.photos_view()
    assert view["mode"] == view["default"] == cutouts.CUTOUT and view["available"] is False
    assert "Generate with actors and cut-out photos asks to download it first" in view["note"]
    assert [m["id"] for m in view["modes"]] == ["original", "cutout"]
    assert runner.set_photos_mode("original")["mode"] == "original"
    assert store.stored == {"sheet_sources": "original"}  # the key the reference sheet's setting had (no migration)
    with pytest.raises(start_jobs.StartRejected, match="one of original, cutout"):
        runner.set_photos_mode("cut")
    assert _runner(tmp_path, _Prefs({"sheet_sources": "cutout"}), installed=True).photos_view() == {
        "mode": "cutout", "default": "cutout", "available": True, "note": None,
        "modes": [{"id": "original", "label": "Original photos"}, {"id": "cutout", "label": "Cut out (the person on plain grey)"}]}  # fmt: skip
