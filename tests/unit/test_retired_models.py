"""Post-S13 W37: the retired model files deleted at the app's start, at their exact places and sizes only.

The Owner, 2026-11-29: "Remove ingredients and the reference sheet maker, if Qwen image-edit isn't used any more that
can also be removed". ``models/retired.py`` records each retired file by its place under ``.local\\models`` and its
size; a start deletes a file only when it is there, a plain file, exactly that size, with no link or junction on the
way, then the emptied folders by a plain ``rmdir``. Nothing is ever listed. Every models folder here is a scratch
folder under ``tmp_path`` with small fake files (the large files' sizes are stood in where a test needs them).
"""

from __future__ import annotations

import glob
import json
import logging
import os
from pathlib import Path

import pytest

from i_am_the_director_now.models import retired

REPO = Path(__file__).resolve().parents[2]
README = f"{retired.QWEN}/README.md"  # a small retired file: its real size is cheap to write
INDEX = f"{retired.QWEN}/model_index.json"
LORA = f"{retired.INGREDIENTS_I7}/{retired.INGREDIENTS_FILE}"


def _size(place: str) -> int:
    return dict(retired.RETIRED_FILES)[place]


def _write(root: Path, place: str, size: int) -> Path:
    path = root / place
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * size)
    return path


@pytest.fixture
def no_listing(monkeypatch):  # noqa: ANN201
    """Every way to list a folder fails the test: the deletion must never list, glob or walk."""

    def refuse(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        raise AssertionError(f"a folder was listed: {args!r}")

    for owner, name in ((os, "scandir"), (os, "listdir"), (os, "walk"), (glob, "glob"), (glob, "iglob"),
                        (Path, "iterdir"), (Path, "glob"), (Path, "rglob"), (Path, "walk")):  # fmt: skip
        monkeypatch.setattr(owner, name, refuse)


@pytest.fixture
def small_lora(monkeypatch):  # noqa: ANN201
    """The Ingredients LoRA's size stood in by a small one (the real file is 1.2 GiB)."""
    table = tuple((place, 64 if place.endswith(retired.INGREDIENTS_FILE) else size)
                  for place, size in retired.RETIRED_FILES)  # fmt: skip
    monkeypatch.setattr(retired, "RETIRED_FILES", table)
    return 64


def test_a_retired_file_at_its_exact_place_and_size_is_deleted_and_its_emptied_folders_go(tmp_path, no_listing,
                                                                                          small_lora) -> None:  # fmt: skip
    models = tmp_path / "models"
    readme, index = _write(models, README, _size(README)), _write(models, INDEX, _size(INDEX))
    lora = _write(models, LORA, small_lora)
    done = retired.remove_retired(models)
    assert not readme.exists() and not index.exists() and not lora.exists()
    assert sorted(done.removed) == sorted([(README, _size(README)), (INDEX, _size(INDEX)), (LORA, small_lora)])
    assert done.kept == [] and done.freed == _size(README) + _size(INDEX) + small_lora
    assert set(done.folders_removed) == {retired.QWEN, retired.INGREDIENTS_I7}
    assert not (models / retired.QWEN).exists() and not (models / retired.INGREDIENTS_I7).exists()
    assert (models / "downloaded" / "image").is_dir() and (models / "overrides" / "lora").is_dir()  # never a shared one
    line = done.summary()
    assert line.startswith("Ingredients and the Qwen image-edit models were removed from the app: removed 3 retired")
    assert r".local\models\downloaded\image\qwen-image-edit-2511\README.md" in line and "(W37)" not in line


def test_a_file_of_another_size_is_kept_and_its_folder_stays(tmp_path, no_listing) -> None:
    models = tmp_path / "models"
    mine = _write(models, README, _size(README) + 1)  # the Owner's own file of that name: not the retired one
    done = retired.remove_retired(models)
    assert mine.read_bytes() == b"x" * (_size(README) + 1)
    assert done.removed == [] and done.kept == [(README, f"{_size(README) + 1} bytes, not the retired file's "
                                                         f"{_size(README)}")]  # fmt: skip
    assert done.folders_kept == [retired.QWEN] and done.folders_removed == []
    assert "kept .local\\models\\downloaded\\image\\qwen-image-edit-2511\\README.md (7180 bytes" in done.summary()


def test_nothing_there_is_nothing_to_do_and_says_nothing(tmp_path, no_listing) -> None:
    models = tmp_path / "models"
    done = retired.remove_retired(models)
    assert (done.removed, done.kept, done.folders_removed, done.folders_kept) == ([], [], [], [])
    assert done.summary() == "" and not models.exists()  # nothing was made either
    models.mkdir()
    assert retired.remove_retired(models).summary() == ""


def test_a_folder_with_anything_else_in_it_is_kept(tmp_path, no_listing, small_lora) -> None:
    models = tmp_path / "models"
    lora = _write(models, LORA, small_lora)
    manifest = _write(models, f"{retired.INGREDIENTS_I7}/manifest.toml", 20)  # the Owner's (unknown size): stays
    record = _write(models, f"{retired.QWEN}/.cache/huggingface/download/README.md.metadata", 90)  # a hub record
    _write(models, README, _size(README))
    done = retired.remove_retired(models)
    assert not lora.exists() and not (models / README).exists()
    assert manifest.exists() and record.exists()
    assert set(done.folders_kept) == {retired.QWEN, retired.INGREDIENTS_I7} and done.folders_removed == []
    assert "(not empty: something else is in them)" in done.summary()


def test_a_folder_on_the_way_that_is_a_junction_keeps_the_file(tmp_path, no_listing, monkeypatch) -> None:
    models = tmp_path / "models"
    readme = _write(models, README, _size(README))
    linked = models / "downloaded" / "image"
    real = Path.is_junction
    monkeypatch.setattr(Path, "is_junction", lambda self: self == linked or real(self))
    done = retired.remove_retired(models)
    assert readme.exists() and done.removed == []
    assert done.kept == [(README, "a folder on the way is a link or a junction")]
    assert (models / retired.QWEN).is_dir()  # nor is a folder behind it removed


def test_a_folder_in_the_place_of_a_file_is_kept(tmp_path, no_listing) -> None:
    models = tmp_path / "models"
    (models / README).mkdir(parents=True)
    done = retired.remove_retired(models)
    assert (models / README).is_dir() and done.kept == [(README, "not a plain file")]


def test_the_table_names_only_the_retired_models_places_and_none_of_the_kept_models() -> None:
    """Every place is one of the three Qwen downloads or the Ingredients LoRA; no file the app still downloads
    (``models.lock.json``) is in the table or under one of its folders; deepest folders first."""
    places = [place for place, _ in retired.RETIRED_FILES]
    assert len(places) == len(set(places)) == 41 and all(size > 0 for _, size in retired.RETIRED_FILES)
    assert all(p.startswith((retired.QWEN + "/", retired.INGREDIENTS + "/", retired.INGREDIENTS_I7 + "/")) for p in places)
    lock = json.loads((REPO / "models.lock.json").read_text(encoding="utf-8"))["bundles"]
    assert not {"qwen-image-edit-2511", "qwen-image-edit-2511-multiple-angles", "qwen-image-edit-2511-lightning",
                "ic-lora-ingredients"} & set(lock)  # fmt: skip
    kept = {f"downloaded/{e['target']}/{f['path']}" for e in lock.values() if "target" in e for f in e["files"]}
    assert not kept & set(places)
    assert not [k for k in kept if any(k.startswith(folder + "/") for folder in retired.RETIRED_FOLDERS)]
    for i, folder in enumerate(retired.RETIRED_FOLDERS):  # a parent never before one of its children
        assert not any(later.startswith(folder + "/") for later in retired.RETIRED_FOLDERS[i + 1:]), folder
    assert all(any(p.startswith(folder + "/") for p in places) or any(
        f.startswith(folder + "/") for f in retired.RETIRED_FOLDERS) for folder in retired.RETIRED_FOLDERS)  # fmt: skip


def test_the_start_removes_them_once_logs_one_line_and_settings_storage_shows_it(tmp_path, monkeypatch,
                                                                                 caplog) -> None:  # fmt: skip
    from i_am_the_director_now import __main__ as main_module
    from i_am_the_director_now.models import layout
    from i_am_the_director_now.settings import Settings

    settings = Settings(repo_root=tmp_path / "clone", port=8799)
    models = layout.models_root(settings)
    assert models == tmp_path / "clone" / ".local" / "models"
    _write(models, README, _size(README))
    monkeypatch.setattr(retired, "_last", [])
    with caplog.at_level(logging.INFO, logger=main_module.log.name):
        line = main_module.remove_retired_models(settings)
    assert line.startswith("Ingredients and the Qwen image-edit models were removed") and line in caplog.text
    assert retired.notices() == [line]
    assert main_module.remove_retired_models(settings) == "" and retired.notices() == [line]  # the next start: quiet

    def broken(root):  # noqa: ANN001, ANN202
        raise PermissionError("denied")

    monkeypatch.setattr(retired, "remove_retired", broken)
    with caplog.at_level(logging.INFO, logger=main_module.log.name):
        assert main_module.remove_retired_models(settings) == ""  # a failure never stops the launch
    assert "the retired model files were not checked: PermissionError" in caplog.text


def test_settings_storage_lists_what_the_start_removed(tmp_path, monkeypatch) -> None:
    from fastapi.testclient import TestClient

    from .test_api import BASE, Rig

    monkeypatch.setattr(retired, "_last", [])
    rig = Rig(tmp_path / "app")
    with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE) as c:
        assert c.get("/api/settings/storage").json()["notices"] == []
        retired.remember("Ingredients and the Qwen image-edit models were removed from the app: removed 1 file.")
        retired.remember("Ingredients and the Qwen image-edit models were removed from the app: removed 1 file.")
        assert c.get("/api/settings/storage").json()["notices"] == [
            "Ingredients and the Qwen image-edit models were removed from the app: removed 1 file."]


def test_the_test_suite_never_deletes_outside_its_scratch_folder() -> None:
    """``tests/conftest.py`` guards :func:`retired.remove_retired`: a root outside pytest's scratch folder (as the
    clone's real ``.local\\models``) is refused before anything is looked at."""
    with pytest.raises(AssertionError, match="outside the test's scratch folder"):
        retired.remove_retired(REPO / ".local" / "models")
