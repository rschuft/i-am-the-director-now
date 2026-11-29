"""Post-S13 W37, W37b: the retired models removed at the app's start, with their records, at exact places only.

The Owner, 2026-11-29: "Remove ingredients and the reference sheet maker, if Qwen image-edit isn't used any more that
can also be removed". ``models/retired.py`` knows each retired download's folder and every file of its repository at
the pinned revision with its size, the Hugging Face library's records beside them, I7's ``manifest.toml``, and the
retired bundles' ``bundles.json`` and ``model-hashes.json`` entries. A start deletes each only when it is exactly that,
then the emptied folders by a plain ``rmdir``; anything else is kept and named. Nothing is listed. Every models folder
here is a scratch folder under ``tmp_path`` with small fake files (a large file's size is stood in where needed).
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
QWEN, ANGLES, LIGHTNING = retired.QWEN, retired.QWEN_ANGLES, retired.QWEN_LIGHTNING
README = f"{QWEN}/README.md"  # small retired files: their real sizes are cheap to write
INDEX = f"{QWEN}/model_index.json"
SCHEDULER = f"{QWEN}/scheduler/scheduler_config.json"
GITATTRIBUTES = f"{QWEN}/.gitattributes"  # a repository file the lock never listed
WORKFLOW = f"{ANGLES}/comfyui-workflow-multiple-angles.json"
LORA = f"{retired.INGREDIENTS}/{retired.INGREDIENTS_FILE}"
LORA_I7 = f"{retired.INGREDIENTS_I7}/{retired.INGREDIENTS_FILE}"
SMALL_LORA = 64
I7_MANIFEST = 'kind = "reference-sheet"\nbase_model = "Lightricks/LTX-2.5"\nstrength = 1.0\n'
COMMIT = "6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9"


def _size(place: str) -> int:
    return dict(retired.RETIRED_FILES)[place]


def _write(root: Path, place: str, size: int | None = None, data: bytes | None = None) -> Path:
    path = root / place
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data if data is not None else b"x" * (size or 0))
    return path


def _hub_records(root: Path, folder: str, name: str) -> tuple[Path, Path]:
    """What huggingface_hub 1.33.0 leaves for one file downloaded into ``folder`` (``_local_folder.py``)."""
    meta = _write(root, f"{folder}/.cache/huggingface/download/{name}.metadata",
                  data=f"{COMMIT}\n\"etag-of-{name}\"\n1763900000.123\n".encode())  # fmt: skip
    lock = _write(root, f"{folder}/.cache/huggingface/download/{name}.lock", data=b"")
    _write(root, f"{folder}/.cache/huggingface/.gitignore", data=b"*")
    _write(root, f"{folder}/.cache/huggingface/CACHEDIR.TAG", data=retired.HUB_CACHEDIR_TAG[1])
    return meta, lock


@pytest.fixture
def no_listing(monkeypatch):  # noqa: ANN201
    """Every way to list a folder fails the test: the cleanup must never list, glob or walk."""

    def refuse(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        raise AssertionError(f"a folder was listed: {args!r}")

    for owner, name in ((os, "scandir"), (os, "listdir"), (os, "walk"), (glob, "glob"), (glob, "iglob"),
                        (Path, "iterdir"), (Path, "glob"), (Path, "rglob"), (Path, "walk")):  # fmt: skip
        monkeypatch.setattr(owner, name, refuse)


@pytest.fixture
def small_lora(monkeypatch):  # noqa: ANN201
    """The Ingredients LoRA's size stood in by a small one (the real file is 1.2 GiB)."""
    small = lambda files: tuple((n, SMALL_LORA if n == retired.INGREDIENTS_FILE else s) for n, s in files)  # noqa: E731
    repos = tuple((folder, small(files)) for folder, files in retired.RETIRED_REPOS)
    monkeypatch.setattr(retired, "RETIRED_REPOS", repos)
    monkeypatch.setattr(retired, "RETIRED_FILES", tuple((f"{f}/{n}", s) for f, files in repos for n, s in files))
    return SMALL_LORA


# --- files and folders ------------------------------------------------------------------------------------------


def test_a_retired_file_at_its_exact_place_and_size_is_deleted_and_its_emptied_folders_go(tmp_path, no_listing,
                                                                                          small_lora) -> None:  # fmt: skip
    models = tmp_path / "models"
    files = [_write(models, p, _size(p) if p != LORA_I7 else small_lora)
             for p in (README, INDEX, SCHEDULER, GITATTRIBUTES, WORKFLOW, LORA_I7)]  # fmt: skip
    done = retired.remove_retired(models)
    assert not any(f.exists() for f in files) and done.kept == [] and done.records == []
    assert sorted(p for p, _ in done.removed) == sorted([README, INDEX, SCHEDULER, GITATTRIBUTES, WORKFLOW, LORA_I7])
    assert {f"{QWEN}/scheduler", ANGLES, f"{QWEN}/lora", QWEN, retired.INGREDIENTS_I7} <= set(done.folders_removed)
    assert done.folders_kept == []
    assert not (models / QWEN).exists() and not (models / retired.INGREDIENTS_I7).exists()
    assert (models / "downloaded" / "image").is_dir() and (models / "overrides" / "lora").is_dir()  # never shared ones
    line = done.summary()
    assert line.startswith("Ingredients and the Qwen image-edit models were removed from the app: removed 6 retired")
    assert r".local\models\downloaded\image\qwen-image-edit-2511, " in line and "(W37" not in line


def test_a_file_of_another_size_is_kept_and_named_and_its_folder_stays(tmp_path, no_listing) -> None:
    models = tmp_path / "models"
    mine = _write(models, README, _size(README) + 1)  # the Owner's own file of that name: not the retired one
    meta, _ = _hub_records(models, QWEN, "README.md")
    done = retired.remove_retired(models)
    assert mine.read_bytes() == b"x" * (_size(README) + 1) and meta.exists()  # its record stays with it
    assert done.removed == [] and (README, f"{_size(README) + 1} bytes, not the retired file's {_size(README)}") in done.kept
    assert done.folders_kept == [QWEN]  # only the outermost kept folder is named
    assert "kept .local\\models\\downloaded\\image\\qwen-image-edit-2511\\README.md (7180 bytes" in done.summary()


def test_nothing_there_is_nothing_to_do_and_says_nothing(tmp_path, no_listing) -> None:
    models = tmp_path / "models"
    done = retired.remove_retired(models)
    assert (done.removed, done.records, done.kept, done.folders_removed, done.folders_kept) == ([], [], [], [], [])
    assert done.summary() == "" and not models.exists()  # nothing was made either
    models.mkdir()
    assert retired.remove_retired(models).summary() == ""


def test_a_folder_with_something_the_app_does_not_know_is_kept_and_named(tmp_path, no_listing, small_lora) -> None:
    models = tmp_path / "models"
    _write(models, LORA, small_lora)
    mine = _write(models, f"{retired.INGREDIENTS}/my-notes.txt", 20)
    _write(models, README, _size(README))
    done = retired.remove_retired(models)
    assert not (models / LORA).exists() and not (models / QWEN).exists() and mine.exists()
    assert done.folders_kept == [retired.INGREDIENTS]
    assert "kept the folder(s) .local\\models\\downloaded\\video\\ltx-2.5\\lora\\ic-lora-ingredients (not empty: " \
           "something the app does not know is in them)" in done.summary()  # fmt: skip


def test_a_folder_on_the_way_that_is_a_junction_keeps_the_file(tmp_path, no_listing, monkeypatch) -> None:
    models = tmp_path / "models"
    readme = _write(models, README, _size(README))
    linked = models / "downloaded" / "image"
    real = Path.is_junction
    monkeypatch.setattr(Path, "is_junction", lambda self: self == linked or real(self))
    done = retired.remove_retired(models)
    assert readme.exists() and done.removed == []
    assert done.kept == [(README, "a folder on the way is a link or a junction")]
    assert (models / QWEN).is_dir()  # nor is a folder behind it removed


def test_a_folder_in_the_place_of_a_file_is_kept(tmp_path, no_listing) -> None:
    models = tmp_path / "models"
    (models / README).mkdir(parents=True)
    done = retired.remove_retired(models)
    assert (models / README).is_dir() and done.kept == [(README, "not a plain file")]


# --- the records: the Hugging Face library's, I7's manifest -----------------------------------------------------


def test_the_hub_records_go_with_their_files_and_the_record_folders_go_too(tmp_path, no_listing) -> None:
    """huggingface_hub 1.33.0 (``_local_folder.py``): per file ``.cache/huggingface/download/<file>.metadata`` and
    ``.lock``; per folder ``.gitignore``, ``CACHEDIR.TAG`` and ``.gitignore.lock`` under ``.cache/huggingface``."""
    models = tmp_path / "models"
    for place in (README, SCHEDULER):
        _write(models, place, _size(place))
    _hub_records(models, QWEN, "README.md")
    _hub_records(models, QWEN, "scheduler/scheduler_config.json")
    _write(models, f"{QWEN}/.cache/huggingface/.gitignore.lock", data=b"")
    (models / QWEN / ".cache" / "staging").mkdir(parents=True)  # an emptied staging folder of the app's downloader
    for name in ("README.md", "qwen-image-edit-2511-multiple-angles-lora.safetensors"):  # files already gone
        _hub_records(models, ANGLES, name)
    done = retired.remove_retired(models)
    assert not (models / QWEN).exists(), done
    assert done.kept == [] and done.folders_kept == []
    assert set(done.records) >= {f"{QWEN}/.cache/huggingface/download/README.md.metadata",
                                 f"{QWEN}/.cache/huggingface/download/README.md.lock",
                                 f"{QWEN}/.cache/huggingface/download/scheduler/scheduler_config.json.metadata",
                                 f"{QWEN}/.cache/huggingface/.gitignore", f"{QWEN}/.cache/huggingface/CACHEDIR.TAG",
                                 f"{QWEN}/.cache/huggingface/.gitignore.lock",
                                 f"{ANGLES}/.cache/huggingface/download/README.md.metadata"}  # fmt: skip
    assert len(done.records) == 2 * 4 + 3 + 2  # 4 files' metadata + lock, Qwen's 3 folder records, the angles' 2
    assert {f"{QWEN}/.cache/huggingface/download/scheduler", f"{QWEN}/.cache/staging", f"{QWEN}/.cache"} \
        <= set(done.folders_removed)  # fmt: skip
    assert "removed 13 download record(s) of them" in done.summary()


def test_a_record_that_is_not_the_librarys_is_kept_and_named(tmp_path, no_listing) -> None:
    models = tmp_path / "models"
    meta = _write(models, f"{QWEN}/.cache/huggingface/download/README.md.metadata", data=b"my own notes\n")
    lock = _write(models, f"{QWEN}/.cache/huggingface/download/README.md.lock", data=b"busy")
    tag = _write(models, f"{QWEN}/.cache/huggingface/CACHEDIR.TAG", data=b"Signature: something else\n")
    done = retired.remove_retired(models)
    assert meta.exists() and lock.exists() and tag.exists() and done.records == []
    why = "not the record the app knows by that name"
    assert {(p, w) for p, w in done.kept} == {(f"{QWEN}/.cache/huggingface/download/README.md.metadata", why),
                                              (f"{QWEN}/.cache/huggingface/download/README.md.lock", why),
                                              (f"{QWEN}/.cache/huggingface/CACHEDIR.TAG", why)}  # fmt: skip
    assert done.folders_kept == [QWEN]


def test_i7s_manifest_goes_and_another_manifest_is_kept_and_named(tmp_path, no_listing, small_lora) -> None:
    models = tmp_path / "models"
    _write(models, LORA, small_lora)
    _write(models, f"{retired.INGREDIENTS}/manifest.toml", data=I7_MANIFEST.encode())
    _write(models, LORA_I7, small_lora)
    mine = _write(models, f"{retired.INGREDIENTS_I7}/manifest.toml", data=b'kind = "identity"\nstrength = 0.7\n')
    done = retired.remove_retired(models)
    assert not (models / retired.INGREDIENTS).exists()  # the file, I7's manifest and the folder: nothing left
    assert f"{retired.INGREDIENTS}/manifest.toml" in done.records
    assert mine.exists() and (f"{retired.INGREDIENTS_I7}/manifest.toml", "not the record the app knows by that name") \
        in done.kept and done.folders_kept == [retired.INGREDIENTS_I7]  # fmt: skip
    assert retired.is_retired_manifest(I7_MANIFEST.encode())
    assert not retired.is_retired_manifest(b'kind = "reference-sheet"\nmy_key = 1\n')  # not only the manifest's keys
    assert not retired.is_retired_manifest(b"kind = reference-sheet")  # not TOML


def test_a_later_start_finishes_what_an_earlier_one_left_and_then_says_nothing(tmp_path, no_listing,
                                                                              small_lora) -> None:  # fmt: skip
    """W37's first version removed the model files but kept the folders holding the hub records and I7's manifest:
    the next start removes those; the one after has nothing to say."""
    models = tmp_path / "models"
    for name in ("README.md", "model_index.json"):
        _hub_records(models, QWEN, name)
    _hub_records(models, retired.INGREDIENTS, retired.INGREDIENTS_FILE)
    _write(models, f"{retired.INGREDIENTS}/manifest.toml", data=I7_MANIFEST.encode())
    for folder in (f"{QWEN}/processor", f"{QWEN}/transformer", ANGLES):
        (models / folder).mkdir(parents=True, exist_ok=True)  # emptied by the earlier start, kept beside the records
    second = retired.remove_retired(models)
    assert second.removed == [] and len(second.records) == 3 * 2 + 2 * 2 + 1 and second.kept == []  # + I7's manifest
    assert not (models / QWEN).exists() and not (models / retired.INGREDIENTS).exists()
    assert second.summary().startswith("Ingredients and the Qwen image-edit models were removed from the app: removed "
                                       "11 download record(s) of them; removed ")  # fmt: skip
    third = retired.remove_retired(models)
    assert third.summary() == ""


# --- outside the folders: bundles.json and model-hashes.json ------------------------------------------------------


def _bundle_entry(root: Path, name: str, files: list[tuple[str, str, int]]) -> dict:
    return {"bundle_id": f"{name}@0", "label": name, "repository": "x/y", "revision": COMMIT, "root": str(root),
            "files_digest": "0", "verified_at": "2026-11-23T10:00:00+00:00",
            "files": [{"path": p, "local_path": str(local), "bytes": n, "sha256": "0" * 64} for p, local, n in files]}  # fmt: skip


def test_the_retired_bundles_leave_bundles_json_through_its_writer_and_a_recorded_place_is_cleaned(tmp_path,
                                                                                                    no_listing) -> None:  # fmt: skip
    from i_am_the_director_now.models.manifest import read_bundle_manifest, write_bundle_manifest
    from i_am_the_director_now.models.overrides import HashCache

    models = tmp_path / "models"
    manifest_file, hashes_file = models / "bundles.json", tmp_path / "cache" / "model-hashes.json"
    old_place = _write(models, "image/qwen-image-edit-2511/README.md", _size(README))  # U5's old folder, as recorded
    canonical = _write(models, INDEX, _size(INDEX))
    outside = _write(tmp_path / "elsewhere", "README.md", _size(README))
    kept_entry = _bundle_entry(models / "downloaded" / "image" / "flux2-klein-4b", "flux2-klein-4b", [])
    write_bundle_manifest(manifest_file, {
        "flux2-klein-4b": kept_entry,
        "qwen-image-edit-2511": _bundle_entry(models, "qwen-image-edit-2511", [
            ("README.md", old_place, _size(README)), ("model_index.json", canonical, _size(INDEX))]),
        "ic-lora-ingredients": _bundle_entry(models, "ic-lora-ingredients", [
            (retired.INGREDIENTS_FILE, outside, 1308787472)]),
    })  # fmt: skip
    cache = HashCache(hashes_file)
    for path in (canonical, old_place, outside):
        cache.sha256(path)
    cache.save()
    done, elsewhere = retired.forget_records(models, manifest_file, hashes_file)
    assert read_bundle_manifest(manifest_file) == {"flux2-klein-4b": kept_entry}  # every other entry as it was
    assert done == ["bundles.json entry qwen-image-edit-2511", "bundles.json entry ic-lora-ingredients",
                    "2 model-hashes.json entries"]  # fmt: skip
    assert elsewhere == [("image/qwen-image-edit-2511/README.md", _size(README)), (INDEX, _size(INDEX))]  # inside only
    entries = json.loads(hashes_file.read_text(encoding="utf-8"))["files"]
    assert list(entries) == [os.path.normcase(os.path.realpath(outside))]  # not a retired place: kept
    removal = retired.remove_retired(models, elsewhere)
    assert not old_place.exists() and not canonical.exists() and outside.exists()
    assert ("image/qwen-image-edit-2511/README.md", _size(README)) in removal.removed
    assert retired.forget_records(models, manifest_file, hashes_file) == ([], [])  # once


def test_an_absent_or_unreadable_bundles_json_is_left_as_it_is(tmp_path, no_listing) -> None:
    models = tmp_path / "models"
    assert retired.forget_records(models, models / "bundles.json", tmp_path / "hashes.json") == ([], [])
    (models).mkdir()
    (models / "bundles.json").write_text("{not json", encoding="utf-8")
    assert retired.forget_records(models, models / "bundles.json", tmp_path / "hashes.json") == ([], [])
    assert (models / "bundles.json").read_text(encoding="utf-8") == "{not json"


# --- the tables ------------------------------------------------------------------------------------------------


def test_the_tables_name_only_the_retired_repositories_and_none_of_the_kept_models() -> None:
    """Every place is a file of one of the four repositories at its pinned revision; the lock's files at e756056 are
    among them; no file the app still downloads (``models.lock.json``) is in the table or under one of its folders;
    deepest folders first, never a shared one."""
    places = [place for place, _ in retired.RETIRED_FILES]
    assert len(places) == len(set(places)) == 132 and all(size > 0 for _, size in retired.RETIRED_FILES)
    assert len(retired.LOCKED) == 40 and retired.LOCKED <= set(places)
    tops = [folder for folder, _ in retired.RETIRED_REPOS]
    assert all(any(p.startswith(t + "/") for t in tops) for p in places)
    lock = json.loads((REPO / "models.lock.json").read_text(encoding="utf-8"))["bundles"]
    assert not set(retired.RETIRED_BUNDLES) & set(lock)
    kept = {f"downloaded/{e['target']}/{f['path']}" for e in lock.values() if "target" in e for f in e["files"]}
    assert not kept & set(places)
    assert not [k for k in kept if any(k.startswith(folder + "/") for folder in retired.RETIRED_FOLDERS)]
    for i, folder in enumerate(retired.RETIRED_FOLDERS):  # a parent never before one of its children
        assert not any(later.startswith(folder + "/") for later in retired.RETIRED_FOLDERS[i + 1:]), folder
    shared = {"downloaded", "downloaded/image", "downloaded/video", "downloaded/video/ltx-2.5",
              "downloaded/video/ltx-2.5/lora", "overrides", "overrides/lora"}  # fmt: skip
    assert not shared & set(retired.RETIRED_FOLDERS)


# --- the start and Settings > Storage ------------------------------------------------------------------------------


def test_the_start_removes_them_once_logs_one_line_and_settings_storage_shows_it(tmp_path, monkeypatch,
                                                                                 caplog) -> None:  # fmt: skip
    from i_am_the_director_now import __main__ as main_module
    from i_am_the_director_now.models import layout
    from i_am_the_director_now.models.manifest import read_bundle_manifest, write_bundle_manifest
    from i_am_the_director_now.settings import Settings

    settings = Settings(repo_root=tmp_path / "clone", port=8799)
    models = layout.models_root(settings)
    assert models == tmp_path / "clone" / ".local" / "models"
    _write(models, README, _size(README))
    _hub_records(models, QWEN, "README.md")
    write_bundle_manifest(settings.bundle_manifest_file, {"qwen-image-edit-2511": _bundle_entry(models, "q", [])})
    monkeypatch.setattr(retired, "_last", [])
    with caplog.at_level(logging.INFO, logger=main_module.log.name):
        line = main_module.remove_retired_models(settings)
    assert line.startswith("Ingredients and the Qwen image-edit models were removed") and line in caplog.text
    assert "removed 5 download record(s) of them" in line  # its .metadata and .lock, .gitignore, CACHEDIR.TAG, bundles.json
    assert not (models / QWEN).exists() and read_bundle_manifest(settings.bundle_manifest_file) == {}
    assert retired.notices() == [line]
    assert main_module.remove_retired_models(settings) == "" and retired.notices() == [line]  # the next start: quiet

    def broken(*args):  # noqa: ANN002, ANN202
        raise PermissionError("denied")

    monkeypatch.setattr(retired, "forget_records", broken)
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


def test_the_test_suite_never_cleans_up_outside_its_scratch_folder(tmp_path) -> None:
    """``tests/conftest.py`` guards :func:`retired.remove_retired` and :func:`retired.forget_records`: a place outside
    pytest's scratch folder (as the clone's real ``.local\\models``) is refused before anything is looked at."""
    real = REPO / ".local" / "models"
    with pytest.raises(AssertionError, match="outside the test's scratch folder"):
        retired.remove_retired(real)
    with pytest.raises(AssertionError, match="outside the test's scratch folder"):
        retired.forget_records(tmp_path, real / "bundles.json", tmp_path / "hashes.json")
