"""No name that a request sends, or that is read from a file, chooses a path outside the folder it is meant for.

The functions that make these paths, and the real routes over a raw HTTP connection, so that each address reaches the
server as it is written here. The files are made up. A recorder notes every path that this process gives the file
system: a refused one is never opened, listed or stat-ed. No GPU."""

from __future__ import annotations

import builtins
import http.client
import io
import json
import ntpath
import os
import socket
import threading
from contextlib import contextmanager
from pathlib import Path

import pytest
import uvicorn

from i_am_the_director_now.cast import lora_references as lr
from i_am_the_director_now.media import keyframes as kf
from i_am_the_director_now.models.lora import collect_loras
from i_am_the_director_now.server.api import create_app
from i_am_the_director_now.server.media_library import MediaLibrary
from i_am_the_director_now.settings import Settings
from i_am_the_director_now.training import backgrounds, export

from .test_api import TIMEOUT
from .test_lora_references import RefRig, _row
from .test_training import JobRig
from .training_fakes import lora_tensors, write_safetensors

MARKER = b"made-up marker outside the folder"
ACTOR = "actor_00000000000000aa"

# Names that are not one plain entry of a folder, as code gets them once the address is decoded.
REFUSED = ["", ".", "..", "../outside", "..\\outside", "a/../../outside", "a\\..\\..\\outside", "\\outside", "/outside",
           "C:\\outside", "C:outside", "C:/outside", "\\\\.\\pipe\\outside", "\\\\?\\C:\\outside", "wren-3f9a:stream",
           "wren-3f9a::$DATA", "wren-3f9a\n", "\nwren-3f9a", "wren\x00-3f9a", "wren-3f9a\x00", "wren\x1f", "wren\x7f",
           "wren\x85", "wren-3f9a.", "wren-3f9a..", "wren-3f9a ", "wren-3f9a. ", "CON", "con", "NUL", "nul.txt", "Aux",
           "PRN.tar.gz", "COM1", "com9.png", "LPT1", "lpt3.mp4", "CONIN$", "conout$", "COM\u00b9", "aux .png",
           "wren*", "wren?", 'wr"en', "<wren>", "wr|en"]  # fmt: skip
# The same ideas as a client writes them in an address: each one is decoded once by the server.
ADDRESSES = ["..", "%2e%2e", "%2E%2E", "..%5Coutside", "%2e%2e%5coutside", "%2e%2e%5C%2e%2e%5Coutside",
             "%2e%2e%2Foutside", "..%2Foutside", "%2Foutside", "%5Coutside", "%252e%252e%255coutside",
             "%252e%252e%252foutside", "C%3A%5Coutside", "C%3Aoutside", "C%3A%2Foutside", "wren-3f9a%3Astream",
             "wren-3f9a%3A%3A%24DATA", "wren-3f9a%0A", "%0Awren-3f9a", "wren-3f9a%00", "wren%00-3f9a", "wren-3f9a%1F",
             "wren-3f9a.", "wren-3f9a%2E", "wren-3f9a%20", "wren-3f9a.%20", "CON", "nul", "NUL.txt", "com1", "LPT1.png",
             "aux%20.png", "CONIN%24"]  # fmt: skip
# Every kind of id the app gives a LoRA it trains: from an actor's name (also one spelled like a device's), and the
# earlier ``<actor id>-<n>``; and other folder names that were always LoRA ids.
KEPT = ["wren-3f9a", "con-3f9a", "nul-0000", "com1-ffff", "actor-0b2e", f"{'x' * 40}-aaaa", f"{ACTOR}-1",
        f"{ACTOR}-27", "Ash v1.0", "a", "0", "a" * 64, "retired-3f9a", "console", "com10", "x..y", "wren -3f9a"]  # fmt: skip


@contextmanager
def recorded(monkeypatch: pytest.MonkeyPatch):
    """Every path that this process gives the file system while the block runs (as text)."""
    seen: list[str] = []

    def noting(call):
        def wrapped(path=".", *args, **kwargs):
            if isinstance(path, (str, bytes, os.PathLike)):
                seen.append(os.fsdecode(path))
            return call(path, *args, **kwargs)

        return wrapped

    with monkeypatch.context() as patch:
        for module, names in ((os, ("stat", "lstat", "open", "scandir", "listdir", "readlink", "rename", "replace",
                                    "unlink", "rmdir", "mkdir")),
                              (ntpath, ("realpath", "isfile", "isdir", "exists", "lexists", "islink", "isjunction")),
                              (io, ("open",)), (builtins, ("open",))):  # fmt: skip
            for name in names:
                if hasattr(module, name):
                    patch.setattr(module, name, noting(getattr(module, name)))
        yield seen


def _outside(seen: list[str], *folders: Path) -> list[str]:
    """The recorded paths that name something called "outside" where ``folders``, those a name chooses in, are not, or
    something in them by an unusual name."""
    wrong = []
    for path in seen:
        below = [path[len(str(f)) + 1:] for f in folders if path.startswith(str(f) + os.sep)]
        within = any(os.path.abspath(path).startswith(str(f) + os.sep) for f in folders)
        if any(map(_unusual, below)) or "outside" in path.lower() and not within:
            wrong.append(path)
    return wrong


def _unusual(rest: str) -> bool:
    """Whether ``rest``, below a folder a request chooses in, is not made of the plain names the tests keep there."""
    return any(part in ("", ".", "..") or part[-1] in ". " or any(c in ':*?"<>|' or ord(c) < 32 for c in part)
               or part.split(".")[0].rstrip().upper() in ("CON", "NUL", "AUX", "PRN", "COM1", "LPT1", "CONIN$")
               for part in rest.split(os.sep))  # fmt: skip


def _result(training: Path, lora_id: str, data: bytes = b"a made-up clip", name: str = "step-00000.mp4") -> Path:
    source = training.parent / "clip.bin"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_bytes(data)
    return export.install_result(training, lora_id, {"schema": export.RESULT_SCHEMA, "actor_id": ACTOR,
                                                     "samples": [{"step": 0, "file": name}]}, [(source, name)])  # fmt: skip


def _planted(folder: Path, name: str = "step-00000.mp4") -> Path:
    """A folder that has all a result needs, where none may be read."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "result.json").write_text(json.dumps({"schema": export.RESULT_SCHEMA, "actor_id": ACTOR,
                                                    "samples": [{"step": 0, "file": name}]}), encoding="utf-8")  # fmt: skip
    (folder / name).write_bytes(MARKER)
    return folder


# --- the names -------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", [*REFUSED, None, 3, b"wren"])
def test_a_name_that_is_not_one_plain_entry_makes_no_path(tmp_path, name) -> None:
    from i_am_the_director_now import safe_paths

    assert safe_paths.plain_name(name) is False
    assert safe_paths.inside(tmp_path, name) is None and safe_paths.inside(tmp_path, "kept", name) is None
    assert safe_paths.inside(tmp_path) is None


@pytest.mark.parametrize("name", [*KEPT, "image.png", "Ünïcode name", ".staging", "a" * 200, "~0123"])
def test_every_plain_name_makes_the_path_it_says(tmp_path, name) -> None:
    from i_am_the_director_now import safe_paths

    assert safe_paths.inside(tmp_path, name) == tmp_path / name
    assert safe_paths.inside(tmp_path, "kept", name) == tmp_path / "kept" / name


def test_a_folder_whose_name_only_starts_the_same_is_outside(tmp_path) -> None:
    from i_am_the_director_now import safe_paths

    assert safe_paths.contained(tmp_path / "results", tmp_path / "results" / "a") == tmp_path / "results" / "a"
    for path in (tmp_path / "results", tmp_path / "results-other" / "a", tmp_path / "results" / ".." / "a", "NUL",
                 tmp_path):  # fmt: skip
        assert safe_paths.contained(tmp_path / "results", path) is None
    # A drive's own folder already ends with its separator.
    assert safe_paths.contained(tmp_path.anchor, tmp_path) == tmp_path


# --- a LoRA's id -----------------------------------------------------------------------------------------------


def test_one_rule_takes_every_id_the_app_makes_and_every_lora_it_finds(tmp_path) -> None:
    from i_am_the_director_now.domain.references import is_lora_id

    names = ["Wren", "CON", "nul", "Com1", "Zo\u00eb O'Hara", "\u674e", "..", "a/b\\c", "x" * 200, "  ", "Ash: v1.0."]
    made = [export.new_lora_id(tmp_path / "trained", n) for n in names]
    made += [export.lora_id_for(ACTOR, n) for n in (1, 27)]
    for lora_id in (*made, *KEPT):
        assert is_lora_id(lora_id), lora_id
        folder = _result(tmp_path / "training", lora_id)
        assert folder.name == lora_id and export.read_result(tmp_path / "training", lora_id) is not None
        assert export.result_file(tmp_path / "training", lora_id, "step-00000.mp4") == folder / "step-00000.mp4"
    assert not any(is_lora_id(x) for x in ("", "a" * 65, "wren\n", ".wren", "a/b", "a\\b", "a:b", "\u674e", None, 3))


@pytest.mark.parametrize("name", ["plain", "Ash v1.0", "ends with a dot.", "ends with a space ", "aux.v2"])
def test_a_users_lora_keeps_its_id_whatever_its_file_is_called(tmp_path, name) -> None:
    """Discovery reads the file's real name: an id that cannot name a folder is still that LoRA's id."""
    folder = tmp_path / "lora"
    folder.mkdir()
    try:
        write_safetensors(folder / f"{name}.safetensors", lora_tensors())
    except OSError:
        pytest.skip("this version of Windows keeps this name for a device")
    (found,) = collect_loras(folder, dict, lambda path: "0" * 64)
    assert found.reason is None or "the file name" not in found.reason


# --- a training's result ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("bad", REFUSED)
def test_no_lora_id_chooses_a_result_outside_its_folder(tmp_path, monkeypatch, bad) -> None:
    training = tmp_path / "training"
    results = _result(training, "wren-3f9a").parent
    _planted(training / "outside")
    _planted(tmp_path / "outside")
    with recorded(monkeypatch) as seen:
        assert export.read_result(training, bad) is None
        assert export.result_file(training, bad, "step-00000.mp4") is None
        assert export.result_file(training, "wren-3f9a", bad) is None
        export.withdraw(tmp_path / "trained", training, bad)
        with pytest.raises(export.ExportError):
            export.install_result(training, bad, {"schema": export.RESULT_SCHEMA}, [])
        with pytest.raises(export.ExportError):
            export.install(tmp_path / "trained", ACTOR, bad, tmp_path / "none", {})
    assert _outside(seen, results, training / export.STAGING) == []
    assert (training / "outside" / "step-00000.mp4").read_bytes() == MARKER
    assert export.read_result(training, "wren-3f9a") is not None  # withdrawing another name left it alone


@pytest.mark.parametrize("name", ["result.json", "step-00000.mp4\n", "step-00000.mp4.", "step-00000.mp4 ",
                                  "step-00000.mp4:stream", "step-\u0660\u0660\u0660\u0660\u0660.mp4"])  # fmt: skip
def test_only_a_samples_exact_name_is_a_results_file(tmp_path, monkeypatch, name) -> None:
    folder = _result(tmp_path / "training", "wren-3f9a")
    data = json.loads((folder / "result.json").read_text("utf-8"))
    data["samples"].append({"step": 1, "file": name})  # even when the record names it
    (folder / "result.json").write_text(json.dumps(data), encoding="utf-8")
    with recorded(monkeypatch) as seen:
        assert export.result_file(tmp_path / "training", "wren-3f9a", name) is None
    assert not any(p.endswith(name) for p in seen if name != "result.json")


# --- a recorded deletion ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("entry", ["..\\outside", "../outside", "a\\..\\..\\outside", "{root}\\outside", "\\outside",
                                   "retired/..\\..\\outside", "retired", ".staging", "Retired", "", ".", "..",
                                   "retired/", "retired/..", ".staging/kept", ".staging/.deleting-00000000", "a/b",
                                   "kept.", "kept ", "/outside"])  # fmt: skip
def test_a_recorded_deletion_never_removes_anything_but_a_loras_folder(tmp_path, entry) -> None:
    trained, training = tmp_path / "trained", tmp_path / "training"
    kept = [trained / "kept", trained / "retired" / "older", trained / ".staging" / "kept", tmp_path / "outside",
            trained / "a" / "b", training / "results" / "wren-3f9a"]  # fmt: skip
    for folder in kept:
        folder.mkdir(parents=True)
        (folder / "file").write_bytes(MARKER)
    record = trained / ".staging" / "pending-delete.json"
    record.write_text(json.dumps({"pending": [entry.format(root=tmp_path)]}), encoding="utf-8")
    assert export.pending_deletes(trained) == []
    assert export.finish_deletes(trained, training) == ([], [])
    assert all((folder / "file").read_bytes() == MARKER for folder in kept)


def test_every_deletion_the_app_records_is_still_finished(tmp_path) -> None:
    trained, training = tmp_path / "trained", tmp_path / "training"
    folders = [trained / "wren-3f9a", trained / "Ash v1.0", trained / "retired" / "wren-77c1",
               trained / ".staging" / "ash-2222.deleting-0123abcd"]  # fmt: skip
    for folder in folders:
        folder.mkdir(parents=True)
        (folder / "file").write_bytes(b"x")
    for lora_id in ("wren-3f9a", "ash-2222"):
        _result(training, lora_id)
    removed, pending = export.delete_loras(trained, training, folders)
    assert sorted(removed) == ["Ash v1.0", "ash-2222", "wren-3f9a", "wren-77c1"] and pending == []
    assert not any(f.exists() for f in folders) and list((training / "results").iterdir()) == []


# --- a LoRA's reference image -------------------------------------------------------------------------------------


def _saved(store: lr.LoraStore, tmp_path: Path, lora_id: str) -> dict:
    row = _row(tmp_path, "photo_0000000000000001")
    store.save_reference(lora_id, row, tmp_path / "cast" / row["actor_id"], "face", lr.ORIGIN_CHOSEN)
    return row


@pytest.mark.parametrize("lora_id", [*KEPT, "ends with a dot.", "dots..", "ends with a space ", "dot and space. ",
                                     "aux.v2", "CON", "nul", "com1.v2"])  # fmt: skip
def test_every_lora_keeps_its_own_reference_image_whatever_its_id(tmp_path, lora_id) -> None:
    store = lr.LoraStore(tmp_path / "trained", tmp_path / "training")
    other = lora_id.rstrip(". ")  # what Windows would call a folder with this id
    other = other if other != lora_id else "other"
    _saved(store, tmp_path, other)
    _saved(store, tmp_path, lora_id)
    for each in (lora_id, other):
        found = store.get(each)
        assert found is not None and found["lora_id"] == each
        assert store.file(each, lr.PHOTO_FILE).read_bytes() == found["photo_path"].read_bytes()
        assert store.folder(each).parent == store.other and store.folder(each).is_dir()
    assert store.folder(lora_id) != store.folder(other)
    assert [p.name for p in (store.other / ".staging").iterdir()] == []


@pytest.mark.parametrize(("lora_id", "folder"), [("ash v2.", "ash v2"), ("aux.v2", "aux.v2")])
def test_a_reference_image_saved_before_under_an_unusual_name_is_still_found(tmp_path, lora_id, folder) -> None:
    """Windows made this folder for that id (without the last dot, or with a device's name): its sidecar says whose
    it is."""
    store = lr.LoraStore(tmp_path / "trained", tmp_path / "training")
    _saved(store, tmp_path, "made-up")
    side = json.loads((store.other / "made-up" / lr.SIDECAR).read_text("utf-8"))
    (store.other / "made-up" / lr.SIDECAR).write_text(json.dumps({**side, "lora_id": lora_id}), encoding="utf-8")
    try:
        os.rename(store.other / "made-up", store.other / folder)
        assert (store.other / folder / lr.SIDECAR).is_file()
    except (OSError, AssertionError):
        pytest.skip("this version of Windows keeps this name for a device")
    assert store.get(lora_id) is not None and os.path.samefile(store.folder(lora_id), store.other / folder)
    assert store.get(folder) is None or folder == lora_id  # it belongs to the id its sidecar names, no other


@pytest.mark.parametrize("bad", [b for b in REFUSED if b])
def test_no_lora_id_chooses_a_reference_image_outside_its_folder(tmp_path, monkeypatch, bad) -> None:
    store = lr.LoraStore(tmp_path / "trained", tmp_path / "training")
    _saved(store, tmp_path, "wren-3f9a")
    with recorded(monkeypatch) as seen:
        assert store.get(bad) is None
        try:
            assert store.file(bad, lr.PHOTO_FILE) is None
        except ValueError:
            pass  # not a LoRA's id at all: the route answers 404 as well
    assert _outside(seen, store.trained, store.other) == []


# --- media, keyframes and prepared images ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad", [*REFUSED, "e0001-r000001-opening\n"])
def test_no_media_id_or_file_name_leaves_the_media_folders(tmp_path, monkeypatch, bad) -> None:
    uploads, published = tmp_path / "media" / "uploads", tmp_path / "media" / "published"
    for folder in (uploads, published, tmp_path / "outside"):
        folder.mkdir(parents=True)
    (uploads / "upload_0000000000000001.png").write_bytes(b"made up")
    library = MediaLibrary(uploads, published)
    with recorded(monkeypatch) as seen:
        assert library.resolve(bad, "action.mp4") is None and library.manifest(bad) is None
        assert library.segment_timing(bad) is None and library.known(f"{bad}/action.mp4") is False
        assert library.resolve("upload_0000000000000001", bad) is None
    assert _outside(seen, uploads, published) == []
    assert library.resolve("upload_0000000000000001", "image.png") is not None


def test_an_uploads_id_followed_by_a_new_line_is_never_looked_at(tmp_path, monkeypatch) -> None:
    library = MediaLibrary(tmp_path / "uploads", tmp_path / "published")
    with recorded(monkeypatch) as seen:
        assert library.resolve("upload_0000000000000001\n", "image.png") is None
    assert seen == []


@pytest.mark.parametrize("bad", [*REFUSED, "k_0123456789ab\n", "p_0123456789ab\n", "e0001-r000001-opening\n",
                                 "e\u0660\u0660\u0660\u0661-r000001-opening"])  # fmt: skip
def test_no_keyframe_id_leaves_the_keyframes_folder(tmp_path, monkeypatch, bad) -> None:
    files = kf.KeyframeFiles(tmp_path / "media")
    with recorded(monkeypatch) as seen:
        for make in (files.draft_dir, files.preview_dir, files.job_dir, files.draft, files.job_file):
            with pytest.raises((kf.KeyframeMissing, ValueError)):
                make(bad)
    assert seen == []


@pytest.mark.parametrize("bad", REFUSED)
def test_no_recorded_keyframe_file_leaves_the_keyframes_folder(tmp_path, monkeypatch, bad) -> None:
    files = kf.KeyframeFiles(tmp_path / "media")
    with recorded(monkeypatch) as seen:
        for rel in (bad, f"{kf.KEYFRAMES_DIR}/{bad}", f"{kf.KEYFRAMES_DIR}/drafts/{bad}"):
            with pytest.raises(kf.KeyframeMissing):
                files.verify({"file": rel, "sha256": "0" * 64})
    assert seen == []
    kept = f"{kf.KEYFRAMES_DIR}/drafts/k_0123456789ab/keyframe.png"
    assert files.rel(files.path(kept)) == kept


@pytest.mark.parametrize("bad", REFUSED)
def test_no_prepared_images_name_leaves_its_jobs_folder_even_when_the_record_has_it(tmp_path, monkeypatch, bad) -> None:
    rig = JobRig(tmp_path)
    job = "train_0123456789abcdef"
    folder = Path(rig.settings.training_jobs_dir) / job
    try:
        (folder / backgrounds.PREPARED_DIR).mkdir(parents=True)
        (folder / backgrounds.PREPARED_DIR / "kept.png").write_bytes(b"made up")
        (folder / "outside").write_bytes(MARKER)
        (folder / backgrounds.PREPARED_FILE).write_text(json.dumps(
            {"schema": backgrounds.PREPARED_SCHEMA, "images": [{"file": bad}, {"file": "kept.png"}]}), encoding="utf-8")  # fmt: skip
        with recorded(monkeypatch) as seen:
            assert rig.runner.prepared_file(job, bad) is None
            assert rig.runner.prepared_file(bad, "kept.png") is None
            assert rig.runner.prepared_file(job + "\n", "kept.png") is None
        assert _outside(seen, folder / backgrounds.PREPARED_DIR, folder.parent) == []
        assert rig.runner.prepared_file(job, "kept.png") == folder / backgrounds.PREPARED_DIR / "kept.png"
    finally:
        rig.close()


# --- the routes ----------------------------------------------------------------------------------------------------


class _Site:
    """The app on a real port with made-up files of each kind, and a marker beside each folder a request chooses in."""

    def __init__(self, root: Path) -> None:
        self.rig = rig = RefRig(root)
        self.socket = socket.create_server(("127.0.0.1", 0))  # listens now: a request waits until the app serves it
        port = self.socket.getsockname()[1]
        self.settings = settings = Settings(repo_root=root, port=port, state_root=rig.settings.state_root)
        dist = root / "dist"
        (dist / "assets").mkdir(parents=True)
        (dist / "index.html").write_text("<!doctype html><title>made up</title>", encoding="utf-8")
        (dist / "assets" / "app.js").write_text("1", encoding="utf-8")
        (dist.parent / "outside").mkdir(exist_ok=True)
        (dist.parent / "outside" / "app.js").write_bytes(MARKER)
        self.dist = dist
        _result(Path(settings.training_dir), "wren-3f9a")
        _planted(Path(settings.training_dir) / "outside")
        self.job = "train_0123456789abcdef"
        self.photo = "photo_0123456789abcdef.png"
        prepared = Path(settings.training_jobs_dir) / self.job
        (prepared / backgrounds.PREPARED_DIR).mkdir(parents=True)
        (prepared / backgrounds.PREPARED_FILE).write_text(json.dumps(
            {"schema": backgrounds.PREPARED_SCHEMA, "images": [{"file": self.photo}]}), encoding="utf-8")  # fmt: skip
        (prepared / backgrounds.PREPARED_DIR / self.photo).write_bytes(b"made up")
        app = create_app(settings, runtime_factory=rig.factory, web_dist=dist)
        self.server = uvicorn.Server(uvicorn.Config(app, log_level="warning", timeout_graceful_shutdown=1))
        self.thread = threading.Thread(target=self.server.run, kwargs={"sockets": [self.socket]}, daemon=True)
        self.thread.start()
        assert self.get("/")[0] == 200
        assert rig.runtime is not None
        _saved(rig.runtime.cast.lora_refs, root, "ash v2.0")
        _saved(rig.runtime.cast.lora_refs, root, "ends with a dot.")

    def close(self) -> None:
        self.server.should_exit = True
        self.thread.join(TIMEOUT)
        assert not self.thread.is_alive()

    def get(self, target: str) -> tuple[int, bytes, str | None]:
        """One request whose address is sent exactly as ``target``."""
        connection = http.client.HTTPConnection("127.0.0.1", self.settings.port, timeout=30)
        try:
            connection.request("GET", target)
            response = connection.getresponse()
            return response.status, response.read(), response.getheader("content-type")
        finally:
            connection.close()


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    made = _Site(tmp_path_factory.mktemp("site"))
    yield made
    made.close()


def _is_missing(site: _Site, target: str, missing: str) -> None:
    """``target`` answers exactly as ``missing``, which names a thing that could be there but is not."""
    expected = site.get(missing)
    assert expected[0] == 404
    status, body, kind = site.get(target)
    assert MARKER not in body
    if (status, body, kind) != expected:  # its separators made another address, where there is nothing either
        assert status == 404 and body == b'{"detail":"Not Found"}', (target, status, body)


@pytest.mark.parametrize("address", ADDRESSES)
def test_a_refused_name_answers_like_a_missing_file_and_is_never_looked_at(site, monkeypatch, address) -> None:
    media = site.rig.runtime.media
    store = site.rig.runtime.cast.lora_refs
    chosen = [Path(site.settings.training_dir) / export.RESULTS, Path(site.settings.training_jobs_dir), store.trained,
              store.other, Path(media.uploads_root), Path(media.published_root),
              Path(media.uploads_root).parent / kf.KEYFRAMES_DIR, Path(site.settings.cast_dir), site.dist]  # fmt: skip
    # Each route with a name in its path, and the same request for a missing file.
    routes = [
        ("/training/results/{}/step-00000.mp4", "/training/results/wren-0000/step-00000.mp4"),
        ("/training/results/wren-3f9a/{}", "/training/results/wren-3f9a/step-00009.mp4"),
        (f"/training/jobs/{{}}/prepared/{site.photo}", f"/training/jobs/train_{'0' * 16}/prepared/{site.photo}"),
        (f"/training/jobs/{site.job}/prepared/{{}}", f"/training/jobs/{site.job}/prepared/photo_{'0' * 16}.png"),
        ("/lora-references/{}/reference.png", "/lora-references/wren-0000/reference.png"),
        ("/lora-references/ash%20v2.0/{}", "/lora-references/wren-0000/reference.png"),
        ("/cast/{}/photo_0000000000000001.png", f"/cast/{ACTOR}/photo_0000000000000009.png"),
        (f"/cast/{ACTOR}/{{}}", f"/cast/{ACTOR}/photo_0000000000000009.png"),
        ("/media/{}/image.png", "/media/upload_0000000000000009/image.png"),
        ("/media/upload_0000000000000009/{}", "/media/upload_0000000000000009/image.png"),
        ("/media/{}/0123456789abcdef/image.png", "/media/upload_0000000000000009/image.png"),
        ("/api/keyframes/{}/keyframe.png", "/api/keyframes/k_000000000000/keyframe.png"),
        ("/api/keyframes/job/{}/keyframe.png", "/api/keyframes/job/e0001-r000001-x/keyframe.png"),
        ("/api/keyframes/previews/{}/preview.mp4", "/api/keyframes/previews/p_000000000000/preview.mp4"),
        ("/{}", "/missing.js"),
        ("/assets/{}", "/missing.js"),
    ]  # fmt: skip
    with recorded(monkeypatch) as seen:
        for target, missing in routes:
            _is_missing(site, target.format(address), missing)
    assert _outside(seen, *chosen) == []


@pytest.mark.parametrize("target", ["/training/results/wren-3f9a/step-00000.mp4", "/lora-references/ash%20v2.0/reference.png",
                                    "/lora-references/ends%20with%20a%20dot./reference-crop.png", "/assets/app.js",
                                    "/index.html", "/training/jobs/{job}/prepared/{photo}"])  # fmt: skip
def test_the_files_the_app_made_are_still_served(site, target) -> None:
    status, body, kind = site.get(target.format(job=site.job, photo=site.photo))
    assert status == 200 and body and kind


@pytest.mark.parametrize("drive", ["C%3A%5Coutside%5Capp.js", "C%3A/outside/app.js", "{folder}%5Capp.js",
                                   "assets%5C..%5C..%5Coutside%5Capp.js", "index.html%3A%3A%24DATA", "index.html."])  # fmt: skip
def test_the_pages_files_are_found_by_plain_names_only(site, monkeypatch, drive) -> None:
    folder = str(site.dist.parent / "outside").replace("\\", "%5C").replace(":", "%3A")
    with recorded(monkeypatch) as seen:
        status, body, _ = site.get("/" + drive.format(folder=folder))
    assert status == 404 and body == b'{"detail":"Not Found"}'
    assert _outside(seen, site.dist) == []
