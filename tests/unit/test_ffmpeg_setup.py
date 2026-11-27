"""W17: setup's FFmpeg is an existing pinned build when there is one, else the pinned archive, downloaded and verified.

The Owner (2026-11-27): FFmpeg "could be referenced from somewhere in .local if it isn't on the machine already". The
setup step is ``media/ffmpeg_setup.py`` (run by ``bootstrap.ps1``). Here every FFmpeg is a stand-in file, the version and
encoder probes are a fake runner, and the archive is a small zip built by the test (the real archive's check is the
opt-in contract ``tests/contract/test_ffmpeg_archive.py``). No network.
"""

from __future__ import annotations

import hashlib
import io
import json
import shutil
import zipfile
from pathlib import Path

import pytest

from i_am_the_director_now.media import ffmpeg_setup as setup

ROOT_NAME = "ffmpeg-8.0.1-full_build"
VERSION = "8.0.1-full_build-www.gyan.dev"
ENCODERS = " V....D libx264              libx264 H.264\n A....D aac                  AAC (Advanced Audio Coding)\n"
FFMPEG, FFPROBE = b"MZ fixture ffmpeg", b"MZ fixture ffprobe"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _zip(members: dict[str, bytes]) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    return out.getvalue()


ARCHIVE = _zip({f"{ROOT_NAME}/bin/ffmpeg.exe": FFMPEG, f"{ROOT_NAME}/bin/ffprobe.exe": FFPROBE,
                f"{ROOT_NAME}/bin/ffplay.exe": b"MZ never taken out", f"{ROOT_NAME}/LICENSE": b"GPL v3",
                f"{ROOT_NAME}/doc/readme.txt": b"docs"})  # fmt: skip


def _pin(archive: bytes = ARCHIVE, *, default_dir: Path | None = None) -> dict:
    return {"version": VERSION, "default_dir": str(default_dir or "Z:\\nowhere\\bin"), "ffmpeg_sha256": _sha(FFMPEG),
            "ffprobe_sha256": _sha(FFPROBE), "required_encoders": ["libx264", "aac"],
            "state_file": ".local/config/ffmpeg.json", "install_dir": ".local/tools/ffmpeg",
            "archive_url": "https://example.invalid/ffmpeg-8.0.1-full_build.zip", "archive_bytes": len(archive),
            "archive_sha256": _sha(archive), "archive_root": ROOT_NAME}  # fmt: skip


class Probe:
    """The fake ``-version`` / ``-encoders`` runner: answers for the pinned build; records every binary it ran."""

    def __init__(self, version: str = VERSION, encoders: str = ENCODERS, under: Path | None = None) -> None:
        self.version, self.encoders, self.under = version, encoders, under  # ``under``: only there this version
        self.ran: list[Path] = []

    def __call__(self, args):  # noqa: ANN001, ANN204
        self.ran.append(Path(args[0]))
        if "-version" in args:
            version = self.version if self.under is None or Path(args[0]).is_relative_to(self.under) else VERSION
            return 0, f"ffmpeg version {version} Copyright (c) 2000-2025\n"
        return 0, self.encoders


def _build(folder: Path, ffmpeg: bytes = FFMPEG, ffprobe: bytes = FFPROBE) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "ffmpeg.exe").write_bytes(ffmpeg)
    (folder / "ffprobe.exe").write_bytes(ffprobe)
    return folder


class Fetch:
    def __init__(self, data: bytes) -> None:
        self.data, self.urls = data, []

    def __call__(self, url: str, dest: Path) -> None:
        self.urls.append(url)
        dest.write_bytes(self.data)


def _no_fetch(url: str, dest: Path) -> None:
    raise AssertionError("nothing may be downloaded")


# --- found --------------------------------------------------------------------------------------------------------


def test_an_existing_pinned_build_in_the_default_folder_is_used_and_nothing_is_downloaded(tmp_path) -> None:
    default = _build(tmp_path / "tools" / "bin")
    record = setup.resolve(tmp_path / "repo", _pin(default_dir=default), run=Probe(), which=lambda n: None,
                           fetch=_no_fetch)  # fmt: skip
    assert record["dir"] == str(default) and record["source"] == "default" and record["matches_pinned"] is True
    assert record["ffmpeg_sha256"] == _sha(FFMPEG) and record["encoders"] == ["libx264", "aac"]
    assert record["version_line"].startswith(f"ffmpeg version {VERSION}")
    assert not (tmp_path / "repo" / ".local").exists()


def test_one_on_path_is_used_and_another_version_is_not(tmp_path) -> None:
    on_path = _build(tmp_path / "path" / "bin")
    record = setup.resolve(tmp_path / "repo", _pin(), run=Probe(), which=lambda n: str(on_path / "ffmpeg.exe"),
                           fetch=_no_fetch)  # fmt: skip
    assert record["source"] == "path" and record["dir"] == str(on_path)
    fetch = Fetch(ARCHIVE)  # 7.1 on PATH: not the pinned version, so the pinned build is downloaded
    record = setup.resolve(tmp_path / "repo", _pin(), run=Probe("7.1-essentials", under=on_path),
                           which=lambda n: str(on_path / "ffmpeg.exe"), fetch=fetch)  # fmt: skip
    assert fetch.urls == [_pin()["archive_url"]]
    assert record["dir"] == str(tmp_path / "repo" / ".local" / "tools" / "ffmpeg" / "bin")


def test_a_build_without_the_required_encoders_is_not_used(tmp_path) -> None:
    default = _build(tmp_path / "tools" / "bin")
    problem, _ = setup.check_build(default, _pin(), Probe(encoders=" A....D aac  AAC\n"))
    assert problem is not None and "libx264" in problem


def test_a_build_of_the_pinned_version_with_other_bytes_is_accepted_and_recorded_as_not_pinned(tmp_path) -> None:
    default = _build(tmp_path / "tools" / "bin", ffmpeg=b"MZ another build of 8.0.1")
    record = setup.resolve(tmp_path / "repo", _pin(default_dir=default), run=Probe(), which=lambda n: None,
                           fetch=_no_fetch)  # fmt: skip
    assert record["source"] == "default" and record["matches_pinned"] is False  # as before W17: a warning


def test_an_explicit_folder_that_is_not_usable_is_an_error_not_a_download(tmp_path) -> None:
    given = tmp_path / "given"
    given.mkdir()
    with pytest.raises(setup.FFmpegSetupError, match="-FFmpegDir"):
        setup.resolve(tmp_path / "repo", _pin(), override=given, run=Probe(), which=lambda n: None, fetch=_no_fetch)
    record = setup.resolve(tmp_path / "repo", _pin(), override=_build(given), run=Probe(), which=lambda n: None,
                           fetch=_no_fetch)  # fmt: skip
    assert record["source"] == "given"


# --- downloaded and verified --------------------------------------------------------------------------------------


def test_without_one_the_pinned_archive_is_downloaded_verified_and_only_the_binaries_are_taken_out(tmp_path) -> None:
    repo = tmp_path / "repo"
    probe, fetch = Probe(), Fetch(ARCHIVE)
    record = setup.resolve(repo, _pin(), run=probe, which=lambda n: None, fetch=fetch)
    target = repo / ".local" / "tools" / "ffmpeg"
    assert record["source"] == "downloaded" and record["matches_pinned"] is True
    assert record["ffmpeg"] == str(target / "bin" / "ffmpeg.exe") and record["ffprobe"] == str(target / "bin" / "ffprobe.exe")
    assert sorted(str(p.relative_to(target)) for p in target.rglob("*") if p.is_file()) == [
        "LICENSE", str(Path("bin") / "ffmpeg.exe"), str(Path("bin") / "ffprobe.exe")]  # ffplay and docs stay out
    assert not list((repo / ".local" / "tools").glob(".ffmpeg-staging-*"))  # the archive is gone
    assert set(probe.ran) == {target / "bin" / "ffmpeg.exe"}  # only the verified, installed binary ran
    assert setup.installed_tools(repo) == (target / "bin" / "ffmpeg.exe", target / "bin" / "ffprobe.exe")
    # The next run finds it there: nothing is downloaded again.
    again = setup.resolve(repo, _pin(), state=record, run=Probe(), which=lambda n: None, fetch=_no_fetch)
    assert again["dir"] == record["dir"]


@pytest.mark.parametrize("what", ["size", "sha256"])
def test_an_archive_that_does_not_match_its_pin_is_refused_before_it_is_opened(tmp_path, what) -> None:
    repo = tmp_path / "repo"
    pin = _pin()
    bad = ARCHIVE + b"x" if what == "size" else ARCHIVE[:-1] + bytes([ARCHIVE[-1] ^ 1])
    probe = Probe()
    with pytest.raises(setup.PinMismatch, match="archive"):
        setup.resolve(repo, pin, run=probe, which=lambda n: None, fetch=Fetch(bad))
    assert not (repo / ".local" / "tools" / "ffmpeg").exists() and probe.ran == []
    assert not list((repo / ".local" / "tools").glob(".ffmpeg-staging-*"))


def test_binaries_that_do_not_match_their_pins_are_refused_and_never_run(tmp_path) -> None:
    repo = tmp_path / "repo"
    other = _zip({f"{ROOT_NAME}/bin/ffmpeg.exe": b"MZ a different ffmpeg", f"{ROOT_NAME}/bin/ffprobe.exe": FFPROBE})
    pin = _pin(other)  # the archive matches its pin, but its ffmpeg.exe is not the pinned binary
    probe = Probe()
    with pytest.raises(setup.PinMismatch, match="ffmpeg.exe in the verified archive"):
        setup.resolve(repo, pin, run=probe, which=lambda n: None, fetch=Fetch(other))
    assert probe.ran == [] and not (repo / ".local" / "tools" / "ffmpeg").exists()
    assert pin["ffmpeg_sha256"] == _sha(FFMPEG)  # never re-pinned


def test_unsafe_member_names_are_never_extracted(tmp_path) -> None:
    repo = tmp_path / "repo"
    sly = _zip({f"{ROOT_NAME}/bin/../../../evil/bin/ffmpeg.exe": FFMPEG, f"{ROOT_NAME}/bin/ffprobe.exe": FFPROBE})
    with pytest.raises(setup.FFmpegSetupError, match="has no"):
        setup.resolve(repo, _pin(sly), run=Probe(), which=lambda n: None, fetch=Fetch(sly))
    assert not (tmp_path / "evil").exists() and not (repo / "evil").exists()


def test_the_record_is_written_as_before_and_only_when_it_changed(tmp_path) -> None:
    default = _build(tmp_path / "tools" / "bin")
    record = setup.resolve(tmp_path / "repo", _pin(default_dir=default), run=Probe(), which=lambda n: None,
                           fetch=_no_fetch)  # fmt: skip
    path = tmp_path / "state" / "config" / "ffmpeg.json"
    assert setup.write_record(path, record) is True and setup.write_record(path, record) is False
    data = json.loads(path.read_text(encoding="utf-8"))
    assert set(data) >= {"dir", "ffmpeg", "ffprobe", "version_line", "ffmpeg_sha256", "ffprobe_sha256", "encoders",
                         "matches_pinned"}  # fmt: skip


def test_the_app_uses_the_downloaded_build_when_nothing_is_recorded(tmp_path) -> None:
    from i_am_the_director_now.media.ffmpeg import FFmpegError, FFmpegTools
    from i_am_the_director_now.settings import Settings

    root = tmp_path / "clone"
    settings = Settings(repo_root=root, port=8799)
    with pytest.raises(FFmpegError, match="bootstrap"):
        FFmpegTools.from_settings(settings)
    bindir = _build(root / ".local" / "tools" / "ffmpeg" / "bin")
    tools = FFmpegTools.from_settings(settings)
    assert (tools.ffmpeg, tools.ffprobe) == (bindir / "ffmpeg.exe", bindir / "ffprobe.exe")
    record = settings.ffmpeg_config_file  # a record wins over the folder
    other = _build(tmp_path / "other")
    record.parent.mkdir(parents=True)
    record.write_text(json.dumps({"ffmpeg": str(other / "ffmpeg.exe"), "ffprobe": str(other / "ffprobe.exe")}),
                      encoding="utf-8")  # fmt: skip
    assert FFmpegTools.from_settings(settings).ffmpeg == other / "ffmpeg.exe"
    shutil.rmtree(other)
    with pytest.raises(FFmpegError):
        FFmpegTools.from_settings(settings)


def test_the_pin_names_the_archive_and_the_binaries() -> None:
    pin = setup.load_pin(Path(__file__).resolve().parents[2])
    assert pin["archive_url"] == ("https://github.com/GyanD/codexffmpeg/releases/download/8.0.1/"
                                  "ffmpeg-8.0.1-full_build.zip")  # fmt: skip
    assert pin["archive_bytes"] == 234481599
    assert pin["archive_sha256"] == "467cde100a47ed4b03a897988aeb4a296890c1e2b2d2864204657d002bc5fb90"
    assert pin["archive_root"] == ROOT_NAME and pin["install_dir"] == ".local/tools/ffmpeg"
    assert pin["version"] == VERSION
