"""W53: the FFmpeg the test run uses (``tests/checkout.py``) is the one ``IATDN_TEST_FFMPEG_DIR`` names or the
checkout's bootstrap record, never one found on ``PATH``; without either the FFmpeg modules are skipped with the reason
(collection keeps working), and every run's header says which FFmpeg it tests."""

import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location("iatdn_tests_checkout_ffmpeg", Path(__file__).parents[1] / "checkout.py")
checkout = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(checkout)


def _tools(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("ffmpeg.exe", "ffprobe.exe"):
        (folder / name).write_bytes(b"not a real program")
    return folder


@pytest.fixture
def bare(tmp_path, monkeypatch) -> Path:
    """A checkout without an FFmpeg record, the variable unset, and an FFmpeg on PATH."""
    root = tmp_path / "clone"
    root.mkdir()
    monkeypatch.setattr(checkout, "CHECKOUT", root)
    monkeypatch.delenv(checkout.FFMPEG_DIR_ENV, raising=False)
    on_path = _tools(tmp_path / "on-path")
    monkeypatch.setenv("PATH", str(on_path))
    return root


def test_an_ffmpeg_on_path_is_never_used(bare) -> None:
    source = checkout.ffmpeg_source()
    assert source.tools is None and not source.problem
    assert "IATDN_TEST_FFMPEG_DIR is not set" in source.absent and "PATH is never used" in source.absent
    with pytest.raises(pytest.skip.Exception) as skipped:
        checkout.ffmpeg_tools()
    assert skipped.value.allow_module_level and "IATDN_TEST_FFMPEG_DIR" in skipped.value.msg
    assert checkout.ffmpeg_header() == f"FFmpeg for the tests: none, so the FFmpeg modules are skipped. {source.absent}"
    assert skipped.value.msg == f"no FFmpeg for the tests: {source.absent}"


def test_the_named_folder_wins_and_a_wrong_one_fails(bare, tmp_path, monkeypatch) -> None:
    named = _tools(tmp_path / "named")
    monkeypatch.setenv(checkout.FFMPEG_DIR_ENV, str(named))
    tools = checkout.ffmpeg_tools()
    assert tools.ffmpeg == named / "ffmpeg.exe" and tools.ffprobe == named / "ffprobe.exe"
    assert checkout.ffmpeg_header() == f"FFmpeg for the tests: {named / 'ffmpeg.exe'} (from IATDN_TEST_FFMPEG_DIR)"
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv(checkout.FFMPEG_DIR_ENV, str(empty))
    with pytest.raises(pytest.fail.Exception, match="does not hold"):
        checkout.ffmpeg_tools()
    assert "the FFmpeg modules fail" in checkout.ffmpeg_header()


def test_the_checkouts_record_is_used_without_the_variable(bare, tmp_path) -> None:
    from i_am_the_director_now.settings import Settings

    recorded = _tools(tmp_path / "recorded")
    record = Settings(repo_root=bare).ffmpeg_config_file
    record.parent.mkdir(parents=True)
    record.write_text(f'{{"ffmpeg": "{(recorded / "ffmpeg.exe").as_posix()}", '
                      f'"ffprobe": "{(recorded / "ffprobe.exe").as_posix()}"}}', encoding="utf-8")  # fmt: skip
    tools = checkout.ffmpeg_tools()
    assert tools.ffmpeg == recorded / "ffmpeg.exe"
    assert checkout.ffmpeg_header().endswith(f"(from this checkout's record {record})")
