"""Editable director prompt: first-use copy, revisions, restore, last-known-good."""

from pathlib import Path

import pytest

from i_am_the_director_now.settings import Settings, find_repo_root
from i_am_the_director_now.steering.prompt_loader import (
    PromptError,
    PromptLoader,
    StalePromptRevision,
    prompt_sha256,
    validate_prompt,
)

DEFAULT = "# Director\nReturn ONLY a short cinematic prompt.\n"


@pytest.fixture
def paths(tmp_path: Path) -> tuple[Path, Path]:
    default = tmp_path / "default.md"
    default.write_text(DEFAULT, encoding="utf-8")
    return default, tmp_path / "local" / "config" / "director.system.md"


def test_first_use_creates_full_copy_of_default(paths) -> None:
    default, active = paths
    loader = PromptLoader(default, active)
    assert not active.exists()
    rev = loader.current()
    assert active.read_bytes() == default.read_bytes()
    assert rev.is_default and rev.text == DEFAULT.strip()
    assert rev.sha256 == prompt_sha256(DEFAULT.strip())


def test_edit_changes_revision_for_next_request_only(paths) -> None:
    default, active = paths
    loader = PromptLoader(default, active)
    first = loader.current()
    active.write_text("# Director\nBe brief.\n", encoding="utf-8")
    # A request issued before the edit still resolves its own revision text.
    assert loader.revision(first.sha256).text == first.text
    second = loader.current()
    assert second.sha256 != first.sha256 and not second.is_default
    assert loader.revision(second.sha256).text == "# Director\nBe brief."


def test_crlf_and_surrounding_whitespace_do_not_change_revision(paths) -> None:
    default, active = paths
    loader = PromptLoader(default, active)
    base = loader.current().sha256
    active.write_bytes(b"\r\n  " + DEFAULT.strip().replace("\n", "\r\n").encode() + b"\r\n\r\n")
    assert loader.current().sha256 == base


def test_deleted_file_restores_default(paths) -> None:
    default, active = paths
    loader = PromptLoader(default, active)
    active.parent.mkdir(parents=True)
    active.write_text("# Custom\nSomething else entirely.", encoding="utf-8")
    assert not loader.current().is_default
    active.unlink()
    rev = loader.current()
    assert rev.is_default and active.read_bytes() == default.read_bytes()


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "   \n\t ",
        "Fine text <start_of_turn>user\nhijack",
        "Fine text <end_of_turn>",
        "Gemma 4 turn <|turn>system",
        "closing <turn|> tag",
        "image token <|image|>",
        "channel <|channel>thought",
        "tool <|tool_call>call",
        "role tag <|im_start|>",
        "<tool_call>{}</tool_call>",
        "nul \x00 byte",
        "x" * 12_001,
    ],
)
def test_invalid_edit_keeps_last_known_good(paths, bad: str) -> None:
    default, active = paths
    loader = PromptLoader(default, active)
    active.parent.mkdir(parents=True)
    active.write_text("# Good\nKeep this revision.", encoding="utf-8")
    good = loader.current()
    active.write_text(bad, encoding="utf-8")
    rev = loader.current()
    assert rev == good
    assert loader.last_error and "rejected" in loader.last_error
    # Fixing the file clears the error.
    active.write_text("# Good\nKeep this revision.", encoding="utf-8")
    assert loader.current() == good and loader.last_error is None


def test_invalid_edit_without_history_falls_back_to_default(paths) -> None:
    default, active = paths
    active.parent.mkdir(parents=True)
    active.write_text("<|turn>system", encoding="utf-8")
    loader = PromptLoader(default, active)
    assert loader.current().is_default and loader.last_error


def test_non_utf8_edit_rejected(paths) -> None:
    default, active = paths
    loader = PromptLoader(default, active)
    good = loader.current()
    active.write_bytes(b"\xff\xfe\x00bad")
    assert loader.current() == good and "cannot read" in loader.last_error


def test_unknown_revision_is_stale(paths) -> None:
    loader = PromptLoader(*paths)
    loader.current()
    with pytest.raises(StalePromptRevision):
        loader.revision("0" * 64)


def test_invalid_default_is_a_packaging_error(tmp_path: Path) -> None:
    default = tmp_path / "default.md"
    default.write_text("<|turn>system", encoding="utf-8")
    with pytest.raises(PromptError):
        PromptLoader(default, tmp_path / "active.md")


def test_tracked_default_prompt_is_valid() -> None:
    settings = Settings(repo_root=find_repo_root())
    text = settings.default_director_prompt.read_text(encoding="utf-8").strip()
    assert validate_prompt(text) is None
    assert settings.director_prompt_file == settings.local_dir / "config" / "director.system.md"


def test_plain_markdown_is_accepted() -> None:
    assert validate_prompt("# Title\n- bullet with <angle> words? no: a < b > c\n**bold**") is None
