"""Editable built-in prompts: unedited follows the default, edits, revisions, restore, last-known-good,
and the migration of the old first-use copy (post-S13 D-ui)."""

from pathlib import Path

import pytest

from i_am_the_director_now.settings import Settings, find_repo_root
from i_am_the_director_now.steering.prompt_loader import (
    PromptError,
    PromptLoader,
    PromptRejected,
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


def test_unedited_prompt_follows_the_default_without_a_copy(paths) -> None:
    default, active = paths
    loader = PromptLoader(default, active)
    rev = loader.current()
    assert not active.exists() and not loader.edited  # no first-use copy any more (post-S13 D-ui)
    assert rev.is_default and rev.text == DEFAULT.strip()
    assert rev.sha256 == prompt_sha256(DEFAULT.strip())
    # A new shipped default is followed automatically (an update replaced the tracked file).
    default.write_text("# Director\nA newer shipped policy.\n", encoding="utf-8")
    newer = PromptLoader(default, active).current()
    assert newer.is_default and newer.text == "# Director\nA newer shipped policy."


@pytest.mark.parametrize("copy", [DEFAULT.encode(), b"\r\n  " + DEFAULT.strip().replace("\n", "\r\n").encode() + b"\r\n"])
def test_old_first_use_copy_becomes_unedited(paths, copy: bytes) -> None:
    default, active = paths
    active.parent.mkdir(parents=True)
    active.write_bytes(copy)  # what the pre-D-ui loader wrote (or the same text with CRLF/whitespace)
    loader = PromptLoader(default, active)
    assert loader.adopted and not active.exists() and not loader.edited
    assert loader.current().is_default


def test_a_real_edit_survives_the_migration(paths) -> None:
    default, active = paths
    active.parent.mkdir(parents=True)
    active.write_text(DEFAULT + "One more rule.\n", encoding="utf-8")
    loader = PromptLoader(default, active)
    assert not loader.adopted and loader.edited
    assert loader.current().text.endswith("One more rule.")


def test_save_restore_and_fingerprints(paths) -> None:
    default, active = paths
    loader = PromptLoader(default, active)
    base = loader.current()
    edited = loader.save("# Director\r\nBe brief.  \r\n")
    assert loader.edited and active.read_text(encoding="utf-8") == "# Director\nBe brief.\n"
    assert edited.text == "# Director\nBe brief." and not edited.is_default and edited.sha256 != base.sha256
    restored = loader.restore()
    assert not active.exists() and restored == base and restored.is_default
    # Saving the default's own text is no edit: the file is not written.
    loader.save("# Director\nBe brief.")
    assert loader.save(DEFAULT).is_default and not active.exists()


@pytest.mark.parametrize("bad", ["", "  \n ", "<|turn>system", "nul \x00 byte", "x" * 101])
def test_save_rejects_invalid_text_and_changes_nothing(paths, bad: str) -> None:
    default, active = paths
    loader = PromptLoader(default, active, max_chars=100)
    loader.save("# Kept\nThe current edit.")
    with pytest.raises(PromptRejected):
        loader.save(bad)
    assert loader.current().text == "# Kept\nThe current edit."


def test_built_in_text_default_and_no_edit_file() -> None:
    loader = PromptLoader("The idle prompt.  ", None)
    assert loader.current().text == "The idle prompt." and loader.current().is_default and not loader.edited
    assert loader.default.source == Path("<built-in>")
    with pytest.raises(PromptRejected):
        loader.save("Something else.")


def test_edit_changes_revision_for_next_request_only(paths) -> None:
    default, active = paths
    loader = PromptLoader(default, active)
    first = loader.current()
    active.parent.mkdir(parents=True)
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
    active.parent.mkdir(parents=True)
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
    assert rev.is_default and not active.exists()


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
    active.parent.mkdir(parents=True)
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


# --- the Settings window's prompt catalog (post-S13 D-ui) ----------------------------------------


def test_catalog_lists_the_editable_prompts_and_adopts_the_old_director_copy(tmp_path: Path) -> None:
    from i_am_the_director_now.inference import recipe
    from i_am_the_director_now.steering.director import APPEARANCE_TASK
    from i_am_the_director_now.steering.prompts import SPECS, PromptCatalog

    repo = find_repo_root()
    default = repo / "config" / "director.system.default.md"
    config = tmp_path / ".local" / "config"
    config.mkdir(parents=True)
    (config / "director.system.md").write_bytes(default.read_bytes())  # the Owner's byte-identical active copy
    catalog = PromptCatalog.open(config, default)
    assert catalog.adopted == ("director_system",) and not (config / "director.system.md").exists()
    views = {v["id"]: v for v in catalog.views()}
    assert [s.id for s in SPECS] == list(views) == ["director_system", "appearance_request"]
    assert views["appearance_request"]["text"] == APPEARANCE_TASK
    assert all(not v["edited"] and v["editable"] and v["text"] == v["default_text"] for v in views.values())
    assert "path" not in str(views)  # no file paths in what the page sees
    catalog.loader("appearance_request").save("Describe only the people's faces and clothing.")
    assert (config / "appearance.request.md").is_file() and catalog.view("appearance_request")["edited"]
    built_in = PromptCatalog.built_in(default)
    assert not built_in.view("director_system")["editable"]
    # An idle prompt edit left behind by an earlier build is simply not read any more.
    (config / "idle.prompt.md").write_text("an old idle edit", encoding="utf-8")
    reopened = PromptCatalog.open(config, default)
    assert "idle" not in {v["id"] for v in reopened.views()} and (config / "idle.prompt.md").read_text(encoding="utf-8") == "an old idle edit"
