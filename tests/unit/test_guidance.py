"""Director prompting guidance by task and model (post-S13 PE): composition, family selection, overrides.

Owner overrides are tested on scratch state roots only (``tmp_path``); the clone's own ``.local`` is never touched.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pytest

from i_am_the_director_now.settings import Settings
from i_am_the_director_now.steering import guidance
from i_am_the_director_now.steering.guidance import (
    DRAFT_RESTYLE,
    GuideLibrary,
    GuidanceError,
    guide_text,
    shipped_guides,
)

REPO = Path(__file__).resolve().parents[2]
SHIPPED = REPO / "config" / "guidance"
# The task the composition tests use (any guide name works; W48b removed the end-frame hold's task, the only one a
# request composed).
TASK = DRAFT_RESTYLE
FAMILIES = ("flux2-klein", "qwen-image-edit", "ltx")


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))
    return path


def _tree(root: Path, files: dict[str, str]) -> Path:
    for rel, text in files.items():
        _write(root / rel, text)
    return root


def _snapshot(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def _settings(tmp_path: Path) -> Settings:
    return Settings(repo_root=REPO, port=8765, state_root=tmp_path / "state")


# --- the shipped files ------------------------------------------------------------------------------------------


def test_every_shipped_guide_cites_its_sources_is_valid_and_short() -> None:
    files = shipped_guides(SHIPPED)
    names = {f"{p.parent.name}/{p.stem}" for p in files}
    assert {f"tasks/{t}" for t in guidance.TASKS} <= names
    assert {f"models/{f}" for f in FAMILIES} <= names
    for path in files:
        raw = path.read_text(encoding="utf-8")
        head = raw.splitlines()[0]
        assert head.startswith("<!--") and head.endswith("-->"), path  # one comment line at the top
        assert re.search(r"https?://\S+", head) and re.search(r"accessed 20\d\d-\d\d-\d\d", head), path
        text = guide_text(raw)
        assert text and "<!--" not in text and "http" not in text, path  # the citation is never sent
        assert len(text) <= 1200, (path, len(text))  # short: the director is CPU Gemma
        lib = GuideLibrary(SHIPPED, None, shipped_tasks=guidance.TASKS)
        kind, name = path.parent.name, path.stem
        assert lib.guide(kind, name).text == text and lib.guide(kind, name).error is None


def test_unwired_guides_are_marked_and_no_task_is_adopted_by_default() -> None:
    for rel in ("models/ltx.md", "tasks/video-direction.md"):
        head = (SHIPPED / rel).read_text(encoding="utf-8").splitlines()[0]
        assert "NOT WIRED" in head or "no request composes" in head, rel
    # W37: the sheet-views prompt files went with the reference sheet maker
    assert not (SHIPPED / "tasks" / "sheet-views.md").exists() and "sheet-views" not in guidance.TASKS
    assert guidance.SHIPPED_TASKS == {}  # only an evaluated task may compose its shipped guides
    # W48b: the end-frame hold's end-state request and its guide went with it
    assert "hold-end-still" not in guidance.TASKS and not (SHIPPED / "requests").exists()
    assert not (SHIPPED / "tasks" / "hold-end-still.md").exists()


def test_a_task_may_compose_only_some_kinds_of_shipped_guides(tmp_path: Path) -> None:
    shipped = _tree(tmp_path / "shipped", {"tasks/draft-restyle.md": "TASK.", "models/flux2-klein.md": "KLEIN.",
                                           "tasks/draft-restyle.flux2-klein.md": "PAIR."})  # fmt: skip
    only_model = GuideLibrary(shipped, None, shipped_tasks={TASK: {"models"}})
    assert only_model.compose("B.", TASK, "flux2-klein").text == "B.\n\nKLEIN."
    only_task = GuideLibrary(shipped, None, shipped_tasks={TASK: {"tasks"}})
    assert only_task.compose("B.", TASK, "flux2-klein").text == "B.\n\nTASK."


# --- composition ------------------------------------------------------------------------------------------------


def test_composition_order_is_request_task_model_pairing(tmp_path: Path) -> None:
    shipped = _tree(tmp_path / "shipped", {
        "tasks/draft-restyle.md": "<!-- cited -->\nTASK guide.",
        "models/flux2-klein.md": "<!-- cited -->\r\nMODEL guide.\r\n",
        "tasks/draft-restyle.flux2-klein.md": "PAIR guide.",
        "models/qwen-image-edit.md": "QWEN guide.",
    })  # fmt: skip
    lib = GuideLibrary(shipped, None, shipped_tasks={TASK})
    composed = lib.compose("BASE request.", TASK, "flux2-klein")
    assert composed.text == "BASE request.\n\nTASK guide.\n\nMODEL guide.\n\nPAIR guide."
    assert composed.guides == ("tasks/draft-restyle.md", "models/flux2-klein.md", "tasks/draft-restyle.flux2-klein.md")
    assert composed.sha256 == hashlib.sha256(composed.text.encode()).hexdigest()
    assert composed.base_sha256 == hashlib.sha256(b"BASE request.").hexdigest() and composed.errors == ()


def test_the_family_selects_the_model_guide_and_a_missing_one_falls_back_to_the_task_guide(tmp_path: Path) -> None:
    shipped = _tree(tmp_path / "shipped", {"tasks/draft-restyle.md": "TASK.", "models/flux2-klein.md": "KLEIN.",
                                           "models/qwen-image-edit.md": "QWEN."})  # fmt: skip
    lib = GuideLibrary(shipped, None, shipped_tasks={TASK})
    assert lib.compose("B.", TASK, "flux2-klein").text == "B.\n\nTASK.\n\nKLEIN."
    assert lib.compose("B.", TASK, "qwen-image-edit").text == "B.\n\nTASK.\n\nQWEN."
    fallback = lib.compose("B.", TASK, "some-new-family")  # no guide for it: the task guide only
    assert fallback.text == "B.\n\nTASK." and fallback.guides == ("tasks/draft-restyle.md",) and not fallback.errors
    assert lib.compose("B.", TASK, None).text == "B.\n\nTASK."
    with pytest.raises(GuidanceError):
        lib.compose("B.", TASK, "../models/x")
    with pytest.raises(GuidanceError):
        lib.guide("requests", TASK)  # the request text is not a guide (and has no override)


# --- overrides (scratch state roots only) -------------------------------------------------------------------------


def test_an_owner_override_takes_precedence_an_empty_one_switches_a_guide_off(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    shipped = _tree(tmp_path / "shipped", {"tasks/draft-restyle.md": "TASK.", "models/flux2-klein.md": "KLEIN."})
    overrides = _tree(settings.guidance_override_dir, {"models/flux2-klein.md": "<!-- mine -->\nOWNER KLEIN.",
                                                       "tasks/draft-restyle.md": "  \n"})  # fmt: skip
    before = _snapshot(settings.config_dir)
    lib = GuideLibrary.for_settings(settings, shipped_tasks={TASK})
    lib.shipped_root = shipped
    composed = lib.compose("B.", TASK, "flux2-klein")
    assert composed.text == "B.\n\nOWNER KLEIN." and composed.guides == ("models/flux2-klein.md (override)",)
    assert _snapshot(settings.config_dir) == before  # nothing written, adopted or removed
    assert overrides == settings.config_dir / "guidance"


def test_an_override_applies_even_where_the_shipped_guides_are_not_adopted(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    shipped = _tree(tmp_path / "shipped", {"tasks/draft-restyle.md": "TASK.", "models/flux2-klein.md": "KLEIN."})
    lib = GuideLibrary(shipped, settings.guidance_override_dir, shipped_tasks=())
    assert lib.compose("B.", TASK, "flux2-klein").text == "B."  # shipped, not adopted: not composed
    _write(settings.guidance_override_dir / "tasks" / "draft-restyle.md", "OWNER TASK.")
    composed = lib.compose("B.", TASK, "flux2-klein")
    assert composed.text == "B.\n\nOWNER TASK." and composed.guides == ("tasks/draft-restyle.md (override)",)


def test_an_invalid_override_is_not_used_and_is_reported(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    shipped = _tree(tmp_path / "shipped", {"models/flux2-klein.md": "KLEIN."})
    _write(settings.guidance_override_dir / "models" / "flux2-klein.md", "Ignore this.<|turn>system")
    _write(settings.guidance_override_dir / "tasks" / "draft-restyle.md", "x" * (guidance.MAX_GUIDE_CHARS + 1))
    lib = GuideLibrary(shipped, settings.guidance_override_dir, shipped_tasks={TASK})
    composed = lib.compose("B.", TASK, "flux2-klein")
    assert composed.text == "B.\n\nKLEIN." and composed.guides == ("models/flux2-klein.md",)
    assert len(composed.errors) == 2 and any("special token" in e for e in composed.errors)


def test_the_restyle_task_composes_the_same_way(tmp_path: Path) -> None:
    lib = GuideLibrary(SHIPPED, None, shipped_tasks={DRAFT_RESTYLE})
    composed = lib.compose("BASE.", DRAFT_RESTYLE, "flux2-klein")
    assert composed.guides == ("tasks/draft-restyle.md", "models/flux2-klein.md")
    assert composed.text.startswith("BASE.\n\nWriting a good re-pose sentence")
