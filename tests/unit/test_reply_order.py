"""The reply form's order (post-S13 W23b): the Prompt first, then the scene description as it stands at its end.

W23's smoke: with the description written before the prompt, the director removed one helper from the description
and then wrote the other one leaving in the prompt, so the stored scene contradicted what the video model was told. The
reply form now asks for the prompt first and the description after it. The parser reads both orders, so a saved edit of
the system prompt written in W22's order (it keeps every label) still works. Only the form is read: nothing here checks
what the description or the prompt says.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from i_am_the_director_now.steering.director import REPLY_NOTE, guard_description, parse_direction_reply
from i_am_the_director_now.steering.prompts import DIRECTOR_SYSTEM, PromptCatalog

from .director_replies import CAFE, PROMPT, WOMAN, description, reply

SYSTEM = Path(__file__).resolve().parents[2] / "config" / "director.system.default.md"
MAN = "A man with short dark hair in a blue shirt stands on the left of the table."


def _prompt_first(prompt: str = PROMPT, persons: tuple[str, ...] = (WOMAN,), place: str = CAFE,
                  changes: str = "none", heading: str = "") -> str:  # fmt: skip
    return "\n".join([f"Changes: {changes}", f"Prompt: {prompt}", *([heading] if heading else []),
                      f"People: {len(persons)}", *persons, f"Place: {place}"])  # fmt: skip


@pytest.mark.parametrize("persons", [(WOMAN,), (WOMAN, MAN), ()])
def test_a_reply_with_the_prompt_first_is_read_as_the_same_reply(persons) -> None:
    new = parse_direction_reply(_prompt_first(persons=persons, changes="people"))
    old = parse_direction_reply(reply(persons=persons, changes="people"))  # W22's order still reads
    assert new == old
    assert new.prompt == PROMPT and "People" not in new.prompt and "Place" not in new.prompt
    assert new.scene.persons == persons and new.scene.place == CAFE and new.changes == ("people",)


def test_a_scene_description_heading_after_the_prompt_is_no_part_of_it() -> None:
    parsed = parse_direction_reply(_prompt_first(heading="Scene description:"))
    assert parsed.prompt == PROMPT and parsed.description == description()


def test_a_description_answered_in_the_new_order_is_taken_by_its_description_part() -> None:
    text, people, stored = guard_description(_prompt_first())
    assert (text, people, stored) == (f"{WOMAN} {CAFE}", 1, description())


def test_the_shipped_form_and_the_task_ask_for_the_prompt_first() -> None:
    text = SYSTEM.read_text(encoding="utf-8")
    form = text.split("## Reply form", 1)[1].split("\n- ", 1)[0]
    labels = [line.split(":", 1)[0] for line in form.splitlines() if line.split(":", 1)[0] in
              ("Changes", "Prompt", "People", "Place")]  # fmt: skip
    assert labels == ["Changes", "Prompt", "People", "Place"]
    assert "as it stands at\n  the end of that prompt" in text
    assert REPLY_NOTE.index("Prompt") < REPLY_NOTE.index("scene description")


def test_a_saved_edit_in_the_w22_order_is_still_used(tmp_path) -> None:
    """It keeps every label of the form, so it is no outdated edit: it is used as saved, and its replies read."""
    config = tmp_path / "config"
    config.mkdir()
    shipped = SYSTEM.read_text(encoding="utf-8")
    w22 = shipped.replace(
        "Changes: none\nPrompt: The full video prompt, one paragraph.\nPeople: 1\n",
        "Changes: none\nPeople: 1\n",
    ).replace("light.\n\n- \"Changes:\"", "light.\nPrompt: The full video prompt, one paragraph.\n\n- \"Changes:\"", 1)
    assert w22 != shipped and w22.index("People: 1") < w22.index("Prompt: The full")
    (config / "director.system.md").write_text(w22, encoding="utf-8")
    loader = PromptCatalog.open(config, SYSTEM).loader(DIRECTOR_SYSTEM)
    assert not loader.outdated and loader.current().text == w22.strip() and not loader.current().is_default
    assert parse_direction_reply(reply()).prompt == PROMPT
