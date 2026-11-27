"""Post-S13 W1: typed lines the application applies, the description shown once, and the constant sentences."""

from pathlib import Path

import pytest

from i_am_the_director_now.steering.director import (
    ACTION_ONLY,
    CHANGED_LIGHT,
    CHANGED_LOOK,
    NEW_PERSON,
    SCENE_DESCRIPTION_HEADER,
    STATIC_CAMERA,
    AnchorRef,
    Director,
    GuardRejected,
    apply_typed_line,
    closing_sentence,
    continuation_task_text,
    direction_notes,
    note_lines,
    opening_task_text,
    split_typed_lines,
    with_constants,
)
from i_am_the_director_now.steering.llama_server import solid_png
from i_am_the_director_now.steering.scene_context import SceneContext

from .test_director import BUNDLE, FakeTransport, prompts  # noqa: F401  (the prompts fixture)

MAN = "The man has short dark hair and wears a green sweater."
WOMAN = "The woman has blonde hair and wears a red shirt."
ROOM = "A quiet room with a wooden table and a window on the right wall."
TWO = f"{MAN} {WOMAN} {ROOM}"
GREEN = "A woman in a green coat walks in from the left and sets a teapot on the table."


@pytest.fixture
def png(tmp_path: Path) -> Path:
    path = tmp_path / "frame.png"
    path.write_bytes(solid_png(8, 8, (90, 80, 70)))
    return path


# --- applying a typed line to the description ---------------------------------------------------------------------


def test_a_new_person_goes_after_the_people_and_before_the_place() -> None:
    assert apply_typed_line(TWO, 2, NEW_PERSON, "a girl in a yellow raincoat") == (
        f"{MAN} {WOMAN} A girl in a yellow raincoat. {ROOM}", 3)
    assert apply_typed_line(ROOM, 0, NEW_PERSON, "A woman in a green coat.") == (f"A woman in a green coat. {ROOM}", 1)
    assert apply_typed_line(TWO, None, NEW_PERSON, "a girl") == (f"{TWO} A girl.", None)  # unknown count: at the end
    labelled = f"Anna: {WOMAN[:-1]}. Setting (Kitchen): {ROOM}"
    assert apply_typed_line(labelled, 1, NEW_PERSON, "a man in a hat") == (
        f"Anna: {WOMAN[:-1]}. A man in a hat. Setting (Kitchen): {ROOM}", 2)


def test_a_changed_look_replaces_that_persons_sentence_only() -> None:
    hat = "The woman has blonde hair and wears a red shirt and a yellow hat."
    assert apply_typed_line(TWO, 2, CHANGED_LOOK, hat) == (f"{MAN} {hat} {ROOM}", 2)
    coat = "The man has short dark hair and wears a long black coat."
    assert apply_typed_line(TWO, 2, CHANGED_LOOK, coat) == (f"{coat} {WOMAN} {ROOM}", 2)
    assert apply_typed_line(ROOM, 0, CHANGED_LOOK, coat) == (None, 0)  # nobody to change
    assert apply_typed_line(f"Anna: {WOMAN}", 1, CHANGED_LOOK, hat, labelled=True) == (None, 1)  # never rewritten


def test_a_changed_light_replaces_the_place() -> None:
    dusk = "A quiet room with a wooden table, lit only by a dim blue evening light."
    assert apply_typed_line(TWO, 2, CHANGED_LIGHT, dusk) == (f"{MAN} {WOMAN} {dusk}", 2)
    assert apply_typed_line(f"{ROOM} The light is warm.", 0, CHANGED_LIGHT, dusk) == (dusk, 0)


@pytest.mark.parametrize("line", ["", "x", "a { b }", "<|turn> a man", "a " * 300])
def test_an_unusable_line_changes_nothing(line: str) -> None:
    assert apply_typed_line(TWO, 2, NEW_PERSON, line) == (None, 2)


# --- splitting the typed lines off the reply ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("reply", "typed", "action"),
    [
        (f"New person: a woman in a green coat\n\n{GREEN}", ((NEW_PERSON, "a woman in a green coat"),), GREEN),
        (f"New person: A woman in a green coat. {GREEN}", ((NEW_PERSON, "A woman in a green coat."),), GREEN),
        (f"**Changed look:** {WOMAN}\n{GREEN}", ((CHANGED_LOOK, WOMAN),), GREEN),
        (f"{ROOM} New person: a woman\n\n{GREEN}", ((NEW_PERSON, "a woman"),), f"{ROOM} {GREEN}"),  # after an echo
        (f"New person: a woman\nChanged light: {ROOM}\n\n{GREEN}",
         ((NEW_PERSON, "a woman"), (CHANGED_LIGHT, ROOM)), GREEN),
        (GREEN, (), GREEN),
    ],
)  # fmt: skip
def test_typed_lines_are_split_off_and_their_labels_never_reach_the_action(reply, typed, action) -> None:
    assert split_typed_lines(reply) == (typed, action)


def test_a_typed_line_that_cannot_be_split_is_rejected() -> None:
    with pytest.raises(GuardRejected, match="typed_line"):
        split_typed_lines("New person: a woman in a green coat walks in")


# --- the notes and the task texts ---------------------------------------------------------------------------------


def test_the_notes_ask_for_the_line_the_direction_needs() -> None:
    assert note_lines(GREEN) == {NEW_PERSON}
    assert note_lines("she puts on a yellow hat") == {CHANGED_LOOK}
    assert note_lines("the lights dim to a warm glow") == {CHANGED_LIGHT}
    assert note_lines("the lights dim to a warm glow", opening=True) == set()  # a seed prompt keeps the setting
    assert note_lines("she smiles") == set()
    assert '"New person:"' in direction_notes(GREEN, 0) and "Nobody is in this scene" not in direction_notes(GREEN, 0)
    assert '"New person:"' in direction_notes(GREEN, 0, opening=True)
    camera = direction_notes("The camera slowly pulls back.", 0)
    assert "A camera move changes nothing about the people or the place" in camera and "Nobody is in" in camera


def test_the_opening_shows_the_description_first_and_asks_for_the_action_alone() -> None:
    task = opening_task_text(ROOM, seed_prompt="Dust drifts in the light.", people=0)
    assert task.startswith(f"## Current task: opening mode\n{SCENE_DESCRIPTION_HEADER}\n{ROOM}\n\n")
    assert task.count(ROOM) == 1 and ACTION_ONLY in task and task.index(ACTION_ONLY) < task.index("Nobody is in")
    assert "No fixed appearance description" in opening_task_text(None)


def test_the_continuation_shows_the_description_once() -> None:
    context = SceneContext(appearance=TWO, appearance_origin="observed", appearance_revision=1, appearance_people=2)
    task = continuation_task_text(context, None, "she smiles")
    assert task.count(TWO) == 1 and "The video model already has the fixed appearance description above." in task
    assert ACTION_ONLY in task
    composed = continuation_task_text(context, f"Anna: {WOMAN}", "she smiles", labelled=True, people=1)
    assert f"Anna: {WOMAN}" in composed and TWO not in composed and "the user's label" in composed


# --- the constant sentences ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("people", "appearance", "closing"),
    [
        (0, ROOM, "A lingering shot holds on the scene."),
        (1, f"{MAN} {ROOM}", "A lingering shot holds on the man."),
        (1, "A teenage girl wears a blue hoodie. " + ROOM, "A lingering shot holds on the teenage girl."),
        (2, TWO, "A lingering shot holds on them."),
        (None, TWO, "A lingering shot holds on them."),  # unknown: the description's own nouns
        (None, ROOM, "A lingering shot holds on the scene."),
        (None, None, "A lingering shot holds on the scene."),
    ],
)
def test_the_closing_names_the_typed_people(people, appearance, closing) -> None:
    assert closing_sentence(people, appearance) == closing


def test_the_constants_follow_the_action_and_a_move_drops_the_static_pair() -> None:
    action = "Dust drifts through the window light and settles on the table"
    assert with_constants(action, "dust drifts", 0, ROOM) == (
        f"{action}.", f"{action}. {STATIC_CAMERA} A lingering shot holds on the scene.")
    written = f"{action}. The camera holds a static frame. A lingering shot holds on the room."
    assert with_constants(written, "dust drifts", 0, ROOM)[0] == f"{action}."  # its own constants are removed
    moved = "The camera slowly pushes in toward the window as dust drifts in the light."
    assert STATIC_CAMERA not in with_constants(moved, "dust drifts", 0, ROOM)[1]  # a move the director wrote
    assert STATIC_CAMERA not in with_constants(action, "zoom in on the window", 0, ROOM)[1]  # a move asked for
    looks = "He turns his head and looks straight at the camera, smiling."
    assert STATIC_CAMERA in with_constants(looks, "he looks at the camera", 1, MAN)[1]  # the bare word is no move
    with pytest.raises(GuardRejected, match="constants_only"):
        with_constants("The camera holds a static frame. A lingering shot holds on the man.", "x", 1, MAN)


# --- end to end through the director -----------------------------------------------------------------------------


def test_a_requested_newcomer_enters_an_empty_scene_in_the_users_words(prompts, png) -> None:
    context = SceneContext(appearance=ROOM, appearance_origin="observed", appearance_revision=1, appearance_people=0)
    transport = FakeTransport(f"New person: a woman in a green coat\n\n{GREEN} Soft footsteps sound on the floor.")
    result = Director(transport, prompts, BUNDLE).resolve_direction(
        AnchorRef("a", png, 1), GREEN, context, prompts.current().sha256)  # fmt: skip
    assert result.enhanced and (result.appearance_origin, result.appearance_people) == ("requested", 1)
    assert result.appearance == f"A woman in a green coat. {ROOM}"
    assert result.action == f"{GREEN} Soft footsteps sound on the floor."
    assert result.prompt == (f"A woman in a green coat. {ROOM} {GREEN} Soft footsteps sound on the floor. "
                             f"{STATIC_CAMERA} A lingering shot holds on the woman.")  # fmt: skip
    task = transport.calls[0][0]["messages"][0]["content"]  # a continuation: the task in the system turn
    assert "Nobody is in this scene" not in task and '"New person:"' in task


def test_a_light_change_is_applied_to_the_place_and_keeps_the_count(prompts, png) -> None:
    context = SceneContext(appearance=TWO, appearance_origin="observed", appearance_revision=1, appearance_people=2)
    dusk = "A quiet room with a wooden table, lit by a dim blue evening light."
    action = "The light in the room slowly fades to a dim blue while the man and the woman sit still."
    result = Director(FakeTransport(f"Changed light: {dusk}\n\n{action}"), prompts, BUNDLE).resolve_direction(
        AnchorRef("a", png, 1), "the lights dim to a blue evening light", context, prompts.current().sha256)
    assert (result.appearance, result.appearance_people, result.appearance_origin) == (f"{MAN} {WOMAN} {dusk}", 2,
                                                                                         "requested")  # fmt: skip
    assert result.lighting_requested and result.prompt.endswith("A lingering shot holds on them.")


# --- post-S13 W1e: a typed line is a state, never an action ---------------------------------------------------------


@pytest.mark.parametrize(
    ("kind", "line", "state"),
    [
        (CHANGED_LOOK, "The man has a full white beard and wears glasses and puts on a bright red scarf.",
         "The man has a full white beard and wears glasses and wears a bright red scarf."),
        (CHANGED_LOOK, "The man has short dark hair and is putting on a yellow hat.",
         "The man has short dark hair and wears a yellow hat."),
        (CHANGED_LOOK, "He changes into a red jacket.", "He wears a red jacket."),
        (CHANGED_LOOK, "The man has short dark hair and takes off his sweater.",
         "The man has short dark hair and is without his sweater."),
        (CHANGED_LOOK, "The man wears a red scarf, and adjusts it around his neck.", "The man wears a red scarf."),
        (CHANGED_LOOK, "The man adjusts his scarf.", None),  # no state left
        (CHANGED_LOOK, MAN, MAN),  # a state stays as written
        (NEW_PERSON, "A woman in a green coat walks in from the left.", "A woman in a green coat."),
        (NEW_PERSON, "a woman in a green coat", "A woman in a green coat."),
        (CHANGED_LIGHT, "The room is bathed in a warm evening glow.", "The room is bathed in a warm evening glow."),
        (CHANGED_LIGHT, "The lights dim to a warm evening glow.", None),  # the change itself, not a state
        (CHANGED_LIGHT, "The light brown wall takes on a warm evening glow.",
         "The light brown wall has a warm evening glow."),  # sampled (default director): applied as the state
    ],
)  # fmt: skip
def test_the_applied_sentence_is_a_state(kind, line, state) -> None:
    from i_am_the_director_now.steering.director import _typed_sentence, state_sentence

    assert state_sentence(kind, _typed_sentence(line)) == state
    applied, _ = apply_typed_line(TWO, 2, kind, line)
    if state is None:
        assert applied is None  # the scene keeps its description
    else:
        assert state in applied and "puts on" not in applied and "walks" not in applied


def test_a_look_line_with_its_verb_never_reaches_later_prompts(prompts, png) -> None:
    context = SceneContext(appearance=f"{MAN} {ROOM}", appearance_origin="observed", appearance_revision=1,
                           appearance_people=1)  # fmt: skip
    line = "The man has short dark hair and wears a green sweater and puts on a bright red scarf."
    action = "The man lifts a bright red scarf and wraps it around his neck."
    result = Director(FakeTransport(f"Changed look: {line}\n\n{action}"), prompts, BUNDLE).resolve_direction(
        AnchorRef("a", png, 1), "He puts on a bright red scarf.", context, prompts.current().sha256)
    assert result.appearance == ("The man has short dark hair and wears a green sweater and wears a bright red scarf. "
                                 f"{ROOM}")  # fmt: skip
    assert result.appearance_origin == "requested" and "puts on" not in result.appearance
