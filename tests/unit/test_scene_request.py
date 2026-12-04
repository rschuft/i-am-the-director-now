"""A direction is two requests (post-S13 W24, the Owner's decision: "That's fine if two is needed to successfully direct
the movie").

W23's GPU smoke: with one request writing the prompt and the scene description, the director described two helpers
identically and LTX removed both when "one of them leaves". Now the first request writes the prompt (``Changes:`` and
``Prompt:``; the guidance makes the prompt say how each newcomer looks), and, when its Changes line names anything or
the scene has no description yet, a second, short request writes the scene description as that prompt leaves it, from
the previous description, the frame, the Cast and the prompt. Only the forms are read: nothing here checks what the
description or the prompt says. The real :class:`Director` over scripted transports.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from i_am_the_director_now.steering.director import (
    DESCRIBE_SCENE_TEXT,
    DIRECTION_MAX_TOKENS,
    EMPTY_SCENE_NOTE,
    ENHANCEMENT_FAILED,
    NO_DESCRIPTION,
    NO_CAST_SCENE_NOTE,
    NO_PREVIOUS,
    PREVIOUS_HEADER,
    REPLY_FORM_LABELS,
    REPLY_NOTE,
    SCENE_MAX_TOKENS,
    SCENE_REPLY_NOTE,
    SCENE_TASK_HEADING,
    SCENE_USER_LABEL,
    AnchorRef,
    Director,
    DirectorReference,
    MemoryDescriptionCache,
    guard_description,
    parse_prompt_reply,
)
from i_am_the_director_now.steering.llama_server import ChatReply, LlamaRequestTimeout, LlamaServerError
from i_am_the_director_now.steering.prompts import DIRECTOR_SYSTEM, PromptCatalog
from i_am_the_director_now.steering.scene_context import SceneBeat, SceneContext

from .director_replies import CAFE, PROMPT, WOMAN, description, reply
from .test_director import BUNDLE, FakeTransport, is_scene_request, png, prompts  # noqa: F401  (the fixtures)
from .test_references import _png

SYSTEM = Path(__file__).resolve().parents[2] / "config" / "director.system.default.md"
MAN = "A man with short grey hair in a green jacket stands on the left of the table."
GIRL = "A woman with a black ponytail in a yellow dress stands on the right of the table."
HELPERS = "two helpers walk into the scene from out of frame"
HELPERS_PROMPT = (
    "A woman with long dark hair in a light grey hooded parka sits at a round wooden table in a dim cafe. A man with "
    "short grey hair in a green jacket walks in from the left, and a woman with a black ponytail in a yellow dress "
    "walks in from the right. They stop on either side of the table. The camera holds still and the framing stays as "
    "in the first frame. Soft footsteps sound on the wooden floor."
)


def _prompt_only(prompt: str = PROMPT, changes: str = "none") -> str:
    return f"Changes: {changes}\nPrompt: {prompt}"


def _context(appearance: str | None = description(), people: int | None = 1) -> SceneContext:
    return SceneContext(epoch=1, context_revision=5, anchor_revision=4, appearance=appearance or "",
                        appearance_origin="observed" if appearance else None, appearance_revision=1 if appearance else None,
                        appearance_people=people if appearance else None)  # fmt: skip


def _direct(transport, prompts, png, words: str = HELPERS, context: SceneContext | None = None, **kw):  # noqa: ANN001, ANN003, ANN202, F811
    return Director(transport, prompts, BUNDLE).resolve_direction(
        AnchorRef("anchor_000004", png, 4), words, _context() if context is None else context,
        prompts.current().sha256, **kw)  # fmt: skip


# --- the second request ----------------------------------------------------------------------------------------------


def test_a_direction_that_changes_the_scene_asks_for_the_description_in_a_second_short_request(
        prompts, tmp_path, png) -> None:  # noqa: F811
    wren, wren_sha = _png(tmp_path / "wren.png", (240, 200, 40))
    cast = "People: 1\nA young woman with curly red hair, wearing round glasses and a yellow raincoat.\nPlace: A wall."

    class Script(FakeTransport):
        def chat(self, payload, timeout_s):  # noqa: ANN001, ANN201
            if "Task: " in payload["messages"][1]["content"][1]["text"]:  # the Cast picture's description request
                self.calls.append((payload, timeout_s))
                return ChatReply(cast, "stop", {}, 1)
            return super().chat(payload, timeout_s)

    transport = Script(_prompt_only(HELPERS_PROMPT, "people"), scenes=[description((WOMAN, MAN, GIRL))])
    references = (DirectorReference(1, "subject", "Wren", wren, wren_sha, face_only=True),)
    result = _direct(transport, prompts, png, references=references, descriptions=MemoryDescriptionCache())
    first, second = transport.calls[-2][0], transport.calls[-1][0]
    assert not is_scene_request(first) and is_scene_request(second)
    assert first["max_tokens"] == DIRECTION_MAX_TOKENS and second["max_tokens"] == SCENE_MAX_TOKENS
    assert first["messages"][0]["content"].endswith(REPLY_NOTE)
    # The system prompt alone (the cached prefix every director request shares), then the frame, then the task.
    system, user = second["messages"]
    assert system["content"] == prompts.current().text
    assert user["content"][0]["image_url"] == first["messages"][1]["content"][0]["image_url"]  # the same frame
    text = user["content"][1]["text"]
    assert text.startswith("## Current task: scene description\nThe attached image is the last frame of the scene so far")
    # The previous description, the Cast (Face only named, her picture's clothing never), then the prompt just written.
    assert f"{PREVIOUS_HEADER}\n{description()}" in text and "Wren: A young woman with curly red hair" in text
    assert "raincoat" not in text and "Face only: Wren." in text and SCENE_REPLY_NOTE in text
    assert NO_CAST_SCENE_NOTE not in text  # #117: a scene with a Cast gets the Cast, not the note
    assert text.endswith(f"{SCENE_REPLY_NOTE}\n\n{SCENE_USER_LABEL}: {HELPERS_PROMPT}")
    # Not the user's words or the recent directions: the prompt is what the description follows.
    assert HELPERS not in text and "requested" not in text
    # The result: the prompt request's prompt, the scene description request's description, requested by it.
    assert result.enhanced and result.prompt == HELPERS_PROMPT and result.changes == ("people",)
    assert result.appearance == description((WOMAN, MAN, GIRL)) and result.appearance_people == 3
    assert result.appearance_origin == "requested"
    assert (result.timings.replies, result.timings.description_replies) == (1, 1)
    assert result.timings.description_ms is not None and result.timings.description_ms <= result.timings.total_ms


def test_a_direction_that_changes_nothing_is_one_request_and_keeps_the_description_exactly(prompts, png) -> None:  # noqa: F811
    transport = FakeTransport(_prompt_only(PROMPT), scenes=[])
    result = _direct(transport, prompts, png, "she smiles")
    assert len(transport.calls) == 1 and result.prompt == PROMPT
    assert (result.appearance, result.appearance_origin, result.appearance_people) == (description(), "kept", 1)
    assert result.timings.description_ms is None and result.timings.description_replies is None


# A scene started from a picture alone: the frame as the first direction's describe request sees it (made up).
FRAME = "People: 1\nA man with short grey hair in a green jacket stands by a window.\nPlace: A bright kitchen in morning light."


def _user_text(call: tuple[dict, float]) -> str:
    return call[0]["messages"][1]["content"][-1]["text"]


def test_a_scene_without_a_description_yet_asks_for_it_even_when_nothing_changes(prompts, png) -> None:  # noqa: F811
    """A picture-only start: the frame is described first (#111), and the first direction's scene description request
    writes the first stored description from that one, the Cast and the prompt, also when nothing changes."""
    transport = FakeTransport(FRAME, _prompt_only(PROMPT), scenes=[description()])
    result = _direct(transport, prompts, png, "she smiles", context=_context(None))
    assert len(transport.calls) == 3 and is_scene_request(transport.calls[-1][0])
    assert f"{PREVIOUS_HEADER}\n{guard_description(FRAME)[2]}" in _user_text(transport.calls[-1])
    assert NO_DESCRIPTION in transport.calls[1][0]["messages"][0]["content"]  # the prompt request is as before
    assert (result.appearance, result.appearance_origin, result.appearance_people, result.changes) == (
        description(), "observed", 1, ())  # fmt: skip


EXIT_PROMPT = (
    "A woman with long dark hair in a light grey hooded parka sits at a round wooden table in a dim cafe. She stands "
    "up and walks out of the frame to the right. The camera holds still and the framing stays as in the first frame. "
    "A chair scrapes on the wooden floor."
)


@pytest.mark.parametrize("appearance", [description(), None], ids=["with a description", "from a picture alone"])
def test_the_scene_request_says_the_frame_is_the_shots_start_and_the_count_is_its_end(prompts, png,
                                                                                       appearance) -> None:  # noqa: F811
    """#106: the attached frame is the shot's FIRST frame. Told only to start from the people it shows, the director
    still counted a person the prompt had taken out of the frame (People: 1 after 6 of 6 exits from a picture alone),
    and the next direction was told to keep that person in frame. The request now says what the frame is and what the
    count is; the count stays the director's own, stored as its reply typed it."""
    first = () if appearance else (FRAME,)  # a picture alone: its frame is described first (#111)
    transport = FakeTransport(*first, _prompt_only(EXIT_PROMPT, "people"), scenes=[description(())])
    result = _direct(transport, prompts, png, "she leaves", context=_context(appearance))
    text = _user_text(transport.calls[-1])
    assert is_scene_request(transport.calls[-1][0])
    assert '"People:" counts the people still in view at the end of the prompt, not the people in the image.' in text
    assert text.endswith(f"{SCENE_USER_LABEL}: {EXIT_PROMPT}")
    assert (result.appearance, result.appearance_people, result.changes) == (description(()), 0, ("people",))


def test_a_scene_from_a_picture_alone_describes_its_frame_first_and_the_scene_request_changes_that(prompts,
                                                                                                    png) -> None:  # noqa: F811
    """#111: from a picture alone (no description yet), the scene description request had to write the scene from
    the frame, which still shows a person the prompt then takes out, and the prompt in one reply: it kept that person
    in about half the exits (held-out exits: 12 of 20 dropped), while given a description to change it drops them (20
    of 20). So the frame is described first, as an opening's upload is, with the same image, and that description is
    the scene before the shot; the prompt request is sent as before."""
    transport = FakeTransport(FRAME, _prompt_only(EXIT_PROMPT, "people"), scenes=[description(())])
    result = _direct(transport, prompts, png, "he leaves", context=_context(None))
    describe, ask, scene = transport.calls
    assert _user_text(describe).endswith(f"Task: {DESCRIBE_SCENE_TEXT}")
    assert describe[0]["messages"][1]["content"][0] == ask[0]["messages"][1]["content"][0]  # the same frame
    assert not is_scene_request(ask[0]) and NO_DESCRIPTION in ask[0]["messages"][0]["content"]
    text = _user_text(scene)
    assert f"{PREVIOUS_HEADER}\n{guard_description(FRAME)[2]}" in text and NO_PREVIOUS not in text
    assert (result.appearance, result.appearance_origin, result.appearance_people) == (description(()), "requested", 0)


def test_a_frame_that_cannot_be_described_leaves_the_scene_request_as_before(prompts, png) -> None:  # noqa: F811
    """#111: when the frame's describe request fails, the scene description request is sent without a description
    before the shot (NO_PREVIOUS), as it was before the frame was described first."""
    transport = FakeTransport(LlamaServerError("HTTP 500"), _prompt_only(EXIT_PROMPT, "people"),
                              scenes=[description(())])  # fmt: skip
    result = _direct(transport, prompts, png, "he leaves", context=_context(None))
    text = _user_text(transport.calls[-1])
    assert is_scene_request(transport.calls[-1][0]) and NO_PREVIOUS in text
    assert "The attached image is the shot's first frame, before the prompt's action" in text
    assert (result.enhanced, result.appearance, result.appearance_people) == (True, description(()), 0)


def test_a_light_change_is_requested_by_the_second_reply(prompts, png) -> None:  # noqa: F811
    dim = "A dim cafe with a round wooden table in blue evening light."
    transport = FakeTransport(_prompt_only(PROMPT, "light"), scenes=[description(place=dim)])
    result = _direct(transport, prompts, png, "the lights dim to evening")
    assert result.changes == ("light",)
    assert (result.appearance, result.appearance_origin) == (description(place=dim), "requested")


LOOK_PROMPT = (
    "A woman with long dark hair in a light grey hooded parka sits at a round wooden table in a dim cafe. She takes a "
    "yellow knitted scarf from the chair and winds it around her neck. The camera holds still and the framing stays "
    "as in the first frame. Wool rustles softly."
)


def test_the_scene_request_says_each_person_still_in_view_is_written_with_their_look_at_the_end(prompts,
                                                                                               png) -> None:  # noqa: F811
    """#109: a look named in the words reached the prompt and its Changes line (look, 30 of 30), but the scene
    description request copied the person's sentence from before the shot or from the prompt's first sentence (which
    shows the start of the shot): the change reached the stored description in 2 of 20 held-out looks. Its task text
    now says that only the people still in view get a sentence, each with their look once the action is over."""
    worn = "A woman with long dark hair wears a light grey hooded parka and a yellow knitted scarf."
    transport = FakeTransport(_prompt_only(LOOK_PROMPT, "look"), scenes=[description((worn,))])
    result = _direct(transport, prompts, png, "she puts on a yellow scarf")
    text = _user_text(transport.calls[-1])
    assert is_scene_request(transport.calls[-1][0]) and SCENE_REPLY_NOTE in text
    assert ("Only the people still in view get a sentence, each with their look once the prompt's action is over: "
            "what the action changes in their clothing, hair or appearance is written as it then is, without the "
            "action, and not as the prompt's first sentence shows them at the start.") in text
    assert '"People:" counts the people still in view at the end of the prompt' in text  # #106's sentence stays
    assert (result.changes, result.appearance, result.appearance_origin) == (("look",), description((worn,)),
                                                                             "requested")  # fmt: skip


def test_the_scene_request_of_a_scene_without_a_cast_says_that_nobody_in_it_has_a_name(prompts,
                                                                                     png) -> None:  # noqa: F811
    """#117: without a Cast, a scene description reply put a label before a person's sentence ("The woman:") in 1
    of 4 replies on the CPU director: the system prompt spells out the Cast's "name, a colon" form, and nothing told
    the request that the scene has no Cast. Its task text now says so where the Cast would be; the prompt request
    does not get it."""
    transport = FakeTransport(_prompt_only(LOOK_PROMPT, "look"), scenes=[description()])
    _direct(transport, prompts, png, "she puts on a yellow scarf")
    scene = transport.calls[-1]
    text = _user_text(scene)
    assert is_scene_request(scene[0]) and f"{NO_CAST_SCENE_NOTE}\n\n{SCENE_REPLY_NOTE}" in text
    assert NO_CAST_SCENE_NOTE == ("Cast: none. Nobody in this scene has a name, so no person's sentence has a name or "
                                  "a label before it.")
    first = transport.calls[0][0]
    assert not is_scene_request(first)
    assert all(NO_CAST_SCENE_NOTE not in (part["text"] if isinstance(part, dict) else part)
               for message in first["messages"]
               for part in (message["content"] if isinstance(message["content"], list) else [message["content"]])
               if not isinstance(part, dict) or part.get("type") == "text")  # fmt: skip


# --- failures: one retry each, then the plain fallback ----------------------------------------------------------------


def test_a_malformed_description_reply_is_asked_for_once_more_with_the_same_request(prompts, png) -> None:  # noqa: F811
    transport = FakeTransport(_prompt_only(HELPERS_PROMPT, "people"),
                              scenes=[_prompt_only(HELPERS_PROMPT), description((WOMAN, MAN, GIRL))])  # fmt: skip
    result = _direct(transport, prompts, png)
    assert transport.calls[1][0] == transport.calls[2][0] and len(transport.calls) == 3
    assert result.enhanced and result.appearance == description((WOMAN, MAN, GIRL))
    assert result.timings.description_replies == 2


@pytest.mark.parametrize("scenes", [
    ["Two helpers stand by the table.", "Two helpers stand by the table."],  # no form, twice
    [LlamaRequestTimeout("slow")],
])  # fmt: skip
def test_a_failed_description_request_fails_the_direction_plainly(prompts, png, scenes) -> None:  # noqa: F811
    """Never a prompt without the scene it leaves: the literal words go to LTX and the scene keeps its description."""
    transport = FakeTransport(_prompt_only(HELPERS_PROMPT, "people"), scenes=scenes)
    result = _direct(transport, prompts, png)
    assert not result.enhanced and result.diagnostic == ENHANCEMENT_FAILED
    assert result.failure_reason == ("timeout" if len(scenes) == 1 else "guard: reply_form: no People line")
    assert result.prompt == HELPERS and result.changes == ()
    assert (result.appearance, result.appearance_origin, result.appearance_people) == (description(), "kept", 1)


# --- the forms ---------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("content", [
    f"Changes: people\nPrompt: {PROMPT}\nPeople: 2\n{WOMAN}\n{MAN}\nPlace: {CAFE}",  # W23b's one-request order
    f"Changes: people\nPrompt: {PROMPT}\nScene description:\nPeople: 2\n{WOMAN}\n{MAN}\nPlace: {CAFE}",
    reply(persons=(WOMAN, MAN), changes="people"),  # W22's: the description, then the prompt last
    f"Prompt: {PROMPT}\nChanges: people",  # the Changes line after the prompt
])  # fmt: skip
def test_a_prompt_reply_that_still_carries_a_description_is_read_by_its_prompt(content) -> None:
    parsed = parse_prompt_reply(content)
    assert parsed.prompt == PROMPT and parsed.changes == ("people",) and parsed.scene is None


def test_a_description_answered_in_the_prompt_first_order_is_taken_by_its_description_part() -> None:
    text, people, stored = guard_description(f"Changes: none\nPrompt: {PROMPT}\nPeople: 1\n{WOMAN}\nPlace: {CAFE}")
    assert (text, people, stored) == (f"{WOMAN} {CAFE}", 1, description())


def test_the_shipped_guidance_has_both_forms() -> None:
    text = SYSTEM.read_text(encoding="utf-8")

    def labels(part: str) -> list[str]:
        return [line.split(":", 1)[0] for line in part.split("\n- ", 1)[0].splitlines()
                if line.split(":", 1)[0] in ("Changes", "Prompt", "People", "Place")]  # fmt: skip

    assert labels(text.split("## Reply form", 1)[1]) == ["Changes", "Prompt"]
    scene = text.split(f"{SCENE_TASK_HEADING}\n", 1)[1]
    assert labels(scene) == ["People", "Place"]
    assert "as it stands at the\nend of that prompt" in scene
    assert SCENE_TASK_HEADING in REPLY_FORM_LABELS and f"\n{SCENE_TASK_HEADING}\n" in text


# --- an edit written for one request ------------------------------------------------------------------------------------


def _one_request_edit(order: str) -> str:
    """A saved edit of the W22 or W23b guidance: every reply label, but no scene description task."""
    form = {"w23b": "Changes: none\nPrompt: The full video prompt.\nPeople: 1\nOne sentence per person.\nPlace: The place.",
            "w22": "Changes: none\nPeople: 1\nOne sentence per person.\nPlace: The place.\nPrompt: The full video prompt."}
    return f"# My director\n\n## Reply form\n{form[order]}\n\nKeep every action slow."


@pytest.mark.parametrize("order", ["w23b", "w22"])
def test_a_saved_edit_written_for_one_request_is_kept_and_not_used(tmp_path, order) -> None:
    """It asks for the description in the prompt reply and has no scene description task for the second request:
    the new default is used, the edit stays on disk exactly as saved until the user restores the original."""
    config = tmp_path / "config"
    config.mkdir()
    edit = config / "director.system.md"
    edit.write_text(_one_request_edit(order), encoding="utf-8")
    saved = hashlib.sha256(edit.read_bytes()).hexdigest()
    catalog = PromptCatalog.open(config, SYSTEM)
    loader = catalog.loader(DIRECTOR_SYSTEM)
    assert loader.current().is_default and loader.outdated
    view = catalog.view(DIRECTOR_SYSTEM)
    assert (view["edited"], view["outdated"], view["outdated_text"]) == (True, True, _one_request_edit(order))
    assert view["text"] == view["default_text"] and SCENE_TASK_HEADING in view["required"]
    assert hashlib.sha256(edit.read_bytes()).hexdigest() == saved  # never rewritten or removed
    assert loader.restore().is_default and not edit.exists()  # the user's click removes it


# --- the prompt request of a scene nobody is in (#110) -----------------------------------------------------------------

EMPTY_ROOM = "People: 0\nPlace: A small kitchen with a white table under a window in grey morning light."


@pytest.mark.parametrize(("appearance", "people", "told"), [
    (EMPTY_ROOM, 0, True),
    (description(), 1, False),
], ids=["nobody in the scene", "a person in the scene"])
def test_the_prompt_request_of_a_scene_nobody_is_in_says_so(prompts, png, appearance, people, told) -> None:  # noqa: F811
    """#110: after everyone had left (People: 0), a direction that asks for no action got a prompt with a new person in
    15 of 48 held-out samples, mostly the last direction played again. The prompt request of such a scene now says
    that nobody is in it, that a person the recent directions name has left, and that nobody comes in unless the
    user's words bring someone in. Only then: the same note for every scene shifted the exit prompts of scenes with
    people, so their prompt request is as before."""
    beats = (SceneBeat(3, "She leaves the scene.", "committed"),)
    context = SceneContext(epoch=1, context_revision=5, anchor_revision=4, appearance=appearance,
                           appearance_origin="requested", appearance_revision=3, appearance_people=people,
                           recent_beats=beats)  # fmt: skip
    transport = FakeTransport(_prompt_only(PROMPT), scenes=[])
    result = _direct(transport, prompts, png, "a quiet moment passes", context=context)
    task = transport.calls[0][0]["messages"][0]["content"]
    assert (EMPTY_SCENE_NOTE in task) is told and ("Nobody is in the scene now" in task) is told
    assert EMPTY_SCENE_NOTE == ("Nobody is in the scene now (the scene description has People: 0): the shot shows the "
                                "place alone, and a person the recent directions name has left. Nobody comes in unless "
                                "the user's words bring someone in.")
    assert NO_DESCRIPTION not in task and len(transport.calls) == 1  # nothing changes: one request, as before
    assert (result.appearance, result.appearance_origin, result.appearance_people) == (appearance, "kept", people)
