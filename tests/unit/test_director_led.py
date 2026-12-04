"""W22: the director leads the prompt (the Owner's decision of 2026-11-27).

"Why is the app gating what the model will attempt?" and "Why don't we provide the scene to the director as context and
let it decide the prompt based on guidance and context?": every direction (and every part of a split one) is one
request with the frame, the scene's description, the Cast (names, descriptions, Face only), the last few directions,
the user's words and the guidance; the reply is what changes, the updated description and the whole LTX prompt, sent as
written. The real :class:`Director` over scripted transports, and the real runtime over the fakes of
``test_scene_runtime.py`` for the split, redo and start again.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from i_am_the_director_now.domain.types import EpochStatus, Phase
from i_am_the_director_now.steering import split as splitting
from i_am_the_director_now.steering.director import (
    CAST_HEADER,
    CHANGE_KINDS,
    FACE_ONLY_NOTE,
    REPLY_FORM_LABELS,
    REPLY_NOTE,
    SCENE_USER_LABEL,
    AnchorRef,
    Director,
    DirectorReference,
    GuardRejected,
    MemoryDescriptionCache,
    parse_changes,
    parse_prompt_reply,
    parse_scene_reply,
)
from i_am_the_director_now.steering.llama_server import ChatReply
from i_am_the_director_now.steering.prompt_loader import PromptLoader, PromptRejected
from i_am_the_director_now.steering.prompts import DIRECTOR_SYSTEM, PromptCatalog
from i_am_the_director_now.steering.scene_context import SceneBeat, SceneContext
from tests.unit.director_replies import CAFE, PROMPT, WOMAN, description, reply

from .test_api import BASE, Rig
from .test_director import BUNDLE, FakeTransport, is_scene_request, png, prompts  # noqa: F401  (the fixtures)
from .test_references import _png
from .test_scene_runtime import TIMEOUT, ComposingDirector, Site, _published

REPO = Path(__file__).resolve().parents[2]
SYSTEM = REPO / "config" / "director.system.default.md"
HELPERS = "two helpers walk into the scene from out of frame"
HELPER_A = "A man in a grey work jacket carries a toolbox."
HELPER_B = "A woman in a blue apron carries a ladder."
HELPERS_PROMPT = (
    "A woman with long dark hair in a light grey hooded parka sits at a round wooden table in a dim cafe. Two helpers "
    "walk into the frame from the left: a man in a grey work jacket carrying a toolbox and a woman in a blue apron "
    "carrying a ladder. They stop beside the table and set their things down. The camera holds still and the framing "
    "stays as in the first frame. Soft footsteps and the clink of the toolbox fill the room."
)


def _context(appearance: str = description(), people: int | None = 1) -> SceneContext:
    beats = (SceneBeat(2, "she sits down", "committed"), SceneBeat(3, "she looks at the menu", "committed"),
             SceneBeat(4, "she smiles at the waiter's empty chair", "committed"))  # fmt: skip
    return SceneContext(epoch=1, context_revision=5, anchor_revision=4, recent_beats=beats, appearance=appearance,
                        appearance_origin="observed", appearance_revision=1, appearance_people=people)  # fmt: skip


# --- the context the director gets ---------------------------------------------------------------------------------


def test_a_direction_request_holds_the_frame_the_description_the_cast_the_recent_directions_and_the_words(
        prompts, tmp_path) -> None:  # noqa: F811
    wren, wren_sha = _png(tmp_path / "wren.png", (240, 200, 40))
    ben, ben_sha = _png(tmp_path / "ben.png", (40, 200, 240))
    anchor, _ = _png(tmp_path / "anchor.png", (9, 9, 9))
    cast = {wren_sha: "People: 1\nA young woman with curly red hair, wearing round glasses and a yellow raincoat.\n"
                      "Place: A grey wall.",
            ben_sha: "People: 1\nA man with a grey beard wears a white shirt.\nPlace: A studio."}  # fmt: skip

    class Script(FakeTransport):
        def chat(self, payload, timeout_s):  # noqa: ANN001, ANN201
            text = payload["messages"][1]["content"][1]["text"]
            if "Task: " in text:  # a Cast picture's description request
                import base64

                data = base64.b64decode(payload["messages"][1]["content"][0]["image_url"]["url"].split(",", 1)[1])
                self.calls.append((payload, timeout_s))
                return ChatReply(cast[hashlib.sha256(data).hexdigest()], "stop", {}, 1)
            return super().chat(payload, timeout_s)

    transport = Script(reply(HELPERS_PROMPT, persons=(WOMAN, HELPER_A, HELPER_B), changes="people"))
    references = (DirectorReference(1, "subject", "Wren", wren, wren_sha, face_only=True),
                  DirectorReference(2, "subject", "Ben", ben, ben_sha))  # fmt: skip
    director = Director(transport, prompts, BUNDLE)
    result = director.resolve_direction(AnchorRef("anchor_000004", anchor, 4), HELPERS, _context(),
                                        prompts.current().sha256, references=references,
                                        descriptions=MemoryDescriptionCache())  # fmt: skip
    payload = transport.direction_calls()[-1][0]
    system, user = payload["messages"]
    text = system["content"]
    # The guidance (the system prompt) first, then the task with its context.
    assert text.startswith(prompts.current().text) and "## Current task: next shot" in text
    # The scene description as the scene's state (context, not text to copy) ...
    assert "Scene description (the scene as it is now, before this direction;" in text and description() in text
    # ... the last few directions, the Cast by name with Face only, and the reply form.
    for beat in ("she sits down", "she looks at the menu", "she smiles at the waiter's empty chair"):
        assert f'requested "{beat}"' in text
    assert CAST_HEADER in text and "Wren: A young woman with curly red hair, wearing round glasses" in text
    assert "raincoat" not in text  # Face only: her picture's clothing never reaches the director
    assert "Ben: A man with a grey beard wears a white shirt" in text
    assert FACE_ONLY_NOTE.format(names="Wren") in text and text.endswith(REPLY_NOTE)
    # The frame first, then the user's words, verbatim.
    assert user["content"][0]["image_url"]["url"].startswith("data:image/png;base64,")
    assert user["content"][1]["text"] == f"Direction (the user's exact words): {HELPERS}"
    # The prompt goes to LTX as the director wrote it; the description is the scene's new state.
    assert result.prompt == HELPERS_PROMPT and not result.prompt.startswith(description())
    assert result.appearance == description((WOMAN, HELPER_A, HELPER_B)) and result.appearance_people == 3
    assert (result.appearance_origin, result.changes) == ("requested", ("people",))


# --- the reply form ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("content", "changes", "persons"), [
    (reply(), (), (WOMAN,)),
    # emphasis, a heading before the description, the prompt on the next line
    (f"**Changes:** none\n**Scene description:**\n**People:** 1\n{WOMAN}\n**Place:** {CAFE}\n**Prompt:**\n{PROMPT}",
     (), (WOMAN,)),
    # the kinds in any order and spelling, joined with "and"
    (reply(changes="lighting and outfit"), ("look", "light"), (WOMAN,)),
    (reply(changes="People, place"), ("people", "place"), (WOMAN,)),
    # nobody in the scene
    (reply(persons=(), place=CAFE), (), ()),
    # the Changes line after the description
    (f"People: 1\n{WOMAN}\nPlace: {CAFE}\nChanges: light\nPrompt: {PROMPT}", ("light",), (WOMAN,)),
])  # fmt: skip
def test_the_reply_forms_are_parsed(content: str, changes: tuple, persons: tuple) -> None:
    """W24: the prompt reply is read by its Changes line and its prompt (a description it still carries is no part of
    it); the scene description reply by its description part (also when written in the one-request form)."""
    parsed = parse_prompt_reply(content)
    assert parsed.changes == changes and parsed.prompt == PROMPT and parsed.scene is None
    scene = parse_scene_reply(content)
    assert scene.persons == persons and scene.place == CAFE and scene.canonical() == description(persons)


def test_the_system_prompts_next_section_title_after_the_prompt_is_no_part_of_it() -> None:
    """W41b: the director sometimes wrote the system prompt's next section title after the prompt (2 of 8 samples of a
    direction sent with a keyframe); it never reaches LTX."""
    for tail in ("\nScene description task", "\n## Scene description task\nPeople: 1", "\n**Scene description task**"):
        parsed = parse_prompt_reply(reply() + tail)
        assert parsed.prompt == PROMPT and "task" not in parsed.prompt.lower()


def test_a_description_written_in_quotes_on_the_prompts_line_is_no_part_of_it() -> None:
    """A live opening once wrote the description inline after the prompt, in quotes; no label reaches LTX, and a
    quoted line of speech in the prompt stays in it."""
    for tail in (' "People: 0" "Place: A plain room."', ' \u201cPeople: 2\u201d \u201cPlace: A cafe.\u201d',
                 ' "**People:** one"'):
        parsed = parse_prompt_reply(f"Changes: none\nPrompt: {PROMPT}{tail}")
        assert parsed.prompt == PROMPT and "people" not in parsed.prompt.lower()
    spoken = f'{PROMPT} She says "People: they never change."'
    assert parse_prompt_reply(f"Changes: none\nPrompt: {spoken}").prompt == spoken


@pytest.mark.parametrize(("content", "reason"), [
    (PROMPT, "reply_form: no Prompt line"),  # an action alone: the form before W22
    (f"People: 1\n{WOMAN}\nPlace: {CAFE}\nPrompt: {PROMPT}", "reply_form: no Changes line"),
    (reply(changes="she walks in"), "reply_form: the Changes line names no change and not none"),
    (reply("She nods."), "too_short"),
    (reply("<|turn>model sets the table with plates and cutlery."), "special_tokens"),
])  # fmt: skip
def test_a_prompt_reply_without_the_form_is_refused(content: str, reason: str) -> None:
    with pytest.raises(GuardRejected) as info:
        parse_prompt_reply(content)
    assert info.value.reason.startswith(reason)


@pytest.mark.parametrize(("content", "reason"), [
    (PROMPT, "reply_form: no People line"),
    (f"Changes: people\nPrompt: {PROMPT}", "reply_form: no People line"),  # a prompt reply instead
    (f"Changes: none\n{WOMAN}\nPlace: {CAFE}\nPrompt: {PROMPT}", "reply_form: no People line"),
    (f"People: 1\n{WOMAN}", "reply_form: no Place line"),
    (f"Changes: none\nPeople: 1\n{WOMAN}\nPrompt: {PROMPT}", "reply_form: no Place line"),
    (f"People: 2\nPlace: {CAFE}", "reply_form: no sentence for the people counted"),
    (description(("A woman {with} braces.",)), "reply_form: the scene description holds markup"),
    (description(("A woman. " * 300,)), "reply_form: the scene description is too long"),
])  # fmt: skip
def test_a_scene_reply_without_the_form_is_refused(content: str, reason: str) -> None:
    with pytest.raises(GuardRejected) as info:
        parse_scene_reply(content)
    assert info.value.reason.startswith(reason)


def test_the_changes_kinds_come_back_in_their_order() -> None:
    assert parse_changes("light, people, look, place") == CHANGE_KINDS == ("people", "look", "place", "light")
    assert parse_changes("none") == parse_changes("Nothing.") == parse_changes("no") == ()
    # A camera move or an action is no part of the description: no change (the real director wrote these).
    assert parse_changes("camera") == parse_changes("camera moves") == parse_changes("action only") == ()
    assert parse_changes("camera, light") == ("light",)


def test_a_malformed_reply_is_asked_for_once_more_with_the_same_request(prompts, png) -> None:  # noqa: F811
    transport = FakeTransport(PROMPT, reply())  # the first reply has no form, the second has
    result = Director(transport, prompts, BUNDLE).resolve_direction(AnchorRef("a", png, 1), "set the table",
                                                                    _context(), prompts.current().sha256)  # fmt: skip
    assert result.enhanced and result.prompt == PROMPT and result.timings.replies == 2
    assert transport.calls[0][0] == transport.calls[1][0]  # the same payload, asked again
    twice = Director(FakeTransport(PROMPT, PROMPT), prompts, BUNDLE).resolve_direction(
        AnchorRef("a", png, 1), "set the table", _context(), prompts.current().sha256)  # fmt: skip
    assert not twice.enhanced and twice.failure_reason == "guard: reply_form: no Prompt line"
    assert twice.prompt == "set the table" and twice.appearance == description()  # a plain failure: the words alone


# --- the description carried to the next direction ----------------------------------------------------------------


def test_the_description_a_direction_writes_is_the_next_directions_context(prompts, png) -> None:  # noqa: F811
    leaves = ("A woman with long dark hair in a light grey hooded parka sits at the table. The man in the grey work "
              "jacket picks up his toolbox and walks out of the frame to the right. The camera holds still. Footsteps "
              "fade away.")  # fmt: skip
    transport = FakeTransport(reply(HELPERS_PROMPT, persons=(WOMAN, HELPER_A, HELPER_B), changes="people"),
                              reply(leaves, persons=(WOMAN, HELPER_B), changes="people"), reply())  # fmt: skip
    director = Director(transport, prompts, BUNDLE)
    sha = prompts.current().sha256
    first = director.resolve_direction(AnchorRef("a4", png, 4), HELPERS, _context(), sha)
    after = _context().with_committed_beat(context_revision=6, revision=5, requested=HELPERS,
                                           appearance=first.appearance, appearance_origin=first.appearance_origin,
                                           appearance_people=first.appearance_people)  # fmt: skip
    assert after.appearance == first.appearance and after.appearance_revision == 5
    second = director.resolve_direction(AnchorRef("a5", png, 5), "one of them leaves", after, sha)
    system = transport.direction_calls()[1][0]["messages"][0]["content"]
    assert first.appearance in system and f'requested "{HELPERS}"' in system  # given to the next direction
    assert "changed as the user's direction at revision 5 asked" in system
    assert second.appearance == description((WOMAN, HELPER_B)) and second.appearance_people == 2
    assert second.prompt == leaves
    # A direction whose reply changes nothing keeps the description exactly as stored.
    later = after.with_committed_beat(context_revision=7, revision=6, requested="one of them leaves",
                                      appearance=second.appearance, appearance_origin=second.appearance_origin,
                                      appearance_people=second.appearance_people)  # fmt: skip
    third = director.resolve_direction(AnchorRef("a6", png, 6), "she nods", later, sha)
    assert (third.appearance, third.appearance_origin, third.appearance_people) == (second.appearance, "kept", 2)


# --- no word list decides what the model may attempt ----------------------------------------------------------------

# The application-side gates the Owner asked to remove (W22), and what they produced: none of it is left in the product.
REMOVED = (
    "_NEWCOMER_RE", "_LOOK_CHANGE_RE", "_LIGHTING_RE", "_PERSON_WORD_RE", "_CAMERA_REQUEST_RE", "_STATIC_CAMERA_RE",
    "_TYPED_LINE_RE", "_UPDATE_RE", "NEWCOMER_NOTE", "LOOK_NOTE", "LIGHT_NOTE", "CAMERA_NOTE", "NOBODY_NOTE",
    "NO_DESCRIPTION_NOTE", "ACTION_ONLY", "STATIC_CAMERA", "brings_new_person", "changes_a_look", "changes_lighting",
    "asks_for_camera_move", "nobody_scene", "names_a_person", "note_lines", "direction_notes", "apply_typed_line",
    "split_typed_lines", "state_sentence", "compose_prompt", "with_constants", "closing_sentence", "without_echo",
    "without_static_camera", "is_paraphrased_description", "split_appearance_update", "person_in_empty_scene",
    "Changed look:", "Changed light:", "New person:", "Updated appearance", "lingering shot",
)  # fmt: skip


def test_no_word_list_gate_is_left_in_the_product() -> None:
    sources = sorted((REPO / "src").rglob("*.py")) + sorted((REPO / "web" / "src").rglob("*.ts*"))
    found = [(path.name, name) for path in sources for name in REMOVED
             if name in path.read_text(encoding="utf-8")]  # fmt: skip
    assert found == []


@pytest.mark.parametrize("words", [HELPERS, "she smiles", "the camera slowly pushes in", "the lights dim to evening",
                                   "she changes into a red coat", "a man walks in"])
def test_the_users_words_never_change_what_the_application_does_with_a_reply(prompts, png, words) -> None:  # noqa: F811
    """The same reply gives the same prompt, description and changes whatever the user typed: only the director (its
    reply) decides; the words reach it verbatim and are kept apart in the record."""
    result = Director(FakeTransport(reply(PROMPT, changes="none")), prompts, BUNDLE).resolve_direction(
        AnchorRef("a", png, 1), words, _context(), prompts.current().sha256)  # fmt: skip
    assert (result.prompt, result.appearance, result.appearance_origin, result.changes) == (
        PROMPT, description(), "kept", ())  # fmt: skip
    assert result.original_text == words


def test_the_guidance_says_what_the_gates_enforced() -> None:
    text = SYSTEM.read_text(encoding="utf-8")
    flat = " ".join(text.split())
    for rule in (
        "Keep every person's look (gender, age, face, hair, build, glasses and clothing) unless the user's words "
        "change it.",
        "Bring a person in, or take one out, only when the user's words say so.",
        "An empty scene (People: 0) stays empty unless the user's words bring someone in.",
        "The camera never moves and the framing never changes unless the user's own words ask for it",
        "it cannot change the place or the light",
        "Never write that a person does not wear something",
    ):
        assert rule in flat, rule
    for label in REPLY_FORM_LABELS:
        assert f"\n{label}" in text


# --- an edited prompt written for the old reply form ---------------------------------------------------------------

OLD_EDIT = "# My director\nWrite ONLY the action paragraph, in two sentences, with a slow pace."


def test_an_edit_written_for_the_old_form_is_kept_and_the_new_default_is_used(tmp_path) -> None:
    config = tmp_path / "config"
    config.mkdir()
    edit = config / "director.system.md"
    edit.write_bytes(OLD_EDIT.encode("utf-8") + b"\r\n")
    catalog = PromptCatalog.open(config, SYSTEM)
    loader = catalog.loader(DIRECTOR_SYSTEM)
    current = loader.current()
    assert current.is_default and current.text == loader.default.text and loader.outdated
    assert loader.last_error is None and loader.outdated_text() == OLD_EDIT
    view = catalog.view(DIRECTOR_SYSTEM)
    assert (view["edited"], view["outdated"], view["outdated_text"]) == (True, True, OLD_EDIT)
    assert view["text"] == view["default_text"] and view["required"] == list(REPLY_FORM_LABELS)
    assert edit.read_bytes() == OLD_EDIT.encode("utf-8") + b"\r\n"  # never rewritten or removed
    # A new edit without the reply form is refused (the file stays); one with it replaces the old one.
    with pytest.raises(PromptRejected, match="reply form"):
        loader.save(OLD_EDIT + "\nAnd keep it calm.")
    assert edit.read_bytes() == OLD_EDIT.encode("utf-8") + b"\r\n"
    kept_form = loader.default.text + "\nKeep every action slow."
    assert loader.save(kept_form).text == kept_form and not loader.outdated and loader.outdated_text() is None
    # Restoring the original (the user's own click) removes the edit.
    assert loader.restore().is_default and not edit.exists()


def test_without_an_edit_the_new_default_is_used_and_nothing_is_outdated(tmp_path) -> None:
    catalog = PromptCatalog.open(tmp_path / "config", SYSTEM)
    view = catalog.view(DIRECTOR_SYSTEM)
    assert (view["edited"], view["outdated"], view["outdated_text"]) == (False, False, None)
    assert catalog.current(DIRECTOR_SYSTEM).text == SYSTEM.read_text(encoding="utf-8").strip()
    # The appearance request's reply form is unchanged: any valid edit is still used.
    loader = PromptLoader("Describe the image.", tmp_path / "config" / "appearance.request.md")
    assert loader.save("Describe the people only.").text == "Describe the people only." and not loader.outdated


def test_the_settings_window_names_an_outdated_edit_and_keeps_it(tmp_path) -> None:
    rig = Rig(tmp_path)
    edit = rig.settings.config_dir / "director.system.md"
    edit.parent.mkdir(parents=True, exist_ok=True)
    edit.write_text(OLD_EDIT + "\n", encoding="utf-8")
    with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE) as client:
        assert client.get("/").status_code == 200
        view = next(p for p in client.get("/api/settings").json()["prompts"] if p["id"] == DIRECTOR_SYSTEM)
        assert view["outdated"] and view["outdated_text"] == OLD_EDIT and view["text"] == view["default_text"]
        assert edit.read_text(encoding="utf-8") == OLD_EDIT + "\n"
        restored = client.post(f"/api/settings/prompts/{DIRECTOR_SYSTEM}/restore", content=b"{}").json()
        assert not restored["edited"] and not restored["outdated"] and not edit.exists()


# --- the split, redo and start again on the director-led path ---------------------------------------------------------


class LedDirector(ComposingDirector):
    """The real Director (with the shipped split request) over a scripted model in the reply form: a direction's
    reply names the words it was given in its prompt, and a newcomer when the words bring helpers in."""

    def __init__(self, root: Path) -> None:
        super().__init__(root)
        split = splitting.SplitRequest.load(splitting.split_prompt_path(REPO))
        self.director = Director(self, self.prompts, self.bundle_id, split=split)

    def chat(self, payload, timeout_s):  # noqa: ANN001, ANN201
        self.payloads.append(payload)
        user = payload["messages"][1]["content"]
        if isinstance(user, str):  # the split request: text only
            beats = [b.strip() for b in user.split(": ", 1)[1].split(", then ")]
            return ChatReply("\n".join(f"{i}. {b}" for i, b in enumerate(beats, 1)), "stop", {}, None)
        text = user[1]["text"]
        if "appearance description mode" in text:
            return ChatReply(f"People: 1\n{WOMAN}\nPlace: {CAFE}", "stop", {}, None)
        if "## Current task: scene description" in text:  # W24: the scene as the prompt leaves it
            prompt = text.rsplit(f"{SCENE_USER_LABEL}: ", 1)[1]
            persons = (WOMAN, HELPER_A, HELPER_B) if "helpers" in prompt.casefold() else (WOMAN,)
            return ChatReply(description(persons), "stop", {}, None)
        words =text.rsplit("(the user's exact words): ", 1)[1]
        prompt = f"A woman with long dark hair sits in a dim cafe. {words[:1].upper()}{words[1:]}. The camera holds still."
        if "helpers" in words:  # the scripted model brings them in
            return ChatReply(reply(prompt, persons=(WOMAN, HELPER_A, HELPER_B), changes="people"), "stop", {}, None)
        return ChatReply(reply(prompt), "stop", {}, None)

    def split_direction(self, text, *, timeout_s=None):  # noqa: ANN001, ANN201
        return self.director.split_direction(text, timeout_s=timeout_s)


def _system(site: Site, n: int = -1) -> str:
    """The system turn of the ``n``th direction request (W24: the scene description requests left out)."""
    payloads = [p for p in site.director.payloads if not is_scene_request(p)]
    return payloads[n]["messages"][0]["content"]


def test_each_part_of_a_split_direction_is_directed_with_the_description_the_part_before_wrote(tmp_path) -> None:
    site = Site(tmp_path, composing=True, director_cls=LedDirector)
    rt = site.start()
    try:
        _published(rt, rt.submit_seed(site.image))
        rt.set_split_directions(True)
        first = rt.submit_instruction(f"she stands up, then {HELPERS}")
        one = _published(rt, first)
        rt.wait_until(lambda s: not s.queued_revisions and s.active is None and s.pending_revision is None, TIMEOUT)
        parts = [r for r in rt.store.records(epoch=one.epoch) if (r.part or {}).get("direction") == first]
        assert [p.instruction for p in parts] == ["she stands up", HELPERS]
        two = _published(rt, parts[1].revision)
        assert one.resolved_prompt.endswith("She stands up. The camera holds still.")  # each part's own prompt
        assert two.resolved_prompt.endswith(f"{HELPERS[:1].upper()}{HELPERS[1:]}. The camera holds still.")
        assert (one.appearance_origin, two.appearance_origin) == ("observed", "requested")  # a literal scene: none before
        assert two.appearance == description((WOMAN, HELPER_A, HELPER_B))
        # The second part was directed after the first published, with the scene description the first wrote.
        assert one.appearance in _system(site) and 'requested "she stands up"' in _system(site)
    finally:
        rt.close()


def test_a_redo_is_directed_with_the_description_from_before_its_segment(tmp_path) -> None:
    site = Site(tmp_path, composing=True, director_cls=LedDirector)
    rt = site.start()
    try:
        _published(rt, rt.submit_seed(site.image, "she sits at the table"))  # the opening's observed description
        joined = _published(rt, rt.submit_instruction(HELPERS))
        assert joined.appearance_origin == "requested" and "grey work jacket" in joined.appearance
        redone = _published(rt, rt.submit_redo(joined.revision, "she waves at the door"))
        # The redo starts where the segment started: the description before the helpers came in.
        assert "grey work jacket" not in _system(site) and description() in _system(site)
        assert redone.resolved_prompt.endswith("She waves at the door. The camera holds still.")
        assert rt.snapshot().context.appearance == description()  # its take keeps the scene's description
    finally:
        rt.close()


def test_start_again_directs_the_new_opening_on_the_director_led_path(tmp_path) -> None:
    site = Site(tmp_path, composing=True, director_cls=LedDirector)
    rt = site.start()
    rt._check_start_size = lambda *args: None  # the fake media's images are not decodable pictures (test_start_again)
    try:
        site.renderer.fail_prompts.add("vase")
        first = rt.submit_seed(site.image, "she drops the vase")
        rt.wait_until(lambda s: s.epoch_status is EpochStatus.FAILED, TIMEOUT)
        assert rt.snapshot().record(first).status is Phase.FAILED
        site.renderer.fail_prompts.clear()
        again = _published(rt, rt.start_again())
        assert again.epoch == 2 and again.instruction == "she drops the vase"
        assert again.resolved_prompt.endswith("She drops the vase. The camera holds still.")
        assert (again.appearance, again.appearance_origin) == (description(), "observed")
        opening = [p for p in site.director.payloads if not is_scene_request(p)][-1]
        assert re.search(r"## Current task: opening shot", opening["messages"][1]["content"][1]["text"])
    finally:
        rt.close()


def test_a_description_answered_in_the_direction_form_is_taken_by_its_description_part() -> None:
    """The description requests share the system prompt, which defines the direction reply form: a description reply
    with a Changes line and a Prompt part is read by its description (seen with the real director in the W22 smoke)."""
    from i_am_the_director_now.steering.director import guard_description

    text, people, stored = guard_description(f"Changes: none\nPeople: 1\n{WOMAN}\nPlace: {CAFE}\nPrompt: {PROMPT}")
    assert (text, people, stored) == (f"{WOMAN} {CAFE}", 1, description())
    assert guard_description(f"Changes: none\nPeople: 0\nPlace: {CAFE}\nPrompt:")[:2] == (CAFE, 0)
