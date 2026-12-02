"""Scene reference images (post-S13 I4): the set's rules and record, the director's use, the protocol key.

Pure values, the real :class:`Director` over a scripted transport and the real reference normalization;
the API, restart, reclaim and migration contracts are in test_references_api.py.
"""

import hashlib
import io
import json
from pathlib import Path

import pytest
from PIL import Image

import i_am_the_director_now.domain.references as refs
from i_am_the_director_now.domain.coordinator import Coordinator, CoordinatorConfig, SubmissionRejected
from i_am_the_director_now.domain.types import (
    InstructionSubmitted,
    ReferenceImage,
    ReferencesChanged,
    RenderProfile,
    SeedSubmitted,
    StartContinuationDirection,
    StartOpeningDirection,
)
from i_am_the_director_now.inference.protocol import ProtocolError, RenderRequest, decode_server_message, encode
from i_am_the_director_now.media import anchors
from i_am_the_director_now.steering.director import (
    CAST_HEADER,
    DESCRIBE_SCENE_TEXT,
    DESCRIBE_TEXT,
    AnchorRef,
    Director,
    DirectorReference,
    MemoryDescriptionCache,
    compose_reference_appearance,
    references_sha256,
)
from i_am_the_director_now.steering.llama_server import ChatReply
from i_am_the_director_now.steering.prompt_loader import PromptLoader
from i_am_the_director_now.steering.scene_context import MAX_SCENE_APPEARANCE_CHARS, SceneContext
from tests.unit.director_replies import description, reply

SHA = hashlib.sha256(b"prompt").hexdigest()
GPU = "ltx25-distilled@0123456789ab"
DIRECTOR = "director@0314792d7f1f"
ACTION_PROMPT = ("Anna, a woman with long dark hair in a red coat, and Ben, a man with a grey beard and glasses in a "
                 "white shirt, stand in a bright kitchen. They look at each other and smile warmly, then breathe "
                 "calmly. The camera holds still. Soft kitchen sounds hum.")
ACTION_PERSONS = ("Anna: A woman with long dark hair wears a red coat.",
                  "Ben: A man with a grey beard and glasses wears a white shirt.")
ACTION_PLACE = "A bright kitchen with white tiles and morning light."
ACTION = reply(ACTION_PROMPT, persons=ACTION_PERSONS, place=ACTION_PLACE)


def _ref(n: int, role: str = "subject", label: str | None = None, status: str = "ok") -> ReferenceImage:
    sha = hashlib.sha256(f"image {n}".encode()).hexdigest()
    return ReferenceImage(f"upload_{n:016x}", role, label or f"Person {n}", f"C:\\m\\uploads\\upload_{n:016x}.png",
                          sha, 640, 480, status)  # fmt: skip


# --- the set's rules and operations ----------------------------------------------------------


def test_labels_and_roles_are_checked() -> None:
    assert refs.checked_label("  Anna   Maria ") == "Anna Maria"
    assert refs.checked_label("A\nB") == "A B"  # whitespace (a newline too) collapses to one space
    for bad in ("", "   ", "x" * 41, "A\x07B", "<b>", "{x}", None, 7):
        with pytest.raises(refs.ReferenceRejected):
            refs.checked_label(bad)
    assert refs.checked_role("background") == "background"
    with pytest.raises(refs.ReferenceRejected):
        refs.checked_role("prop")


def test_five_slots_four_subjects_one_background() -> None:
    four = tuple(_ref(n) for n in range(1, 5))
    full = refs.added(four, _ref(5, "background", "Kitchen"))
    assert [r.role for r in full] == ["subject"] * 4 + ["background"]
    with pytest.raises(refs.ReferenceRejected, match="at most 5"):
        refs.added(full, _ref(6))
    with pytest.raises(refs.ReferenceRejected, match="4 subject"):
        refs.added(four, _ref(5))
    with pytest.raises(refs.ReferenceRejected, match="one background"):
        refs.added((_ref(1, "background", "Room"),), _ref(2, "background", "Garden"))
    # Post-S13 U3: the same label is the same person (one more photo), no longer a refused duplicate.
    assert [r.label for r in refs.added((_ref(1, label="Anna"),), _ref(2, label="anna"))] == ["Anna", "Anna"]
    with pytest.raises(refs.ReferenceRejected, match="twice"):
        refs.check_set((_ref(1), _ref(1, label="Other")))


def test_operations_label_replace_remove_reorder() -> None:
    a, b, c = _ref(1, label="Anna"), _ref(2, label="Ben"), _ref(3, "background", "Kitchen")
    start = refs.added(refs.added((a,), b), c)
    assert refs.added(start[:2], c, position=1)[0] == c  # inserted at slot 1
    renamed = refs.relabelled(start, b.ref_id, label=" Bob ", role=None)
    assert renamed[1].label == "Bob" and renamed[1].sha256 == b.sha256
    new = _ref(9, label="ignored")
    swapped = refs.replaced(start, a.ref_id, new)
    assert swapped[0].ref_id == new.ref_id and swapped[0].label == "Anna" and swapped[0].role == "subject"
    assert [r.ref_id for r in refs.removed(start, b.ref_id)] == [a.ref_id, c.ref_id]
    order = [c.ref_id, a.ref_id, b.ref_id]
    assert [r.ref_id for r in refs.reordered(start, order)] == order
    with pytest.raises(refs.ReferenceRejected):
        refs.reordered(start, order[:2])
    with pytest.raises(KeyError):
        refs.removed(start, "upload_ffffffffffffffff")


def test_the_revision_record_is_implicit_without_references_and_marks_a_user_change() -> None:
    upload = "C:\\m\\uploads\\upload_00000000000000aa.png"
    upload_sha = "a" * 64
    implicit = refs.record_for((), upload, upload_sha, None)
    assert implicit["source"] == "implicit" and implicit["change"] is None and "attached" not in implicit
    assert implicit["slots"] == [{"slot": 1, "ref_id": "upload_00000000000000aa", "role": "subject",
                                  "label": refs.IMPLICIT_LABEL, "sha256": upload_sha, "description_sha256": None}]
    again = refs.record_for((), upload, upload_sha, implicit["set_sha256"])
    assert again["change"] is None  # the same set: no change
    two = (_ref(1, label="Anna"), _ref(2, "background", "Kitchen"))
    user = refs.record_for(two, upload, upload_sha, implicit["set_sha256"])
    assert user["source"] == "user" and user["change"] == "user_supplied"
    assert [(s["slot"], s["role"], s["label"], s["sha256"]) for s in user["slots"]] == [
        (1, "subject", "Anna", two[0].sha256), (2, "background", "Kitchen", two[1].sha256)]  # fmt: skip
    gone = refs.record_for((_ref(1, label="Anna", status="missing"), two[1]), upload, upload_sha, user["set_sha256"])
    assert [s["label"] for s in gone["slots"]] == ["Kitchen"] and gone["change"] == "user_supplied"
    assert gone["unavailable"][0]["status"] == "missing" and "continues without it" in gone["unavailable"][0]["reason"]
    described = refs.with_descriptions(user, {two[0].sha256: "d" * 64})
    assert [s["description_sha256"] for s in described["slots"]] == ["d" * 64, None]


# --- the coordinator ----------------------------------------------------------------------------


def _coordinator() -> Coordinator:
    return Coordinator(CoordinatorConfig(GPU, DIRECTOR, SHA, RenderProfile(768, 448, 24, 288),
                                         sizes=((768, 448),)))  # fmt: skip


def test_the_coordinator_snapshots_the_set_per_revision_and_a_change_applies_to_the_next() -> None:
    c = _coordinator()
    with pytest.raises(SubmissionRejected, match="no scene"):
        c.handle(ReferencesChanged((_ref(1),), "add"))
    two = (_ref(1, label="Anna"), _ref(2, "background", "Kitchen"))
    step = c.handle(SeedSubmitted("C:\\m\\uploads\\upload_00000000000000aa.png", "a" * 64, "they wave", references=two))
    opening = next(e for e in step.effects if isinstance(e, StartOpeningDirection))
    assert opening.references == two and step.epoch_start.references == two
    assert step.records[-1].references["source"] == "user" and step.records[-1].references["change"] is None
    first = c.handle(InstructionSubmitted("she sits down")).revision  # queued behind the opening
    changed = c.handle(ReferencesChanged((two[1], two[0]), "reorder"))
    assert changed.references == (c.snapshot().epoch, (two[1], two[0]))
    event = changed.events[-1]
    assert event.kind == "scene.references" and event.data["change"] == "reorder"
    assert "Anna" not in json.dumps(event.to_json())  # labels stay out of the event log
    second = c.handle(InstructionSubmitted("he stands up")).revision  # post-S13 W2: queues behind the first
    records = {r.revision: r for r in c.snapshot().records}
    assert records[first].references["change"] is None  # submitted before the change
    assert records[second].references["change"] == "user_supplied"
    assert [s["label"] for s in records[second].references["slots"]] == ["Kitchen", "Anna"]
    with pytest.raises(SubmissionRejected, match="at most 5"):
        c.handle(ReferencesChanged(tuple(_ref(n) for n in range(1, 7)), "add"))


def test_without_references_the_effects_carry_none() -> None:
    c = _coordinator()
    step = c.handle(SeedSubmitted("C:\\m\\uploads\\upload_00000000000000aa.png", "a" * 64, "she waves"))
    opening = next(e for e in step.effects if isinstance(e, StartOpeningDirection))
    assert opening.references == () and step.records[-1].references["source"] == "implicit"


# --- the director -------------------------------------------------------------------------------


class Script:
    """A transport answering description requests by the image they carry, and directions with ``reply``."""

    def __init__(self, descriptions: dict[str, str]) -> None:
        self.descriptions = descriptions  # image bytes SHA-256 -> description
        self.calls: list[dict] = []
        self.reply = ACTION  # what a direction request is answered with

    def chat(self, payload: dict, timeout_s: float) -> ChatReply:
        self.calls.append(payload)
        user = payload["messages"][1]["content"]
        text = user[1]["text"].rsplit("\n\n", 1)[-1]  # post-S13 W1e: "<task>\n\nTask: <words>" (image-first)
        if text.startswith("Task:"):
            import base64

            data = base64.b64decode(user[0]["image_url"]["url"].split(",", 1)[1])
            return ChatReply(self.descriptions[hashlib.sha256(data).hexdigest()], "stop", {}, 1)
        return ChatReply(self.reply, "stop", {}, 1)

    def describe_calls(self) -> list[str]:
        said = [p["messages"][1]["content"][1]["text"].rsplit("\n\n", 1)[-1] for p in self.calls]
        return [text for text in said if text.startswith("Task:")]


def _png(path: Path, color: tuple[int, int, int]) -> tuple[Path, str]:
    Image.new("RGB", (96, 64), color).save(path, "PNG")
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def scene(tmp_path):
    default = tmp_path / "default.md"
    default.write_text("# Director\nReturn ONLY a short cinematic prompt.", encoding="utf-8")
    images = {name: _png(tmp_path / f"{name}.png", color) for name, color in
              (("anna", (200, 50, 50)), ("ben", (50, 200, 50)), ("kitchen", (50, 50, 200)), ("frame", (9, 9, 9)))}  # fmt: skip
    texts = {
        images["anna"][1]: "One woman with long dark hair, wearing a red coat.",
        images["ben"][1]: "One man with a grey beard and glasses, wearing a white shirt.",
        images["kitchen"][1]: "A bright kitchen with white tiles and morning light.",
        images["frame"][1]: "A woman and a man stand in a bright kitchen.",
    }
    transport = Script(texts)
    director = Director(transport, PromptLoader(default, tmp_path / "active.md"), DIRECTOR)
    references = (
        DirectorReference(1, "subject", "Anna", images["anna"][0], images["anna"][1]),
        DirectorReference(2, "subject", "Ben", images["ben"][0], images["ben"][1]),
        DirectorReference(3, "background", "Kitchen", images["kitchen"][0], images["kitchen"][1]),
    )
    return director, transport, references, images


CAST = ("Anna: One woman with long dark hair, wearing a red coat; Ben: One man with a grey beard and glasses, "
        "wearing a white shirt. Setting (Kitchen): A bright kitchen with white tiles and morning light.")


def test_each_reference_is_described_once_and_the_cast_reaches_the_director_labelled(scene) -> None:
    director, transport, references, images = scene
    cache = MemoryDescriptionCache()
    sha = director._prompts.current().sha256
    result = director.resolve_opening(images["frame"][0], "they greet each other", sha, references=references,
                                      descriptions=cache)  # fmt: skip
    assert result.enhanced, result.failure_reason
    # W22: the Cast is context of the direction request; the scene description is the director's reply.
    task = transport.calls[-1]["messages"][1]["content"][1]["text"]
    assert f"{CAST_HEADER}\n{CAST}" in task and "Face only" not in task
    assert result.appearance == description(ACTION_PERSONS, ACTION_PLACE) and result.prompt == ACTION_PROMPT
    assert result.appearance_origin == "observed" and result.appearance_references == references_sha256(references)
    # The upload is described (the observed scene), then one request per reference, one image each, by role.
    asked = transport.describe_calls()
    assert asked == [f"Task: {DESCRIBE_SCENE_TEXT}"] + [f"Task: {DESCRIBE_TEXT['subject']}"] * 2 + [
        f"Task: {DESCRIBE_TEXT['background']}"]
    for payload in transport.calls[:4]:
        assert sum(1 for part in payload["messages"][1]["content"] if part["type"] == "image_url") == 1
    assert set(result.reference_descriptions) == {images["frame"][1], *(r.sha256 for r in references)}

    # Cached by SHA-256: the next scene with the same references asks only for its upload's description.
    transport.calls.clear()
    director.resolve_opening(images["frame"][0], "they wave", sha, references=references, descriptions=cache)
    assert transport.describe_calls() == [f"Task: {DESCRIBE_SCENE_TEXT}"]

    # A direction gets the Cast again, from the cache (no model call), beside the scene's description.
    ctx = SceneContext(epoch=1, context_revision=2, anchor_revision=1, appearance=result.appearance,
                       appearance_origin="observed", appearance_revision=1,
                       appearance_references=result.appearance_references)  # fmt: skip
    anchor = AnchorRef("anchor_000001", images["frame"][0], 1)
    transport.calls.clear()
    kept = director.resolve_direction(anchor, "she laughs", ctx, sha, references=references, descriptions=cache)
    assert transport.describe_calls() == [] and CAST in transport.calls[-1]["messages"][0]["content"]
    assert result.appearance in transport.calls[-1]["messages"][0]["content"]
    assert set(kept.reference_descriptions) == {r.sha256 for r in references}

    # A changed set (Ben replaced by a new image): only the new image is described, and the Cast says so.
    carl = DirectorReference(2, "subject", "Ben", images["frame"][0], images["frame"][1])
    changed = director.resolve_direction(anchor, "he waves", ctx, sha, references=(references[0], carl, references[2]),
                                         descriptions=cache)  # fmt: skip
    assert transport.describe_calls() == [f"Task: {DESCRIBE_TEXT['subject']}"]
    assert "Ben: A woman and a man stand" in transport.calls[-1]["messages"][0]["content"]
    assert changed.appearance_references == references_sha256((references[0], carl, references[2]))


def test_without_references_the_director_gets_no_cast(scene) -> None:
    director, transport, _, images = scene
    sha = director._prompts.current().sha256
    result = director.resolve_opening(images["frame"][0], "they greet each other", sha)
    assert transport.describe_calls() == [f"Task: {DESCRIBE_SCENE_TEXT}"]
    assert CAST_HEADER not in transport.calls[-1]["messages"][1]["content"][1]["text"]
    assert result.appearance_references is None
    observed = "A woman and a man stand in a bright kitchen."
    assert result.reference_descriptions == {images["frame"][1]: hashlib.sha256(observed.encode()).hexdigest()}


def test_removing_every_reference_keeps_the_scene_description_and_drops_the_cast(scene) -> None:
    director, transport, references, images = scene
    sha = director._prompts.current().sha256
    ctx = SceneContext(epoch=1, context_revision=2, anchor_revision=1, appearance=description(),
                       appearance_origin="observed", appearance_revision=1,
                       appearance_references=references_sha256(references))  # fmt: skip
    anchor = AnchorRef("anchor_000001", images["frame"][0], 1)
    result = director.resolve_direction(anchor, "they sit", ctx, sha)
    assert transport.describe_calls() == []  # nothing is described again: the description is the scene's state
    system = transport.calls[-1]["messages"][0]["content"]
    assert description() in system and CAST_HEADER not in system
    assert result.appearance_references is None and result.enhanced


def test_a_failed_reference_description_is_left_out_and_retried_later(scene) -> None:
    director, transport, references, images = scene
    sha = director._prompts.current().sha256
    transport.descriptions[references[1].sha256] = "{json}"  # the guard rejects it
    result = director.resolve_opening(images["frame"][0], "they greet", sha, references=references)
    task = transport.calls[-1]["messages"][1]["content"][1]["text"]
    assert "Ben:" not in task and "Anna: " in task
    assert "reference 2" in result.appearance_failure
    assert result.appearance_references.startswith("partial:")  # not the set: the next direction describes again


def test_a_failed_reference_description_says_its_kind_first_like_every_director_failure(scene, tmp_path) -> None:
    """A reference's failure starts with its kind ("guard", "input", "timeout", "server_error"), as every failure of a
    director request does, then which reference and why. It is still not shown to the user (the scene's proposal does
    not carry it)."""
    import dataclasses

    from i_am_the_director_now.domain.types import Proposal
    from i_am_the_director_now.steering.director import failure_words

    director, transport, references, images = scene
    sha = director._prompts.current().sha256
    transport.descriptions[references[1].sha256] = "{json}"  # the guard rejects it
    broken = tmp_path / "broken.png"
    broken.write_bytes(b"not a picture")
    unreadable = DirectorReference(3, "background", "Kitchen", broken, hashlib.sha256(b"not a picture").hexdigest())
    result = director.resolve_opening(images["frame"][0], "they greet", sha,
                                      references=(references[0], references[1], unreadable))  # fmt: skip
    guard, read = result.appearance_failure.split("; ")
    assert guard.startswith("guard: reference 2: ") and read == "input: reference 3: its image cannot be read"
    assert failure_words(guard) == "its answer could not be used" and failure_words(read) == (
        "a picture or the words could not be read")  # fmt: skip
    assert "appearance_failure" not in {f.name for f in dataclasses.fields(Proposal)}


def test_a_subject_description_leaves_out_the_reference_photos_surroundings() -> None:
    text = compose_reference_appearance([
        ("subject", "Ben", "One man with a full beard and glasses. The setting is indistinct. The light is bright."),
        ("background", "Room", "The setting is a wooden room. The lighting is dim."),
    ])  # fmt: skip
    assert text == "Ben: One man with a full beard and glasses. Setting (Room): The setting is a wooden room. The lighting is dim."
    assert compose_reference_appearance([("subject", "A", "The setting is a studio.")]) == "A: The setting is a studio."


def test_the_composed_description_stays_within_the_scene_budget() -> None:
    long = " ".join(f"Sentence number {i} describes the person in some detail." for i in range(30))
    parts = [("subject", f"P{i}", long) for i in range(4)] + [("background", "Room", long)]
    text = compose_reference_appearance(parts)
    assert len(text) <= MAX_SCENE_APPEARANCE_CHARS and text.startswith("P0: Sentence number 0")
    assert "Setting (Room): Sentence number 0" in text


# --- the worker request ---------------------------------------------------------------------


# Bytes of the base commit's (3b30409) requests for these inputs: without references, a request is
# byte for byte what it was before references existed.
GOLDEN = (
    b'{"protocol":1,"type":"render","job_id":"e0001-r000003-action","revision":3,"mode":"continuation",'
    b'"model_bundle_id":"ltx25-distilled@0123456789ab","prompt":"A woman waves. The camera holds a static frame.",'
    b'"conditioning":[{"path":"C:\\\\m\\\\published\\\\e0001-r000001-opening\\\\anchor.png","frame_idx":0,'
    b'"binding":"replace","strength":1.0}],"width":768,"height":448,"fps":24,"frames":289,"seed":12345,'
    b'"output_dir":"C:\\\\m\\\\staging\\\\e0001-r000003-action"}\n'
)


def _plain(**kw) -> RenderRequest:
    return RenderRequest.continuation(
        anchor_path="C:\\m\\published\\e0001-r000001-opening\\anchor.png", job_id="e0001-r000003-action",
        output_dir="C:\\m\\staging\\e0001-r000003-action", revision=3, model_bundle_id=GPU,
        prompt="A woman waves. The camera holds a static frame.", seed=12345, width=768, height=448, **kw,
    )  # fmt: skip


def test_a_request_carries_no_references_key_and_one_naming_it_is_refused() -> None:
    """Post-S13 W48a removed the optional ``references`` key (the worker ignored it): a request is the old bytes, and
    one naming the key is refused as an unknown key."""
    assert encode(_plain()) == GOLDEN and decode_server_message(GOLDEN) == _plain()
    raw = json.loads(GOLDEN)
    raw["references"] = [{"path": "C:\\m\\uploads\\upload_0000000000000001.png", "role": "subject", "label": "Anna",
                          "slot": 1}]  # fmt: skip
    with pytest.raises(ProtocolError, match="references"):
        decode_server_message(json.dumps(raw))


# --- normalization ------------------------------------------------------------------------------


def _jpeg(width: int, height: int) -> bytes:
    image = Image.new("RGB", (width, height), (120, 80, 40))
    exif = Image.Exif()
    exif[0x010F] = "SecretCam"
    buf = io.BytesIO()
    image.save(buf, "JPEG", exif=exif.tobytes())
    return buf.getvalue()


def test_a_reference_keeps_its_whole_frame_without_metadata_and_at_most_2048(tmp_path) -> None:
    big = tmp_path / "big.jpg"
    big.write_bytes(_jpeg(3000, 1000))
    done = anchors.normalize_reference(big, tmp_path / "upload_0000000000000001.png")
    with Image.open(done.path) as image:
        assert image.size == (2048, 683) == (done.width, done.height)  # long side 2048, aspect kept, no crop
        assert image.format == "PNG" and not image.getexif() and "exif" not in image.info
    small = tmp_path / "small.jpg"
    small.write_bytes(_jpeg(300, 500))
    assert anchors.normalize_reference(small, tmp_path / "upload_0000000000000002.png").height == 500  # never enlarged
    with pytest.raises(anchors.AnchorError, match="already exists"):
        anchors.normalize_reference(small, tmp_path / "upload_0000000000000002.png")
    garbage = tmp_path / "garbage.jpg"
    garbage.write_bytes(b"not an image")
    with pytest.raises(anchors.AnchorError):
        anchors.normalize_reference(garbage, tmp_path / "upload_0000000000000003.png")
