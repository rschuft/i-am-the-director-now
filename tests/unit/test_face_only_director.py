"""Face only in the director: its own description request, and the code rule that takes clothing out.

The Owner's request of 2026-11-27: a reference used "just for the face" so that "the outfits [do not] bleed into the
scene". The real :class:`Director` over a scripted transport (``test_references.Script``); the clothing rule
(``steering/clothing.py``) on its own word list.
"""

from __future__ import annotations

import pytest

from i_am_the_director_now.steering import clothing
from i_am_the_director_now.steering.director import (
    DESCRIBE_TEXT,
    FACE_ONLY_ROLE,
    Director,
    DirectorReference,
    MemoryDescriptionCache,
    compose_reference_appearance,
    references_sha256,
)
from i_am_the_director_now.steering.prompt_loader import PromptLoader

from .test_references import Script, _png

RAINCOAT = ("People: 1\nA young woman with a slim build, fair freckled skin and shoulder-length curly red hair, wearing "
            "round glasses, a bright yellow raincoat over a grey hoodie and blue jeans.\nPlace: A plain grey wall.")  # fmt: skip


# --- the clothing rule -------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("text", "kept"), [
    ("A young woman with a slim build, freckles and curly red hair, wearing a bright yellow raincoat over a grey hoodie.",
     "A young woman with a slim build, freckles and curly red hair."),
    ("A woman in a yellow raincoat with short red hair.", "A woman with short red hair."),
    ("Wearing a yellow raincoat, she has short red hair.", "She has short red hair."),
    ("The raincoat is bright yellow and reaches her knees. She has green eyes.", "She has green eyes."),
    ("A man with round glasses and a blue scarf.", "A man with round glasses."),
    ("A woman dressed in yellow with red hair, in her thirties.", "A woman with red hair, in her thirties."),
    ("A woman in bright yellow with red hair.", "A woman with red hair."),
    ("A girl with long brown hair tied back, wearing round glasses and a white top.",
     "A girl with long brown hair tied back, wearing round glasses."),
    ("A woman with hair piled on top of her head.", "A woman with hair piled on top of her head."),
    ("She wears a yellow raincoat and blue jeans.", ""),
    ("A tall man with a beard; he wears a dark suit and tie.", "A tall man with a beard."),
    ("An older man with grey hair and a white beard, wearing glasses and a tweed jacket.",
     "An older man with grey hair and a white beard, wearing glasses."),
    ("A woman about 30 with a slim build and freckles.", "A woman about 30 with a slim build and freckles."),
    # W15: a subject whose verb phrase was the garment joins what goes on after it (never "The person is and has").
    ("The person is wearing an olive green t-shirt and has a smiling expression while looking at the camera.",
     "The person has a smiling expression while looking at the camera."),
    ("She is wearing a red raincoat and has green eyes.", "She has green eyes."),
    ("She is wearing a red raincoat and smiling at the camera.", "She is smiling at the camera."),
    ("The person is wearing a green shirt.", ""),
    ("A man with a beard who is wearing a grey suit and has short hair.", "A man with a beard who has short hair."),
])  # fmt: skip
def test_the_rule_takes_out_each_phrase_that_names_clothing(text: str, kept: str) -> None:
    assert clothing.without_clothing(text) == kept
    assert not clothing.mentions_clothing(clothing.without_clothing(text))


@pytest.mark.parametrize(("text", "kept"), [
    # W15: the real Face only description; LTX drew glasses from "no glasses" in both renders.
    ("The girl has dark hair in two pigtails and a face with no glasses.", "The girl has dark hair in two pigtails."),
    ("A woman with red hair, without glasses.", "A woman with red hair."),
    ("She has red hair and does not wear glasses.", "She has red hair."),
    ("She doesn't wear glasses. She has green eyes.", "She has green eyes."),
    ("No glasses. A man with a beard.", "A man with a beard."),
    ("The man has no glasses.", ""),
    # W17: the real Face only description of the whole person; the features before it stay.
    ("The woman has long dark hair, has a round face, and has no glasses.",
     "The woman has long dark hair, has a round face."),
    ("She has red hair and has no glasses.", "She has red hair."),
    ("A man with round glasses.", "A man with round glasses."),
])  # fmt: skip
def test_glasses_said_to_be_absent_are_not_mentioned(text: str, kept: str) -> None:
    assert clothing.without_clothing(text) == kept


def test_every_listed_word_is_clothing_and_glasses_are_not() -> None:
    for word in sorted(clothing.CLOTHING_WORDS):
        sentence = f"A woman with red hair, wearing a {word}."
        assert clothing.mentions_clothing(sentence), word
        assert clothing.without_clothing(sentence) == "A woman with red hair.", word
    assert clothing.mentions_clothing("a white top") and not clothing.mentions_clothing("the top of her head")
    for kept in ("glasses", "spectacles", "beard", "freckles", "hair", "build", "eyes"):
        assert not clothing.mentions_clothing(f"a woman with {kept}"), kept
    assert clothing.clothing_words("A Yellow RAINCOAT and Jeans") == ["RAINCOAT", "Jeans"]


def test_a_text_without_clothing_is_unchanged() -> None:
    text = "A man in his fifties with a stocky build, a grey beard and thick dark eyebrows. He wears round glasses."
    assert clothing.without_clothing(text) == text


# --- the director's request variant and the backstop -------------------------------------------------------------


@pytest.fixture
def wren(tmp_path):
    default = tmp_path / "default.md"
    default.write_text("# Director\nReturn ONLY a short cinematic prompt.", encoding="utf-8")
    picture, sha = _png(tmp_path / "wren.png", (240, 200, 40))
    frame, frame_sha = _png(tmp_path / "frame.png", (9, 9, 9))
    transport = Script({sha: RAINCOAT, frame_sha: "A woman stands in a hallway."})
    director = Director(transport, PromptLoader(default, tmp_path / "active.md"), "director@0314792d7f1f")
    return director, transport, picture, sha, frame


def test_face_only_asks_its_own_request_and_the_code_rule_removes_what_the_reply_still_says(wren) -> None:
    director, transport, picture, sha, frame = wren
    prompt_sha = director._prompts.current().sha256
    off = (DirectorReference(1, "subject", "Wren", picture, sha),)
    on = (DirectorReference(1, "subject", "Wren", picture, sha, face_only=True),)
    cache = MemoryDescriptionCache()

    dressed = director.resolve_opening(frame, "she looks up", prompt_sha, references=off, descriptions=cache)
    assert transport.describe_calls() == [f"Task: {DESCRIBE_TEXT['subject']}"]
    assert "yellow raincoat" in dressed.appearance and clothing.mentions_clothing(dressed.appearance)

    transport.calls.clear()
    face = director.resolve_opening(frame, "she looks up", prompt_sha, references=on, descriptions=cache)
    # Its own request (the reply above was cached for the other one) ...
    assert transport.describe_calls() == [f"Task: {DESCRIBE_TEXT[FACE_ONLY_ROLE]}"]
    assert "leave out everything they wear" in DESCRIBE_TEXT[FACE_ONLY_ROLE]
    # ... and, although the scripted reply names the raincoat, the code rule leaves only the person.
    assert face.appearance == ("Wren: A young woman with a slim build, fair freckled skin and shoulder-length curly red "
                               "hair, wearing round glasses.")  # fmt: skip
    assert not clothing.mentions_clothing(face.appearance) and "yellow" not in face.appearance
    assert face.prompt.startswith(face.appearance) and not clothing.mentions_clothing(face.appearance)
    # The two are different sets (a switch composes the description again) and are cached apart.
    assert face.appearance_references == references_sha256(on) != dressed.appearance_references
    transport.calls.clear()
    again = director.resolve_opening(frame, "she nods", prompt_sha, references=on, descriptions=cache)
    assert transport.describe_calls() == [] and again.appearance == face.appearance


def test_a_face_only_description_with_nothing_left_names_the_person_only() -> None:
    assert compose_reference_appearance([("subject", "Wren", ""), ("subject", "Ben", "A man with a beard.")]) == \
        "Wren; Ben: A man with a beard."
    # Without Face only the composition is exactly what it was.
    assert compose_reference_appearance([("subject", "Ben", "A man with a beard, wearing a red coat.")]) == \
        "Ben: A man with a beard, wearing a red coat."


def test_without_the_switch_the_fingerprint_is_the_one_before() -> None:
    from i_am_the_director_now.steering.scene_context import reference_set_sha256

    plain = (DirectorReference(1, "subject", "Wren", "x.png", "a" * 64), DirectorReference(2, "background", "Hall", "y.png", "b" * 64))  # type: ignore[arg-type]
    assert references_sha256(plain) == reference_set_sha256((("subject", "Wren", "a" * 64), ("background", "Hall", "b" * 64)))
