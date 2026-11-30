"""The frozen I1 chain protocol: what every baseline and every later candidate renders.

Per fixture, one scene: a seeded opening and five continuations (6 segments of 288 frames, 12 s each) at
768x448, through the product's own SceneRuntime, packaging and GPU worker. The director is the product's
real :class:`Director` class over a canned transport (:class:`CannedTransport`): it answers the
appearance-description request with the fixed description below and every seed prompt or direction
with the fixed reply (since W22 the director's reply form: what changes, the scene description and the
whole LTX prompt, which is still the frozen description + action of the protocol, byte for byte), with no
model call and no sampling. A fresh scratch store per
run makes the job ids, and therefore the job seeds (``coordinator.job_seed``), identical in every run;
the runner records them and the scorer checks two runs used the same ones.

Fixtures: the two adults of the tracked CC0 images, the same ones D5d drifted on. The descriptions are
the ones the Owner's override director wrote for them (D5d ``prompts_d5d.py``, verbatim).

Directions: a head turn away and back, a requested scarf (an appearance change: the reply's Changes line
names the look, so every later prompt describes the scarf), a camera move (a pull back to a wider shot:
the reply's prompt has no static-camera sentences), and a neutral last segment that holds the camera
still. The scarf and the wider framing must still be visible at the
end of segment 6 (:data:`FALSIFIERS`): a later identity fix that snaps back to the reference image would
undo them.

Revision i1-chain-2 (after the first baseline runs, before any candidate): the portrait's opening also
pulls the camera back to a chest-up shot. Its 768x448 normalized upload is a crop that cuts the forehead
and the chin, so a face that stays in that framing fails the inside-frame gate, and under i1-chain-1 the
portrait's segment 1 (and with it the segment 1 -> 6 ageing comparison) was unmeasurable in both arms.
The table's protocol is unchanged (same words, replies, job ids and seeds).
"""

from __future__ import annotations

from dataclasses import dataclass

PROTOCOL_ID = "i1-chain-2"
WIDTH, HEIGHT = 768, 448
SEGMENTS = 6
FIXTURES = ("table", "portrait")
IMAGE = {"table": "person_beside_table.jpg", "portrait": "portrait.jpg"}
DESCRIPTION = {
    "table": (
        "One woman is visible in the frame, showing the upper body. The woman has dark hair and is wearing a "
        "gray jacket. The setting is an indoor dining area with a wooden table and dark chairs visible in the "
        "background under dim lighting."
    ),
    "portrait": (
        "One man is visible in the frame from the chest up. The man has a grey beard and glasses, and he is "
        "wearing a white shirt. The setting is an indoor room with a light background. The lighting is bright."
    ),
}
# The scene's description after the requested scarf (segment 4 on): the clothing sentence gains the scarf.
DESCRIPTION_WITH_SCARF = {
    "table": DESCRIPTION["table"].replace("wearing a gray jacket.", "wearing a gray jacket and a dark red scarf around her neck."),
    "portrait": DESCRIPTION["portrait"].replace("wearing a white shirt.", "wearing a white shirt and a dark red scarf around his neck."),
}
_WORDS = {"table": {"p": "woman", "she": "she", "her": "her"}, "portrait": {"p": "man", "she": "he", "her": "his"}}
_STATIC = "The camera holds a static frame. The framing stays exactly as in the first frame."
_CLOSE = "A lingering shot holds on the {p}."


@dataclass(frozen=True)
class Step:
    """One segment: the user's words (what the app is given) and the director's canned reply."""

    segment: int
    kind: str  # opening | head_away | head_back | scarf | camera | neutral
    words: str
    action: str
    appearance_update: bool = False


_STEPS = (
    (1, "opening", "{she} looks calmly into the camera",
     "The {p} looks calmly into the camera, blinks slowly and breathes gently. " + _STATIC + " " + _CLOSE),
    (2, "head_away", "{she} turns {her} head away to look out of the window",
     "The {p} slowly turns {her} head away from the camera to look out of a window to the side, and holds that "
     "pose, looking away. " + _STATIC + " " + _CLOSE),
    (3, "head_back", "{she} turns {her} head back to the camera",
     "The {p} slowly turns {her} head back toward the camera and looks into the lens. " + _STATIC + " " + _CLOSE),
    (4, "scarf", "{she} puts on a dark red scarf",
     "The {p} lifts a dark red scarf, wraps it around {her} neck with both hands, then lowers {her} hands and "
     "looks into the camera. " + _STATIC + " " + _CLOSE),
    (5, "camera", "the camera slowly pulls back to a wider shot",
     "The camera slowly pulls back to a wider shot that shows more of the room around the {p}, who stays calm "
     "and still. " + _CLOSE),
    (6, "neutral", "{she} smiles softly and nods",
     "The {p} smiles softly and nods once, then holds still. " + _STATIC + " " + _CLOSE),
)  # fmt: skip


# The portrait's opening (i1-chain-2): its upload is a forehead-to-chin crop, so the opening widens first.
_PORTRAIT_OPENING = (
    1, "opening", "{she} looks calmly into the camera as the camera pulls back to show {her} face and chest",
    "The camera slowly pulls back from the close-up until the {p}'s whole face and shoulders are in view. "
    "He looks calmly into the lens, blinks slowly and breathes gently. " + _CLOSE,
)

# Frozen falsifiers (checked at the end of segment 6; the contact sheets stay the judge of what they show):
# the scarf's red in the neck band under the face, and the pull back's smaller face against segment 4.
FALSIFIERS = {
    # Median share of red pixels in the neck band, segment 6. Set on the i1-chain-1 baselines (both arms,
    # both fixtures): at most 0.05 before the scarf, at least 0.23 with it (the official arm's near-grey
    # portrait and a long beard over the neck keep it low there).
    "scarf_neck_red_min": 0.15,
    "camera_face_ratio_max": 0.85,  # median face size, segment 6 / segment 4
}


def steps(fixture: str) -> list[Step]:
    w = _WORDS[fixture]
    table = (_PORTRAIT_OPENING, *_STEPS[1:]) if fixture == "portrait" else _STEPS
    return [Step(seg, kind, words.format(**w), action.format(**w), kind == "scarf") for seg, kind, words, action in table]


def reply_for(fixture: str, step: Step) -> str:
    """The canned director reply for ``step`` in the W22 reply form: the scarf changes the look, and the prompt is
    the protocol's frozen one (:func:`expected_prompt`)."""
    description = DESCRIPTION_WITH_SCARF[fixture] if step.segment >= 4 else DESCRIPTION[fixture]
    changes = "look" if step.appearance_update else "none"
    return (f"Changes: {changes}\nPeople: 1\n{description}\nPlace: As in the first frame.\n"
            f"Prompt: {expected_prompt(fixture, step)}")


def expected_prompt(fixture: str, step: Step) -> str:
    """The LTX prompt the product must compose for ``step`` (checked by the runner)."""
    description = DESCRIPTION_WITH_SCARF[fixture] if step.segment >= 4 else DESCRIPTION[fixture]
    return f"{description} {step.action}"


class CannedTransport:
    """The director's ChatTransport with fixed replies (no model, no sampling).

    The last user turn's text is ``"<label>: <words>"``: the appearance-description request ("Task")
    gets the fixture's description; a seed prompt or a direction gets the reply keyed by its words; the scene
    description request after it (W24, labelled with the prompt) gets that reply again (its description part).
    """

    def __init__(self) -> None:
        self.fixture: str | None = None
        self.calls: list[dict] = []
        self.last: str | None = None

    def use(self, fixture: str) -> None:
        self.fixture = fixture

    def chat(self, payload, timeout_s):  # noqa: ANN001 - the product's ChatTransport protocol
        from i_am_the_director_now.steering.llama_server import ChatReply

        assert self.fixture is not None
        text = payload["messages"][-1]["content"][-1]["text"].rsplit("\n\n", 1)[-1]  # image-first: after the task
        label, _, words = text.partition(": ")
        if label == "Task":
            content = DESCRIPTION[self.fixture]
        elif label.startswith("Prompt of this shot") and self.last is not None:
            content = self.last
        else:
            by_words = {s.words: s for s in steps(self.fixture)}
            content = self.last = reply_for(self.fixture, by_words[words.strip()])
        self.calls.append({"label": label, "words": words, "reply": content})
        return ChatReply(content=content, finish_reason="stop", timings={}, pid=None)
