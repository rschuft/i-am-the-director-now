"""Slice DC (dev evidence only): does darkness build up across chained segments?

Every arm, fixture, seed, script, end state and metric constant of the slice lives here and is predeclared in
``PREDECLARED.md`` before any DC GPU run. ``prepare.py`` copies DK's two fixture openings, ``edit_dc.py`` makes the K2 /
K2a end frames with the product's image-edit driver, ``render_dc.py`` renders chain steps in-process on the product's
GPU adapter (``LtxAdapter.render``) with the product's continuation mechanics and packaging, ``run.py`` wraps either in
memwatch (+ an nvidia-smi sampler), ``analyze.py`` measures and judges.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUT = REPO / ".local" / "cache" / "darkness-dc"
FIXTURES_DIR = OUT / "fixtures"
EDITS = OUT / "edits"
CHAINS = OUT / "chains"
RUNS = OUT / "runs"
READ = OUT / "read"
DK_FIXTURES = REPO / ".local" / "cache" / "darkness-dk" / "fixtures"  # read only: DK's normalized openings
DK_FIXTURE_SHA256 = {  # DK PREDECLARED / fixtures.json
    "trail": "b7da29a32ac1e5e31114f1f26b47d22146fa765cbf716f5a466661eb00f0bb07",
    "table": "67a4c2bc2985deddf90e7075550f83a9f20a2607522f6cc14215da64c5f5184c",
}

WIDTH, HEIGHT, FPS = 768, 448, 24
FIXTURES = ("trail", "table")
SEEDS = (1001, 2002, 3003)  # chain seeds (DK's); segment k renders with seed + (k - 1)
SEGMENTS = 6
TABLE_SOURCE = REPO / "tests" / "fixtures" / "images" / "person_beside_table.jpg"


def segment_seed(seed: int, segment: int) -> int:
    """LTX noise seed (and the paired image-edit seed) of chain ``seed``'s segment ``segment`` (1-based)."""
    return seed + segment - 1


def fixture_png(fixture: str) -> Path:
    """The fixture's normalized 768x448 opening (DK's, copied): the opening's frame-0 pin."""
    return FIXTURES_DIR / f"{fixture}.png"


# --- Scripts (fixed, neutral wording, no director: direct prompts) ------------------------------------------------
# Every segment's prompt = the scene description + the segment's action + the camera sentence. Segment 1 is DK's
# opening prompt verbatim (trail: DK's; table: DK's after correction C1). Every action ends facing the camera.
DESCRIPTION = {
    "trail": ("A young woman with dark braided hair and a large blue hiking backpack stands on a mountain trail "
              "next to a white yak with a colourful saddle blanket."),
    "table": ("A young woman with long dark hair, wearing a light grey parka with a fur-trimmed hood, sits at a round "
              "wooden table."),
}  # fmt: skip
CAMERA = "The camera stays still."
ACTIONS = {
    "trail": (
        "She slowly turns her head toward the camera, smiles, and raises her free left hand in a small wave.",
        "She lowers her hand, turns her head to look at the yak and gently pats its neck, then turns back to face the "
        "camera and smiles.",
        "She adjusts the shoulder straps of her backpack with both hands, then lets her hands rest and looks into the "
        "camera.",
        "She looks up at the sky for a moment, then looks back at the camera and smiles.",
        "She rests her left hand on the yak's saddle blanket and looks into the camera.",
        "She nods slowly, smiles, and holds still, looking into the camera.",
    ),
    "table": (
        "She lowers her hand from her hood, rests both hands flat on the table, and smiles at the camera.",
        "She tilts her head slightly to one side, then straightens up and looks at the camera.",
        "She folds her hands together on the table and smiles at the camera.",
        "She brushes a strand of hair from her face with her right hand, then rests the hand on the table and looks "
        "at the camera.",
        "She leans back slightly in her chair, then leans forward again and smiles at the camera.",
        "She nods slowly and holds still, looking at the camera.",
    ),
}  # fmt: skip
# K2 / K2a: the end state the image model edits to (segment k's action at its end), "same lighting, same framing".
END_STATES = {
    "trail": (
        "she has turned her head toward the camera, she is smiling, and her free left hand is raised in a small wave",
        "her hands are lowered, she faces the camera and smiles",
        "both of her hands rest on the shoulder straps of her backpack and she looks into the camera",
        "she looks into the camera and smiles",
        "her left hand rests on the yak's saddle blanket and she looks into the camera",
        "she holds still, smiling and looking into the camera",
    ),
    "table": (
        "she has lowered her hand from her hood, both of her hands rest flat on the table, and she smiles at the camera",
        "she sits upright with her hands on the table and looks at the camera",
        "her hands are folded together on the table and she smiles at the camera",
        "her right hand rests on the table and she looks at the camera",
        "she sits upright, leaning slightly forward, and smiles at the camera",
        "she holds still, looking at the camera",
    ),
}  # fmt: skip
EDIT_PROMPT = ("Show the same scene as in Picture 1 a few seconds later: {end}. Keep the same lighting, the same "
               "exposure and colours, the same framing and camera position, the same person, the same clothing and "
               "the same background. Photorealistic.")  # fmt: skip  (DK's, verbatim)
EDIT_SIZE = (1344, 784)  # DK's Qwen output size (768x448's aspect)


def prompt(fixture: str, segment: int) -> str:
    return f"{DESCRIPTION[fixture]} {ACTIONS[fixture][segment - 1]} {CAMERA}"


def edit_prompt(fixture: str, segment: int) -> str:
    return EDIT_PROMPT.format(end=END_STATES[fixture][segment - 1])


# --- Arms --------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Arm:
    name: str
    end_frame: str | None  # None | "current" (K2: edit the segment's own frame 0) | "opening" (K2a: edit the opening's frame 0)
    fixtures: tuple[str, ...] = FIXTURES
    question: str = ""


ARMS = {
    "C0": Arm("C0", None, question="the product default chain"),
    "CK2": Arm("CK2", "current", question="K2 per segment: the segment's frame 0 edited to its end state, pinned last"),
    "CK2a": Arm("CK2a", "opening", question="K2a: every end frame edited from the opening's frame 0, batched"),
}  # fmt: skip
# CK2's segment 1 IS CK2a's segment 1: both edit the opening's frame 0 to segment 1's end state with the same seed and
# prompt, so the inputs are identical; the chains branch at segment 2.
SHARED_FIRST = {"CK2": "CK2a"}
LAST_GUIDE_STRENGTH = 1.0  # DK's (upstream's keyframe example strength)


def edit_still(arm: str, fixture: str, seed: int, segment: int) -> Path:
    if arm in SHARED_FIRST and segment == 1:
        arm = SHARED_FIRST[arm]
    return EDITS / arm / f"{fixture}_{seed}_s{segment}.png"


def chain_dir(arm: str, fixture: str, seed: int) -> Path:
    return CHAINS / arm / f"{fixture}_{seed}"


def segment_dir(arm: str, fixture: str, seed: int, segment: int) -> Path:
    if arm in SHARED_FIRST and segment == 1:
        arm = SHARED_FIRST[arm]
    return chain_dir(arm, fixture, seed) / f"s{segment}"


# --- Metrics (published frames 0..287 of every segment) -----------------------------------------------------------
SEGMENT_FRAMES = 288
HEAD = (8, 20)  # a segment's head window: frames 8..19 (after the 8-frame seam residual has faded out)
TAIL = (276, 288)  # a segment's tail window: its last 12 frames
END = (264, 288)  # end of segment (DK's end window): the last 24 frames
CONTROL = ((130, 142), (150, 162))  # mid-segment pseudo hand-off: the tail -> head geometry (20 frames apart)
FACE_NEED = 4  # kept faces a face window value needs
EDGE_WINDOW = 12  # bounce endpoints (DK): the first / last 12 frames
MID_SKIP = 24  # bounce middle (DK): frames [24, n - 24)
SMOOTH = 25  # bounce curves (DK): centred 25-frame mean (frame) / median (face, >= 5 kept)
FACE_SMOOTH_MIN = 5
BOUNCE_MARGIN = {"frame": 2.0, "face": 3.0}
NOISE_FLOOR = 1.0
T_IDENTITY = 0.307  # the frozen I1 yardstick's T
DK_NOISE = {("trail", "frame"): 2.53, ("trail", "face"): 3.13, ("table", "frame"): 1.00, ("table", "face"): 27.23}
