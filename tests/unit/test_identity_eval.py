"""The I1 identity/ageing yardstick (dev/identity_eval): frozen thresholds, verdicts, measures, protocol.

Evaluation tooling only: the app must never import it (or OpenCV). The face-model tests need the two
OpenCV Zoo models fetched by ``dev/identity_eval/fetch_models.py`` and skip without them.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "dev"))

from identity_eval import protocol as P  # noqa: E402
from identity_eval import thresholds  # noqa: E402
from identity_eval.metrics import Gate, join_metrics, sample_indices, skin_lab, texture_energy  # noqa: E402
from identity_eval.verdict import ageing_verdict, identity_verdict, seam_verdict  # noqa: E402

CFG = {"max_drop": 0.15, "min_measurable_segments": 4}
AGE = {"max_abs_lightness_shift": 4.0, "max_abs_chroma_shift": 6.0, "texture_gain": [0.8, 1.25]}


def test_the_app_never_imports_the_yardstick_and_opencv_only_for_the_cast() -> None:
    """Post-S13 L1a: OpenCV became a runtime dependency for the Cast's face detector (``cast/faces.py`` only, imported
    when the cast first detects); the app still never imports the yardstick, and starting it imports neither."""
    texts = {p: p.read_text(encoding="utf-8") for p in (REPO / "src").rglob("*.py")}
    assert [p for p, t in texts.items() if "import identity_eval" in t or "from identity_eval" in t] == []
    # Post-S13 C2c: also the training's background step (vendored/foreground.py), imported only in its child process.
    assert sorted(p.name for p, t in texts.items() if "import cv2" in t) == ["faces.py", "foreground.py"]
    code = (
        "import sys, i_am_the_director_now.__main__, i_am_the_director_now.server.api, i_am_the_director_now.application.runtime;"
        "print('cv2' in sys.modules, any(m.startswith('identity_eval') for m in sys.modules))"
    )
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, check=True, creationflags=0x08000000)
    assert out.stdout.split() == ["False", "False"]


def test_the_thresholds_file_is_the_frozen_one() -> None:
    th = thresholds.load()
    assert th.sha256 == thresholds.FROZEN_SHA256
    assert th.gate == Gate(0.9, 48.0, True, 4)
    assert th.identity["T"] == 0.307 and th.identity["max_drop"] == 0.15 and th.identity["segments"] == P.SEGMENTS
    assert th.seams["frames_per_segment"] == 288 and th.cost["max_time_ratio"] == 1.35


def test_a_changed_thresholds_file_is_refused(tmp_path: Path) -> None:
    changed = tmp_path / "thresholds.json"
    changed.write_bytes(thresholds.THRESHOLDS_FILE.read_bytes().replace(b'"T": 0.307', b'"T": 0.300'))
    with pytest.raises(thresholds.ThresholdsChanged):
        thresholds.load(changed)
    assert thresholds.load(changed, check_frozen=False).identity["T"] == 0.300


def test_identity_verdict() -> None:
    assert identity_verdict([0.6, 0.5, 0.55, None, 0.5, 0.52], 0.307, CFG)["passed"]
    below = identity_verdict([0.6, 0.5, 0.30, 0.5, 0.5, 0.52], 0.307, CFG)
    assert not below["passed"] and below["below_T"] == [3]
    drop = identity_verdict([0.7, 0.6, 0.6, 0.5, 0.5, 0.5], 0.307, CFG)
    assert not drop["passed"] and not drop["drop_ok"]
    few = identity_verdict([0.6, None, None, 0.6, None, 0.6], 0.307, CFG)
    assert not few["passed"] and few["measurable"] == 3
    last_unmeasurable = identity_verdict([0.6, 0.6, 0.6, 0.55, 0.5, None], 0.307, CFG)
    assert last_unmeasurable["passed"] and last_unmeasurable["drop"]["last"] == 5


def test_ageing_verdict() -> None:
    first = {"L": 60.0, "C": 15.0, "texture": 1.0}
    assert ageing_verdict(first, {"L": 57.0, "C": 19.0, "texture": 1.2}, AGE)["status"] == "pass"
    darker = ageing_verdict(first, {"L": 55.5, "C": 15.0, "texture": 1.0}, AGE)
    assert darker["status"] == "fail" and darker["checks"] == {"lightness": False, "chroma": True, "texture": True}
    assert not ageing_verdict(first, {"L": 60.0, "C": 15.0, "texture": 1.3}, AGE)["checks"]["texture"]
    assert ageing_verdict(first, {"L": None, "C": 15.0, "texture": 1.0}, AGE)["status"] == "unmeasurable"


def test_seam_verdict() -> None:
    cfg = {"max_ratio_to_median": 1.5, "frames_per_segment": 288}
    ok = {"join_step_luma": 2.0, "within_step_median": 1.5, "within_step_p90": 2.5, "within_step_max": 4.0}
    p90 = {"join_step_luma": 3.0, "within_step_median": 1.0, "within_step_p90": 3.5, "within_step_max": 4.0}
    big = {"join_step_luma": 5.0, "within_step_median": 1.0, "within_step_p90": 3.5, "within_step_max": 4.0}
    assert seam_verdict([ok, p90], [288, 288, 288], cfg)["passed"]
    assert not seam_verdict([big], [288, 288], cfg)["passed"]
    assert not seam_verdict([ok], [288, 287], cfg)["passed"]


def test_measures_on_synthetic_frames() -> None:
    assert sample_indices(288, 24.0, 2.0) == list(range(0, 288, 12))
    grey = np.full((112, 112, 3), 119, np.uint8)  # sRGB 119 is about L* 50, a* = b* = 0
    lightness, a, b = skin_lab(grey)
    assert abs(lightness - 50.0) < 0.5 and abs(a) < 0.01 and abs(b) < 0.01
    rng = np.random.default_rng(0)
    noisy = np.clip(grey.astype(int) + rng.integers(-40, 40, grey.shape), 0, 255).astype(np.uint8)
    assert texture_energy(noisy) > 10 * texture_energy(grey) + 1e-6
    left = np.zeros((40, 8, 8, 3), np.uint8) + np.arange(40, dtype=np.uint8)[:, None, None, None]
    right = left + 41
    j = join_metrics(left, right, window=36)
    assert j["join_step_luma"] == pytest.approx(2.0, abs=1e-6) and j["within_step_median"] == pytest.approx(1.0, abs=1e-6)


def test_the_canned_director_composes_the_protocol_prompts_through_the_product_director(tmp_path: Path) -> None:
    from i_am_the_director_now.inference import recipe
    from i_am_the_director_now.steering.director import AnchorRef, Director
    from i_am_the_director_now.steering.prompt_loader import PromptLoader
    from i_am_the_director_now.steering.scene_context import SceneContext

    assert (P.WIDTH, P.HEIGHT) in recipe.SIZES
    prompts = PromptLoader(REPO / "config" / "director.system.default.md", tmp_path / "director.system.md")
    transport = P.CannedTransport()
    director = Director(transport, prompts, "canned")
    sha = prompts.current().sha256
    for fixture in P.FIXTURES:
        transport.use(fixture)
        image = REPO / "tests" / "fixtures" / "images" / P.IMAGE[fixture]
        steps = P.steps(fixture)
        assert [s.kind for s in steps] == ["opening", "head_away", "head_back", "scarf", "camera", "neutral"]
        result = director.resolve_opening(image, steps[0].words, sha)
        assert result.enhanced and result.prompt == P.expected_prompt(fixture, steps[0])
        appearance = result.appearance
        for step in steps[1:]:
            context = SceneContext(epoch=1, context_revision=step.segment, anchor_revision=step.segment, appearance=appearance,
                                   appearance_origin="observed", appearance_revision=1)  # fmt: skip
            result = director.resolve_direction(AnchorRef("a", image, step.segment), step.words, context, sha)
            assert result.enhanced and result.prompt == P.expected_prompt(fixture, step), step.kind
            assert (result.appearance_origin == "requested") == (step.kind == "scarf")
            appearance = result.appearance
        assert "scarf" in appearance


def test_protocol_revision_widens_only_the_portrait_opening_and_freezes_the_falsifiers() -> None:
    table, portrait = P.steps("table"), P.steps("portrait")
    assert P.PROTOCOL_ID == "i1-chain-2"
    assert "pulls back" in portrait[0].action and "pulls back" not in table[0].action
    assert [(s.segment, s.kind) for s in table] == [(s.segment, s.kind) for s in portrait]
    assert [s.action for s in portrait[1:]] == [a.format(p="man", she="he", her="his") for _, _, _, a in P._STEPS[1:]]
    assert [s.action for s in table] == [a.format(p="woman", she="she", her="her") for _, _, _, a in P._STEPS]
    assert P.FALSIFIERS == {"scarf_neck_red_min": 0.15, "camera_face_ratio_max": 0.85}


def test_the_chain_size_option_takes_two_stage_sizes_only() -> None:
    import argparse

    from identity_eval.run_chain import parse_size

    assert parse_size("1536x896") == (1536, 896) and parse_size("768X448") == (768, 448)
    for bad in ("1280x720", "1280", "x704", "0x64", "-64x64", "1280x704x2"):
        with pytest.raises(argparse.ArgumentTypeError):
            parse_size(bad)


def test_the_scarf_falsifier_reads_the_neck_band() -> None:
    from identity_eval.score_run import red_fraction

    frame = np.full((448, 768, 3), 128, np.uint8)
    frame[300:400, 300:400] = (120, 10, 30)  # a dark red scarf right under the face box
    frame[0:448, 0:150] = (150, 20, 20)  # red furniture at the side, outside the band
    assert red_fraction(frame, (300.0, 200.0, 100.0, 100.0)) == pytest.approx(1.0)
    assert red_fraction(frame, (450.0, 100.0, 100.0, 100.0)) == 0.0
    assert red_fraction(frame, None) is None


def test_face_models_separate_the_two_fixtures() -> None:
    from identity_eval.d5d import REFERENCE_IMAGES
    from identity_eval.eval_models import ModelUnavailable
    from identity_eval.faces import FaceModels, cosine
    from identity_eval.media_io import load_rgb
    from identity_eval.metrics import reference_embedding

    try:
        models = FaceModels()
    except ModelUnavailable:
        pytest.skip("eval models not fetched (dev/identity_eval/fetch_models.py)")
    table, portrait = (reference_embedding(models, load_rgb(p)) for p in REFERENCE_IMAGES.values())
    assert cosine(table, table) == pytest.approx(1.0)
    assert cosine(table, portrait) < thresholds.load().identity["T"]
