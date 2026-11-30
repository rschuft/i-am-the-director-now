"""The H1 hand-off tooling (tests/windows_gpu/identity_eval): the join probe's measures and predeclared classes, and the latent
statistics behind the decode-only continuity what-ifs. Evaluation tooling only; CPU."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tests" / "windows_gpu"))

from identity_eval import join_probe as J  # noqa: E402


def _frames(n: int, level: float, contrast: float, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.standard_normal((n, 64, 96, 1)) * 30.0
    return np.clip(level + contrast * base, 0, 255).repeat(3, axis=-1)


def test_the_probe_compares_the_first_new_frames_with_the_regenerated_prefix() -> None:
    prefix = np.repeat(_frames(1, 100.0, 1.0), 25, axis=0)  # one still picture
    head = np.concatenate([prefix, prefix[13:16] + 2.0])  # the same pictures, 2 levels lighter
    step = J.join_step(head)
    assert step.d_luma == pytest.approx(2.0, abs=0.05)
    assert step.std_ratio == pytest.approx(1.0, abs=0.01) and step.detail_ratio == pytest.approx(1.0, abs=0.05)
    # Only frames 13..24 and 25..27 count: changing frames 0..12 changes nothing.
    changed = head.copy()
    changed[:13] = 0
    assert J.join_step(changed) == step
    with pytest.raises(ValueError):
        J.join_step(head[:27])


def test_detail_is_unnormalised_high_pass_energy() -> None:
    flat = _frames(1, 100.0, 1.0)[0]
    assert J.frame_stats(flat * 0.5).detail == pytest.approx(J.frame_stats(flat).detail * 0.25, rel=1e-6)
    softer = J.step_between(_frames(12, 100.0, 1.0), _frames(3, 100.0, 0.9, seed=1))
    assert softer.detail_ratio == pytest.approx(0.81, abs=0.04) and softer.std_ratio == pytest.approx(0.9, abs=0.02)


def test_predeclared_classes_and_join_thresholds() -> None:
    a2_table_1_2 = J.JoinStep(2.15, 0.992, 0.902)
    assert J.step_class(a2_table_1_2) == "present"
    assert J.step_class(J.JoinStep(0.4, 1.005, 0.98)) == "absent"
    assert J.step_class(J.JoinStep(0.77, 0.984, 0.947)) == "between"
    assert J.step_class(J.JoinStep(0.0, 0.979, 1.0)) == "present"  # std outside 1 +- 0.02
    assert J.step_class(J.JoinStep(0.0, 1.0, 0.93)) == "present"  # detail <= 0.93
    assert J.meets_join_thresholds(J.JoinStep(0.7, 1.015, 0.93), "table") == (True, [])
    assert J.meets_join_thresholds(J.JoinStep(-0.71, 1.0, 1.0), "table") == (False, ["luma"])
    assert J.meets_join_thresholds(J.JoinStep(0.0, 0.984, 0.5), "portrait") == (False, ["std"])  # detail: table only
    assert J.meets_join_thresholds(J.JoinStep(0.0, 1.0, 0.92), "table") == (False, ["detail"])


torch = pytest.importorskip("torch")
from identity_eval import latent_stats as L  # noqa: E402


def _latent(seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(1, 8, 12, 3, 5, generator=g)
    x[:, :, 4:] = x[:, :, 4:] * 0.8 + 0.3  # generated frames flatter and shifted
    return x.to(torch.bfloat16)


@pytest.mark.parametrize("form", L.FORMS)
def test_pinned_frames_are_bit_equal_and_generated_frames_exactly_affine_mapped(form: str) -> None:
    x = _latent()
    affine = L.fit(x, 4, form)
    y = L.apply(x, affine, 4)
    assert y.dtype == x.dtype and torch.equal(y[:, :, :4], x[:, :, :4])
    expected = (x[:, :, 4:].float() * affine.gain.view(1, -1, 1, 1, 1) + affine.offset.view(1, -1, 1, 1, 1)).to(x.dtype)
    assert torch.equal(y[:, :, 4:], expected)
    assert torch.equal(x, _latent())  # the input is not modified


def test_the_forms_match_what_they_claim() -> None:
    x = _latent(1).float()
    mp, vp = L.moments(x, 1, 4)
    for form in L.FORMS:
        a = L.fit(x, 4, form)
        mg, vg = L.moments(L.apply(x, a, 4), 4, 7)
        assert torch.allclose(mg, mp, atol=1e-5)  # every form matches the channel means
        if form == "channel":
            assert torch.allclose(vg, vp, rtol=1e-4)
        if form == "pooled":
            assert float(vg.mean()) == pytest.approx(float(vp.mean()), rel=1e-4) and len(set(a.gain.tolist())) == 1
        if form == "mean":
            assert torch.equal(a.gain, torch.ones_like(a.gain))
    a = L.fit(x, 4, "channel")
    assert a.pooled_gain == pytest.approx(1 / 0.8, rel=0.15) and a.mean_shift > 0.1
    with pytest.raises(ValueError):
        L.fit(x, 4, "other")
    with pytest.raises(ValueError):
        L.fit(x[:, :, :6], 4, "mean")
