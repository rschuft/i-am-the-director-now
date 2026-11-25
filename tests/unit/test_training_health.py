"""The training's health hint (post-S13 T2): "Early stage training", "Learning normally" or "Something's wrong,
consider stopping" instead of the raw loss on the progress line (the Owner's decision of 2026-11-25).

Synthetic loss histories only (seeded): the hint is judged at every recorded step of a run, the way the progress line
shows it, and the normal flow-matching bounce (+-30 % around a flat or gently falling mean, with occasional spikes,
logged densely or sparsely) must never read "wrong". Then the failures it must name: a steady divergence, NaN, inf, a
sudden explosion, a huge value; and the job's side: the view carries the state, a non-finite loss never reaches a
JSON view (the API answers, the result curve keeps its finite points).
"""

from __future__ import annotations

import json
import math
import random
import threading
import time
from pathlib import Path

import pytest

from i_am_the_director_now.training import health, jobs

from .test_training import TIMEOUT, TrainRig, _client, _ready_actor, _wait_job
from .training_fakes import _sample, lora_tensors, train_ok, write_safetensors

EARLY, NORMAL, WRONG = health.EARLY, health.NORMAL, health.WRONG

# --- synthetic histories ---------------------------------------------------------------------------------------------


def _mean(kind: str, step: int, total: int, start: float) -> float:
    """The underlying (noise-free) loss of a healthy run at ``step``."""
    if kind == "flat":
        return start
    if kind == "falling":  # gently falling: to 75 % of the start by the end of the run
        return start * (1 - 0.25 * step / total)
    if kind == "decay":  # falls early, then flat (the usual LoRA curve)
        return start * (0.7 + 0.3 * math.exp(-step / (0.15 * total)))
    raise ValueError(kind)


def healthy(seed: int, total: int, kind: str, *, noise: str = "uniform", spikes: float = 0.0,
            every: int = 1, keep: float = 1.0) -> list[tuple[int, float]]:
    """A healthy run: the ``kind`` mean (``flat`` / ``falling`` / ``decay``), each step spread +-30 % around it
    (``uniform``, or ``normal``: a clipped Gaussian), ``spikes`` of the steps 2-6x their value; logged every
    ``every``-th step, each kept with probability ``keep`` (sparse logging)."""
    rng = random.Random(seed)
    start = rng.uniform(0.55, 0.75)
    points = []
    for step in range(1, total + 1):
        m = _mean(kind, step, total, start)
        if noise == "uniform":
            value = m * rng.uniform(0.7, 1.3)
        else:
            value = m * min(1.3, max(0.7, rng.gauss(1.0, 0.15)))
        if spikes and rng.random() < spikes:
            value *= rng.uniform(2.0, 6.0)
        if step % every == 0 and rng.random() < keep:
            points.append((step, round(value, 5)))
    return points


def flat_band(seed: int, total: int) -> list[tuple[int, float]]:
    """The Owner's observation: the loss bouncing 0.5-0.8 from step to step."""
    rng = random.Random(seed)
    return [(step, round(rng.uniform(0.5, 0.8), 5)) for step in range(1, total + 1)]


def states(points: list[tuple[int, float]], total: int | None) -> list[tuple[int, str]]:
    """The hint after each recorded step, as the job's tracker gives it to the progress line."""
    tracker = health.HealthTracker(total)
    return [(step, tracker.add(step, loss)) for step, loss in points]


# --- never a false alarm on the normal bounce ------------------------------------------------------------------------

SEEDS = range(200)
HISTORIES = {  # name -> (points from a seed, total)
    "flat 0.5-0.8": (lambda s: flat_band(s, 1500), 1500),
    "flat +-30 %": (lambda s: healthy(s, 1500, "flat"), 1500),
    "falling +-30 %": (lambda s: healthy(s, 1500, "falling"), 1500),
    "decay +-30 %": (lambda s: healthy(s, 1500, "decay"), 1500),
    "flat gaussian": (lambda s: healthy(s, 1500, "flat", noise="normal"), 1500),
    "flat spiky": (lambda s: healthy(s, 1500, "flat", spikes=0.03), 1500),
    "falling spiky": (lambda s: healthy(s, 1500, "falling", spikes=0.05), 1500),
    "decay spiky": (lambda s: healthy(s, 3000, "decay", spikes=0.03), 3000),
    "flat every 5th": (lambda s: healthy(s, 1500, "flat", every=5), 1500),
    "falling every 10th": (lambda s: healthy(s, 3000, "falling", every=10, spikes=0.03), 3000),
    "flat random 30 %": (lambda s: healthy(s, 1500, "flat", keep=0.3, spikes=0.03), 1500),
    "short 600 spiky": (lambda s: healthy(s, 600, "flat", spikes=0.05), 600),
}


@pytest.mark.parametrize("name", sorted(HISTORIES))
def test_the_normal_bounce_never_reads_wrong(name) -> None:
    make, total = HISTORIES[name]
    for seed in SEEDS:
        points = make(seed)
        seen = states(points, total)
        wrong = [step for step, state in seen if state == WRONG]
        assert not wrong, (name, seed, wrong[:5])
        assert seen[-1][1] == NORMAL, (name, seed, seen[-1])  # it does leave the early stage
        first_normal = next(step for step, state in seen if state == NORMAL)
        assert first_normal > health.early_until(total)


def test_the_property_covers_many_seeded_histories() -> None:
    assert len(HISTORIES) * len(SEEDS) == 2400  # the count reported with T2


def test_a_slow_rise_below_the_margin_is_not_called_wrong() -> None:
    """Conservative on purpose: a 25 % drift up over the run is a borderline the hint lets pass."""
    for seed in range(10):
        rng = random.Random(seed)
        points = [(s, 0.6 * (1 + 0.25 * s / 1500) * rng.uniform(0.7, 1.3)) for s in range(1, 1501)]
        assert all(state != WRONG for _, state in states(points, 1500)), seed


# --- the early stage -------------------------------------------------------------------------------------------------


def test_the_early_stage_is_100_steps_or_a_tenth_of_the_run() -> None:
    assert health.early_until(1500) == 150 and health.early_until(3000) == 300
    assert health.early_until(600) == 100 and health.early_until(None) == 100 and health.early_until(0) == 100
    points = healthy(1, 1500, "flat")
    assert health.assess([], 1500) == EARLY
    assert health.assess(points[:150], 1500) == EARLY
    assert health.assess(points[:151], 1500) == NORMAL


def test_very_short_runs_stay_early_unless_the_loss_breaks() -> None:
    for total in (6, 50, 100):
        points = healthy(3, total, "flat", spikes=0.05)
        assert {state for _, state in states(points, total)} == {EARLY}, total
    assert health.assess([(1, 0.6), (2, float("nan"))], 6) == WRONG
    assert health.assess([(1, 0.6), (2, 250.0)], 6) == WRONG


def test_sparse_logging_waits_for_a_baseline_of_twenty_losses() -> None:
    every_100 = healthy(2, 1500, "flat", every=100)  # 15 losses in the whole run
    assert len(every_100) == 15 and {state for _, state in states(every_100, 1500)} == {EARLY}
    every_20 = healthy(2, 1500, "flat", every=20)  # the baseline's 20th loss at step 400, the next one after it
    seen = dict(states(every_20, 1500))
    assert seen[400] == EARLY and seen[420] == NORMAL and seen[1500] == NORMAL


# --- the failures ----------------------------------------------------------------------------------------------------


def diverging(seed: int, *, total: int = 1500, flat_until: int = 300, end_factor: float = 3.0,
              every: int = 1) -> list[tuple[int, float]]:
    """Healthy (flat +-30 %) until ``flat_until``, then the mean climbs steadily to ``end_factor`` times."""
    rng = random.Random(seed)
    points = []
    for step in range(1, total + 1):
        rise = max(0.0, (step - flat_until) / (total - flat_until))
        if step % every == 0:
            points.append((step, 0.6 * (1 + (end_factor - 1) * rise) * rng.uniform(0.7, 1.3)))
    return points


def test_a_steady_divergence_reads_wrong_once_it_stays_up_and_stays_wrong() -> None:
    for seed in range(20):
        seen = states(diverging(seed), 1500)
        first = next(step for step, state in seen if state == WRONG)
        # The mean passes 1.5x the baseline at step 300 + 1200 * 0.25 = 600 (1.4x at 540); the three windows of 25
        # above it need about 75 more steps (200 seeds: first at 558-761, median 664).
        assert 540 < first < 800, (seed, first)
        assert all(state == WRONG for step, state in seen if step >= first), seed


def test_a_divergence_with_sparse_logging_is_still_found() -> None:
    seen = states(diverging(4, every=5), 1500)
    assert seen[-1][1] == WRONG
    first = next(step for step, state in seen if state == WRONG)
    assert first > 600


def test_a_divergence_from_the_first_step_is_found_after_the_early_stage() -> None:
    seen = states(diverging(5, flat_until=0, end_factor=4.0), 1500)
    assert all(state == EARLY for step, state in seen if step <= 150)
    assert seen[-1][1] == WRONG


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_a_nan_or_infinite_loss_reads_wrong_at_once_and_for_the_rest_of_the_run(bad) -> None:
    points = healthy(6, 1500, "flat")
    broken = points[:399] + [(400, bad)] + points[400:]
    seen = dict(states(broken, 1500))
    assert seen[399] == NORMAL and seen[400] == WRONG and seen[1500] == WRONG
    early = points[:4] + [(5, bad)] + points[5:]
    assert health.assess(early[:5], 1500) == WRONG  # not "early": the loss is broken


def test_a_sudden_explosion_reads_wrong_within_three_losses() -> None:
    points = healthy(7, 1500, "flat")
    exploded = points[:699] + [(s, v * 50) for s, v in points[699:]]  # 0.6 -> ~30, below HUGE
    seen = dict(states(exploded, 1500))
    assert seen[699] == NORMAL and seen[700] == NORMAL and seen[701] == NORMAL and seen[702] == WRONG
    assert seen[1500] == WRONG
    early = points[:39] + [(s, v * 50) for s, v in points[39:]]  # also inside the early stage
    assert dict(states(early, 1500))[42] == WRONG


def test_a_single_spike_is_not_an_explosion_but_a_huge_value_is() -> None:
    points = healthy(8, 1500, "flat")
    one = points[:699] + [(700, 30.0)] + points[700:]
    assert all(state != WRONG for _, state in states(one, 1500))
    two_apart = [(s, 30.0 if s in (700, 703) else v) for s, v in points]
    assert all(state != WRONG for _, state in states(two_apart, 1500))
    huge = points[:699] + [(700, health.HUGE)] + points[700:]
    seen = dict(states(huge, 1500))
    assert seen[699] == NORMAL and seen[700] == WRONG and seen[1500] == WRONG


def test_an_explosion_inside_the_first_twenty_losses_is_caught_only_when_huge() -> None:
    """The documented gap: the baseline is the first twenty losses, so a blow-up among them is its own baseline."""
    points = healthy(9, 1500, "flat")
    inside = points[:9] + [(s, v * 50) for s, v in points[9:]]
    assert health.assess(inside, 1500) == NORMAL
    huge = points[:9] + [(s, v * 1000) for s, v in points[9:]]
    assert health.assess(huge, 1500) == WRONG


# --- the job ---------------------------------------------------------------------------------------------------------


def _live(state: str = "training", total: int = 1500) -> jobs._Live:
    return jobs._Live("train_0000000000000001", "actor_00000000000000aa", "Ada", "adarxk", state=state, total=total)


def test_the_job_view_carries_the_hint_only_while_training() -> None:
    live = _live()
    assert jobs.training_health(live) == EARLY
    live.tracker = health.HealthTracker(1500)
    for step, loss in healthy(10, 1500, "flat")[:400]:
        live.tracker.add(step, loss)
    assert jobs.training_health(live) == NORMAL
    live.tracker.add(401, float("nan"))
    assert jobs.training_health(live) == WRONG
    for state in ("loading", "exporting", "done", "failed"):
        live.state = state
        assert jobs.training_health(live) is None


def test_a_nan_loss_reaches_the_api_as_wrong_and_the_result_keeps_its_finite_points(tmp_path) -> None:
    """A NaN or infinite loss used to reach the JSON views (Starlette refuses NaN: every GET /api/cast failed)."""
    rig = TrainRig(tmp_path)
    at_nan, gate = threading.Event(), threading.Event()

    def nan_then_done(child):
        if child.command != "train":
            train_ok(child)
            return
        child.emit("phase", phase="load")
        child.emit("phase", phase="train", total=6)
        child.emit("step", step=1, total=6, loss=0.61, step_s=0.6)
        child.emit("step", step=2, total=6, loss=float("nan"), step_s=0.6)  # json writes NaN, like the driver
        child.emit("step", step=3, total=6, loss=float("inf"), step_s=0.6)
        at_nan.set()
        gate.wait(TIMEOUT)
        for step in (4, 5, 6):
            child.emit("step", step=step, total=6, loss=0.6, step_s=0.6)
        _sample(child, 6)
        out = Path(child.config["output_dir"]) / "checkpoints" / "step_00006" / "weights.safetensors"
        write_safetensors(out, lora_tensors())
        child.emit("done", checkpoint=str(out), step=6)
        child.exit(0)

    rig.script = nan_then_done
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        aid = _ready_actor(c)["actor_id"]
        assert c.post(f"/api/cast/actors/{aid}/train").status_code == 202
        assert at_nan.wait(TIMEOUT)
        deadline = time.monotonic() + TIMEOUT
        while True:
            r = c.get("/api/cast")
            assert r.status_code == 200, r.text
            running = r.json()["training"]["running"]
            if running and running["step"] == 3:
                break
            assert time.monotonic() < deadline
            threading.Event().wait(0.02)
        assert running["state"] == "training" and running["health"] == WRONG and running["loss"] is None
        gate.set()
        view = _wait_job(c)
        job = view["training"]["last"][aid]
        assert job["state"] == "done" and job["health"] is None and job["loss"] == 0.6
        result = next(a for a in view["actors"] if a["actor_id"] == aid)["training_result"]
        assert result["loss"] == [[1, 0.61], [4, 0.6], [5, 0.6], [6, 0.6]]
        saved = json.loads((rig.settings.training_dir / "results" / job["lora_id"] / "result.json").read_text())
        assert all(math.isfinite(v) for _, v in saved["loss"])
