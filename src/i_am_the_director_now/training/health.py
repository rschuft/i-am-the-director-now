"""The training's health hint (post-S13 T2): one of three plain states instead of the raw loss on the progress line.

The Owner's decision (2026-11-25): the loss, which bounces 0.5-0.8 from step to step, means nothing to him on the
progress line; it shows one short hint instead - :data:`EARLY` "Early stage training" (too early for a fair average),
:data:`NORMAL` "Learning normally" (the smoothed loss is steady or drifting down) or :data:`WRONG` "Something's wrong,
consider stopping" (the smoothed loss climbs and stays up, or a loss is NaN/inf or huge). The texts are the web's
(``web/src/castRules.ts``); this module decides the state from the run's per-step losses, which only the job sees (it
feeds each step's loss to a :class:`HealthTracker`). It changes nothing about the training: a hint, never an action.

**The rule** (:class:`HealthTracker`, one recorded ``(step, loss)`` at a time in step order; sparse logging allowed):

1. **Wrong at once, for the rest of the run:** a loss that is NaN or infinite, or any single loss of at least
   :data:`HUGE` (100; the flow-matching loss of this recipe sits near 0.5-1, so 100 is no bounce). A NaN or a step
   that large has damaged the weights.
2. **The start level:** the median of the first :data:`START_POINTS` (20) recorded losses.
3. **A blow-up, at any time:** the median of the last :data:`BLOWUP_POINTS` (5) losses recorded after those 20 at
   least :data:`BLOWUP_FACTOR` (10) times the start level. A median, so one spike, however tall (below :data:`HUGE`),
   is not one; three of five consecutive losses are.
4. **Early:** until a loss is recorded past :func:`early_until` - ``max(EARLY_STEPS, EARLY_FRACTION * total)``, 100
   steps or the first 10 % of the run, whichever is longer (150 of 1500) - with at least 20 losses recorded before it.
   A run of 100 steps or fewer is early to the end unless rule 1 or 3 fires.
5. **The baseline:** the median of every loss recorded in the early stage (at least 20), fixed when it ends.
6. **A climb that stays up:** after the early stage, the last ``CLIMB_WINDOWS * WINDOW_POINTS`` (3 x 25) losses
   recorded after the baseline's, split into three consecutive windows of 25: the smoothed loss of each window (its
   median, a moving average a spike cannot move) at least :data:`CLIMB_FACTOR` (1.5) times the baseline - all three.
   Fewer losses than that after the baseline: no climb is judged yet.
7. **Holding "wrong":** once rule 3 or 6 has said wrong, it stays wrong while the median of the last
   :data:`WINDOW_POINTS` losses (recorded after the first 20) is at least :data:`HOLD_FACTOR` (1.25) times the
   baseline (the start level while early), so the hint does not flicker while a climb crosses the line.
8. Otherwise **normal** (after the early stage) or **early**.

Why it never mistakes the normal bounce for a failure: losses spread +-30 % around their mean (uniform: a standard
deviation of 17 % of it) give the median of the 25 losses of a window a standard deviation of about 6 % of the mean
and the baseline (150 losses of a 1500-step run) about 2.5 %; the climb needs +50 % in three windows in a row, the
blow-up +900 %. Occasional spikes (a few percent of the steps, a few times the mean) move a median by one rank. Prefer
missing a borderline failure (a slow +25 % rise is "normal"; a blow-up within the first 20 losses is its own start
level, so only rule 1 catches it) to a false alarm: the unit tests judge every recorded step of many seeded noisy
histories (``tests/unit/test_training_health.py``).
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable
from statistics import median

EARLY = "early"
NORMAL = "normal"
WRONG = "wrong"
STATES = (EARLY, NORMAL, WRONG)

EARLY_STEPS = 100  # the early stage lasts at least this many steps ...
EARLY_FRACTION = 0.10  # ... or this part of the run, whichever is longer
START_POINTS = 20  # the first recorded losses: their median is the start level; the baseline has at least these
WINDOW_POINTS = 25  # one smoothing window (its median is the smoothed loss)
CLIMB_WINDOWS = 3  # consecutive windows that must all be up ...
CLIMB_FACTOR = 1.5  # ... by this factor over the baseline
HOLD_FACTOR = 1.25  # "wrong" holds while the latest window stays this far over the baseline
BLOWUP_POINTS = 5  # the latest losses whose median ...
BLOWUP_FACTOR = 10.0  # ... at this factor over the start level is a blow-up
HUGE = 100.0  # a single loss this large is wrong whatever came before


def early_until(total: int | None) -> int:
    """The last step of the early stage for a run of ``total`` steps (None: unknown, the minimum)."""
    return max(EARLY_STEPS, math.ceil(EARLY_FRACTION * total)) if total else EARLY_STEPS


class HealthTracker:
    """The health state of one training run, fed one recorded loss at a time (see the module for the rule); constant
    work per loss. :attr:`state` is :data:`EARLY` until the first loss."""

    def __init__(self, total: int | None) -> None:
        self.last_early = early_until(total)
        self.state = EARLY
        self.broken = False  # rule 1 fired
        self.count = 0
        self.early: list[float] = []  # the early stage's losses (the baseline's)
        self.start: float | None = None
        self.base: float | None = None
        self.tail: deque[float] = deque(maxlen=WINDOW_POINTS)  # the latest losses after the first START_POINTS
        self.recent: deque[float] = deque(maxlen=CLIMB_WINDOWS * WINDOW_POINTS)  # the latest after the baseline's

    def add(self, step: int, loss: float) -> str:
        """Record the loss of ``step``; returns the state after it."""
        value = float(loss)
        if self.broken or not math.isfinite(value) or value >= HUGE:
            self.broken = True
            self.state = WRONG
            return self.state
        self.count += 1
        if self.count > START_POINTS:
            self.tail.append(value)
        if self.base is None and (step <= self.last_early or len(self.early) < START_POINTS):
            self.early.append(value)
            if len(self.early) == START_POINTS:
                self.start = median(self.early)
        else:
            if self.base is None:
                self.base = median(self.early)
            self.recent.append(value)
        self.state = self._judge()
        return self.state

    def _judge(self) -> str:
        if self.start is None:
            return EARLY
        latest = list(self.tail)[-BLOWUP_POINTS:]
        if self.start > 0 and len(latest) == BLOWUP_POINTS and median(latest) >= BLOWUP_FACTOR * self.start:
            return WRONG
        reference = self.start if self.base is None else self.base
        if self.state == WRONG and reference > 0 and self.tail and median(self.tail) >= HOLD_FACTOR * reference:
            return WRONG
        if self.base is None:
            return EARLY
        if self.base > 0 and len(self.recent) == self.recent.maxlen:
            recent = list(self.recent)
            windows = [recent[i:i + WINDOW_POINTS] for i in range(0, len(recent), WINDOW_POINTS)]
            if all(median(w) >= CLIMB_FACTOR * self.base for w in windows):
                return WRONG
        return NORMAL


def assess(points: Iterable[tuple[int, float]], total: int | None) -> str:
    """The state after these ``(step, loss)`` points (in step order; any may be NaN or infinite) of a run of ``total``
    steps; :data:`EARLY` without any."""
    tracker = HealthTracker(total)
    for step, loss in points:
        tracker.add(step, loss)
    return tracker.state
