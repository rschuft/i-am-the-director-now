---
status: accepted
date: 2026-11-29
decision-makers: the project owner
---

# One owner decides what may use the GPU

## Context and Problem Statement

The GPU does one thing at a time, and some of its work needs all of it: a starting image (Fit, Generate) and an
actor's LoRA training run with the video worker stopped. Before W46a, whether GPU work could start was decided in
several places: the coordinator's active job, the runtime's render pause, the GPU lane's backlog and, since W45, the
keyframe-busy checks. The architecture review of 2026-11-29 found the cost (F1): keyframe edits, storyboard end
pictures and video-model previews ran on the GPU lane outside every one of those checks, so a training could stop the
worker under a preview, and an edit asked during a training failed with a memory error instead of a plain reason. W45
fixed F1 by adding checks; nothing stopped the next new kind of GPU work from needing its own. Who decides whether GPU
work may start?

## Decision Drivers

* One GPU job at a time, and an exclusive job (a starting image, a training) never beside video work
  (ADR 0004, "Resident inference services and GPU memory custody").
* The refusals the user sees stay W45's plain reasons.
* A new kind of GPU work must not need a check of its own to be safe.
* No new framework or library; the coordinator stays pure (ADR 0006).

## Considered Options

* One object owns the GPU's work and answers "may this start now, and if not, why" for every kind (chosen).
* Keep the checks where each kind of work is (W45's state): every new kind adds a check, and the checks drift apart.
* Move all GPU work into the coordinator's transactions: end pictures and previews are not scene revisions, and the
  pure coordinator would have to model image-model jobs and runner holds.

## Decision Outcome

Chosen: `GpuOwner` (`application/runtime_gpu.py`) owns the GPU lane (its thread, backlog and running item), the hold an
exclusive job takes, the GPU work outside the coordinator (end pictures and previews, registered from their acceptance
until they end), early work (the image model loaded ahead of a keyframe edit), the worker's restart after a crash and
the room check at each hand-over to video work. `GpuOwner.refusal(work)` is the one rule, for every `GpuWork` kind:
renders, end pictures and previews wait their turn on the lane and are refused only while an exclusive job holds the
GPU; a starting image or a training needs the whole GPU (no other exclusive job runs, and nothing renders, waits to
render, is directed for a render, or runs or waits on the lane). `GpuOwner.take` is that rule checked and held in one
step. The runtime's methods that the server, the runners and the tests call (`training_busy_reason`, `pause_renders`,
`stop_renderer`, `gpu_view`, ...) delegate to it.

### Consequences

* Good: a new kind of GPU work is a new `GpuWork` kind under the same rule, not a new check.
* Good: the rule is tested on its own, on a stub host (`tests/unit/test_gpu_owner.py`).
* Bad: the owner shares the runtime's lock and reads the scene through it, so it is not separable from the runtime.
* Bad: end pictures and previews must register and release their claim at each place they end.

### Confirmation

`tests/unit/test_gpu_owner.py` (the rule per kind, the hold), `tests/unit/test_keyframe_gpu_exclusion.py` (W45's
scenarios, unchanged), `tests/unit/test_training_c2a.py::test_nothing_loads_on_the_gpu_while_a_training_holds_it`;
the real check `tests/windows_gpu/gpu_owner_smoke.py` (an end picture, a render guided by it, a starting image refused
while it renders).

## More Information

* Authority: `docs/architecture.html` "Declared ports and one owner of GPU work", "Correctness fixes from the
  architecture pass (W45)"; ADR 0004, ADR 0006.
* Code: `application/runtime_gpu.py` (`GpuOwner`, `GpuWork`, `GpuMixin`), `application/runtime_keyframes.py`
  (`_end_keyframe_job`), `application/runtime_storyboard.py` (`make_beat_picture`).
* W46a (2026-11-29). Since W46b the code lives in `application/` (it was `domain/runtime_gpu.py`); the rule is
  unchanged.
* Added by ADR 0031 (2026-11-30): the owner also decides how a picture's image model finds room beside the video worker
  or takes its place (`GpuOwner.make_picture`), and nothing that loads a model, the take-over included, goes ahead while
  another model's process may still be there.
