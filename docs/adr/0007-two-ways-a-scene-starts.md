---
status: accepted
date: 2026-11-17
decision-makers: the project owner
---

# A scene starts as a literal anchor or as a seeded opening

## Context and Problem Statement

The user supplies a starting image and, optionally, words. What does each combination mean, and which frame does the
scene continue from?

## Decision Drivers

* The first frame the user sees must be the picture they chose.
* Continuity must begin from a committed frame, never from an assumption.
* No mode picker: the inputs themselves say what is meant.

## Considered Options

* Two meanings selected by the inputs: image only, or image plus seed prompt (chosen).
* A separate user-facing mode picker: not built ("There is no separate user-facing mode picker").

## Decision Outcome

Chosen:

* **Literal anchor.** Image only. The normalized upload is committed as anchor A0 in an anchor-only bundle; nothing
  renders until the first direction.
* **Seeded opening.** Image plus seed prompt. The normalized upload is the literal first frame; the prompt describes
  the action that starts from it; the opening renders with the upload replacing frame 0; A0 is the canonical last
  frame of that render, never the upload. A continuation sent early waits until A0 is committed.

Known limit of the pinned model: a seed prompt cannot change the setting or look of the image.

Amended on 2026-11-24: the cut of the upload is placed around detected faces or dragged by the user (U4); for Fit and
Generate the first frame is a picture the local image model made, which then is the scene's normalized upload (S1).

### Consequences

* Good: one rule for where continuity starts; the same rendering path as a continuation.
* Bad: an opening that fails leaves the scene failed; the user starts it again as a new scene with one click (W6).

### Confirmation

The coordinator refuses to publish a seeded opening whose anchor is the upload (`domain/coordinator_gpu.py`, `_on_packaged`): `tests/unit/test_coordinator.py::test_seeded_opening_never_commits_the_upload_as_a0`; the two modes in `tests/unit/test_coordinator.py::test_literal_upload_commits_a0_and_publishes_it_as_an_anchor_only_bundle` and `::test_continuation_waits_for_the_seeded_a0`; persisted apart in `tests/unit/test_scene_runtime.py::test_literal_and_seeded_epochs_are_persisted_distinctly`; a failed opening started again as a new scene in `tests/unit/test_start_again.py`.

## More Information

* Authority: `docs/architecture.html` "Starter image modes", "Context lifecycle", "Render transactions and
  concurrency"; `AGENTS.md` "Execution rules"; `docs/implementation-readiness.md` item 2.
* Code: `domain/coordinator.py` (seed mode), `domain/coordinator_gpu.py` (`_dispatch_gpu`), `application/runtime_seed.py`.
* Commits: `9df3461` (S04, anchors, 2026-11-17), `95f380e` (S06, 2026-11-17).
