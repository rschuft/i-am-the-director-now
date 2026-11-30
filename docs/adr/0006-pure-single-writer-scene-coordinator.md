---
status: accepted
date: 2026-11-17
decision-makers: the project owner
---

# One pure, single-writer coordinator owns the scene; a runtime runs its effects

## Context and Problem Statement

Uploads, directions, director replies, render results and deletes arrive concurrently from the page and from two
slow services. Who decides what the scene is, what renders next and what may be published?

## Decision Drivers

* Ordering and publication must be deterministic and testable without files, processes, models or a GPU.
* A stale result must never be published.
* The rules must be readable in one place.

## Considered Options

* A pure state machine that takes one event and returns effects, driven by a runtime that executes them (chosen).
* State transitions spread over request handlers and worker callbacks: excluded by the module boundaries (the "Component responsibilities and boundaries" table: `server/api.py` must not own render state transitions).

## Decision Outcome

Chosen: `Coordinator.handle(event)` performs no I/O, starts no thread and reads no clock. It returns the effects to
run, ordered state events and changed records. `SceneRuntime` is the single writer around it: every event is handled
under one lock, in arrival order; effects run on two lanes, one thread each (director, GPU); the publish runs inside
the critical section; each step's changes are saved in one database transaction before another event is handled.

### Consequences

* Good: every coordination rule is covered by in-memory tests; a new feature is a new event and handler.
* Good: events get one strictly increasing sequence number, which the page resumes from.
* Bad: everything that must be atomic with a decision runs under the one lock, so slow work there delays every reader.
* Bad: any GPU work that does not go through the coordinator needs its own exclusion rule. Amended by
  [ADR 0023](0023-one-owner-of-gpu-work.md) (W46a, 2026-11-29): such work registers with the one owner of GPU work,
  whose single rule decides whether it may start.

### Confirmation

`tests/unit/test_scene_runtime.py::test_coordinator_is_pure` and `::test_domain_never_imports_torch`; the coordinator's
transition tests in `tests/unit/`.

## More Information

* Authority: `docs/architecture.html` requirements table (Scene authority), "Component responsibilities and
  boundaries" (dependency direction), "Render transactions and concurrency", slice S06.
* Code: `domain/coordinator.py` and its `coordinator_*` parts, `domain/types.py`, `domain/runtime.py`,
  `domain/runtime_core.py` (`_deliver`, `_apply`, `_absorb`), `domain/runtime_support.py` (`_Lane`).
* Commits: `95f380e` (S06, 2026-11-17); `c570e00` (split into parts with no behaviour change, W9b, 2026-11-27).
