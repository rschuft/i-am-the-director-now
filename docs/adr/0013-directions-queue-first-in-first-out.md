---
status: accepted
date: 2026-11-27
decision-makers: the project owner
---

# Directions queue first in, first out; a failed one holds the queue

## Context and Problem Statement

A render takes longer than typing the next direction. What happens to directions entered while one renders, and
what happens to the ones behind a direction that fails or is cut off?

## Decision Drivers

* The project owner's decision: "Several entered directions should queue."
* No direction is dropped silently.
* Each direction must be resolved against the scene as the ones before it actually left it.

## Considered Options

* A first-in-first-out queue with a cap, persisted with its scene (chosen).
* The earlier rule: one active render and at most one pending direction, the newest replacing it (replaced).

## Decision Outcome

Chosen: one GPU render at a time; directions entered meanwhile wait in order, each becoming its own segment. At most
eight wait (a split direction's parts count once); a ninth is refused and the page keeps the words. A waiting
direction is directed only when it is first in line and nothing renders, so the director sees the real previous
result. It renders with the reference set the scene had when it was typed. The user can remove a waiting direction
or stop the queue; a new scene and deleting the scene clear it; playback never does. A direction that fails first in
line holds the queue until it is retried or removed. A render cut off by a worker crash or an app stop is not a
failure: it ends its revision and runs again once, as a new revision, first in line. The queue is persisted and
restored at startup. A redo of the latest segment runs before the waiting directions.

### Consequences

* Good: typing ahead works, in the order typed, across a restart.
* Good: the storyboard (ADR 0022) needs no scheduler of its own.
* Bad: a failure stops everything behind it until the user acts.
* Bad: the render in progress is never interrupted, even when the user has moved on (amended by W47, 2026-11-29: a
  new starting picture stops the segment being made for the scene it replaces, ADR 0024; Stop, Remove and the queue's
  other actions still never interrupt it). Amended by ADR 0032 (W83, 2026-12-02): continuing another scene clears
  the left scene's queue the same way (the reason "another scene"), in the continue's own step.

### Amendment: a restored queue that waits for an answer (W66, 2026-12-01)

A queue restored at a launch without the length model (its scene never answered), or without the director's, waited only
because its start was not sent: any other event's scheduling started it. Amended decision, the smallest rule that holds:

* **The line waits, in one place.** The coordinator's scheduling (`_startable`) starts nothing of the line until
  `QueueResumed`. New directions and Retries take their usual place in the line and wait with it, so its order never
  changes. Starting them alone would put them before what was typed first.
* **A redo of the latest segment runs.** It is not in the line, it is made before it anyway, and its own models were
  asked for. What needs an empty line is refused and names the way on.
* **The director holds only what needs it.** Until it is answered, the question holds the whole line. After a no, the
  directions typed as-is go on up to the first that needs the director (`QueueHold.DIRECTED`). A line of only such
  directions is not held for it, so a missing director leaves no dead end: download it, start it again, remove or edit
  the direction, or Stop.
* **A re-run still comes first** when the line goes on, and is not in it until then, so it keeps no job from the GPU
  (ADR 0023). Stop, a new scene, deleting it and a Retry of its direction end it. An app closed while it waits restores
  it again from its record (`interrupted`, never made again) while no segment was made after it.
* The page shows what the queue waits for with the button to go on, also after a no or a question that was refused.

### Confirmation

`tests/unit/test_direction_queue.py`, `tests/unit/test_interrupted_retry.py`, `tests/unit/test_queue_hold.py`,
`tests/contract/test_browser_queue.py`, `tests/contract/test_browser_queue_hold.py`, `web/src/queueRules.test.ts`.

## More Information

* Authority: `docs/architecture.html` "Direction queue policy", "Direction queue", "Retry, interrupted
  renders and a GPU worker crash (W3)".
* Code: `domain/coordinator.py` (queue, `_held`, `_fail`), `domain/coordinator_directions.py`,
  `domain/coordinator_records.py` (`MAX_WAITING_DIRECTIONS`), `persistence/store.py` (`sessions.queue_json`,
  migration 21), `application/runtime_directions.py`.
* Commits: `2fadded` (W2, 2026-11-27), `d1fa770` and `2711ccc` (W3, 2026-11-27).
