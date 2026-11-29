---
status: accepted
date: 2026-11-17
decision-makers: the project owner
---

# Keep what was requested apart from what was observed

## Context and Problem Statement

The user asks for an action; the director writes a prompt; the video model renders something. The render may not
show what was asked. What may the app record as true about the scene?

## Decision Drivers

* The video model's success is never guaranteed.
* The director's next request must not be built on a claim nobody checked.
* Records must let a reader tell a request from a visual observation.

## Considered Options

* Separate fields and provenance for requests and observations, with no automatic promotion (chosen).
* Treat a committed render as proof that its request happened: rejected ("Never automatically promote requested to
  observed").

## Decision Outcome

Chosen: a revision keeps the user's words verbatim, the resolved prompt and how it was directed as separate fields. An
accepted render advances the scene context with the request recorded as requested. Visual descriptions carry their
origin (observed, requested by a revision, or kept unchanged) and are probabilistic. A seed prompt is a requested
action. Diagnostics return user-stated, planned, rendered and visually observed facts as distinct labelled fields.
With the director off, the typed text is only ever a requested beat.

### Consequences

* Good: a wrong render cannot poison the scene memory with a false fact.
* Good: the history can say honestly what was asked and what was rendered.
* Bad: the director re-reads the current frame for every direction instead of trusting its memory.

### Confirmation

`tests/unit/test_scene_context.py`; the diagnostics routes' tests in `tests/unit/test_api.py`.

## More Information

* Authority: `docs/architecture.html` "Grounded scene record and memory budget", "Director output contract and safe
  behavior", "Non-negotiable contracts" (Direction), "The director leads the prompt (W22)"; `AGENTS.md` ("Always
  separate requested action from observed scene changes").
* Code: `steering/scene_context.py`, `domain/coordinator_gpu.py` (`_on_published`), `persistence/store.py`
  (`scene_context`, the `observed` column), `server/views.py` (`scene_context_view`, `director_context_view`).
* Commits: `6dd09f9` (S02, 2026-11-17), `3604467` (persisted, S10, 2026-11-18), `8c65d1f` (W22, 2026-11-27).
