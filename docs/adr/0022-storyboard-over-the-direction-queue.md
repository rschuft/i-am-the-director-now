---
status: accepted
date: 2026-11-29
decision-makers: the project owner
---

# A storyboard is a draft of keyframe directions rendered through the existing queue

## Context and Problem Statement

The owner wanted to make the keyframes first, with the image model, until there is a storyboard, and then let the
video model build. How are several planned shots kept, and what renders them?

## Decision Drivers

* The owner: "Build the storyboard", after "we should be making keyframes using the image model until we have a
  storyboard and then letting LTX start building."
* Each shot must still start from the previous segment's real last frame.
* No second scheduler, and no new kind of segment.

## Considered Options

* A storyboard as an ordered list of beats, each a keyframe direction prepared ahead, sent into the direction queue
  (chosen).
* Keyframe directions alone ("the micro version", ADR 0021): built first, kept.

## Decision Outcome

Chosen: a storyboard is an ordered list of at most eight beats (the queue's own room). A beat is the movement words
and an optional end keyframe. There is one storyboard per scene and one for the next new scene, kept as a draft in
its own table across restarts until it is cleared or its scene is deleted. Render all and Render from here send beats
in order into the existing direction queue as keyframe directions; the new scene's Render all is the starting-image
submission with beat 1 as the opening. A beat is one direction and is never split. The director writes each beat's
prompt at render time from the real previous frame, the keyframe and the words. A waiting beat can be edited in its
place in line; a beat being made is never changed. The pictures a saved storyboard names are keyframe drafts the
collector keeps.

### Consequences

* Good: rendering, retry, stop, failure and restart behave exactly as for typed directions.
* Good: rendered beats are ordinary history segments; redo rules are unchanged.
* Bad: sending several beats is several queue submissions, not one atomic act.
* Bad: a preview of a beat whose start is not rendered yet is approximate (it starts from a picture).

### Confirmation

`tests/unit/test_storyboard.py`, `tests/contract/test_browser_storyboard.py`, `web/src/storyboardRules.test.ts`,
`tests/windows_gpu/storyboard_smoke.py`.

## More Information

* Authority: `docs/architecture.html` "Storyboard (W42)", "Tips (W42)".
* Code: `domain/storyboard.py`, `domain/runtime_storyboard.py` (`render_storyboard`, `_send_beats`,
  `storyboard_started`), `server/routes_storyboard.py`, migration 26 (`storyboards`), `web/src/Storyboard.tsx`.
* Commits: `5c1df9d` (W42, 2026-11-29).
