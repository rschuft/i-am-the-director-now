---
status: accepted
date: 2026-11-29
decision-makers: the project owner
---

# A storyboard is a draft of keyframe directions rendered through the existing queue

## Context and Problem Statement

The project owner wanted to make the keyframes first, with the image model, until there is a storyboard, and then let the
video model build. How are several planned shots kept, and what renders them?

## Decision Drivers

* The project owner: "Build the storyboard", after "we should be making keyframes using the image model until we have a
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

### Amendment: pictures first, video once (W44, 2026-11-29)

The project owner tried the storyboard: adding a beat did not make its picture, a second text box asked for more words, and
"Render" was the wrong choice. The storyboard's purpose is to plan and check the story cheaply in pictures, then spend
video time once. Amended decision:

* Confirming a beat's words makes its end picture with the image model, through the keyframe edit path (no other GPU
  path). The director first writes the moment the beat ends on from the picture the beat starts from and the words
  ("Ends on", shown and editable; a shipped guidance file, `config/director.endframe.default.md`); with the director
  off the words fill the edit's description, and the card says so. The video model still gets the movement words.
* Each picture is made from the one before it (a later request waits for an earlier one). A beat keeps its last five
  pictures and the user can step back. When an earlier picture changes (or beats are inserted, moved or deleted), a
  later picture made from the old one is marked on its card, never remade by itself.
* "Make the video (n beats)" is its own step with a one-line confirmation (what starts, about how long); Render all
  is gone. A deleted beat can be put back until the storyboard's next change.
* Good: the plan is seen before any video time is spent; the end picture's words are written for the image model.
* Bad: a director request per confirmed beat (about 1-3 s on the CPU, on its background slot); the history keeps up to
  five pictures per beat on disk until the storyboard is cleared.

### Amendment: the card does the beat's own work (W47s, 2026-11-29)

The W44 walkthrough found two of the user's tasks reached only through other places: a picture of the user's own for a
beat (three levels deep under More) and redoing a made beat's segment (only in History). Amended decision: a beat's
card offers "Upload a picture" (one click to the file dialog; the picture joins the beat's history) and, once its video
is made, "Redo segment N", which opens the History's own redo form under the cards (redo rules unchanged). After Stop or
Make the video the next beat's box takes the focus back. The other picture sources stay under More.

### Confirmation

`tests/unit/test_storyboard.py`, `tests/unit/test_storyboard_pictures.py`, `tests/contract/test_browser_storyboard.py`,
`web/src/storyboardRules.test.ts`, `tests/windows_gpu/storyboard_smoke.py`, `tests/windows_gpu/storyboard_pictures_smoke.py`;
W47s: `tests/contract/test_browser_storyboard.py::test_an_upload_from_the_card_focus_after_stop_and_a_made_beats_redo`.

## More Information

* Authority: `docs/architecture.html` "Storyboard", "Tips".
* Code: `domain/storyboard.py`, `application/runtime_storyboard.py` (`render_storyboard`, `_send_beats`,
  `storyboard_started`), `server/routes_storyboard.py`, migration 26 (`storyboards`), `web/src/Storyboard.tsx`.
* Commits: `f6334ca` (W42, 2026-11-29); W44 (2026-11-29): `steering/endframe.py`,
  `application/runtime_storyboard.py` `make_beat_picture`, `web/src/Storyboard.tsx`.
