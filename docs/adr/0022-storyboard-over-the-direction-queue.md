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

### Amendment: a scene starts, and starts again, with its whole storyboard (W66, 2026-12-01)

The user asked for the whole storyboard's video, but Start again made a new scene of the opening alone, and the board
stayed with the failed scene, where the page does not show it. The beats were also sent after the new scene had started,
one by one: an opening that failed at once (a refused memory check, say) left them unsent. Amended decision:

* The scene start takes its storyboard with it. The coordinator's one step opens the scene and queues the beats behind
  it (`SeedSubmitted.then`), and its one transaction moves the board. All of it is accepted, or nothing changes. Make
  the video of a new scene and Start again share this. Sending beats into a scene that runs is still one submission
  each.
* Start again continues what the failure took down and nothing else: the failed opening's beat and the beats dropped
  only with it, in order. What the user took out, stopped, changed or never sent stays planned, so a planned beat
  between two sent ones is left out, as it was. Nothing goes ahead of a beat whose end picture is still being made or
  whose own video failed. A beat whose end picture is undone (gone, changed, of another size, or made from a picture
  that is gone) is sent without it and the text says so (W86b, ruling C1, ADR 0033); the opening itself always starts.
* The board's unfinished end pictures stop with the failed scene (ADR 0024). Their cards say so and offer Try again.
* The button's count and the text beside it are that rule's answer, never the page's own copy of it.

### Amendment: a continued scene's storyboard (W83, 2026-12-02)

Amended by ADR 0032: a scene's storyboard (scope `scene:<epoch>`) comes back with the scene when the user continues
it. Leaving a scene stops its storyboard's unfinished end pictures (as a new starting picture does, ADR 0024), and its
beats that waited in the queue read "Planned" again; the next new scene's storyboard is not touched.

### Amendment: a scene's prepared pictures stay with it (W86, 2026-12-02)

Amended by ADR 0033: the storyboard row is the one home of a scene's prepared pictures. It also keeps the end-picture
place of the next direction (in the next new scene's row: the opening's), which clearing the storyboard leaves alone; a
picture asked from a beat's card joins that beat's pictures. An end picture whose image-model edit already runs when its
scene is left (or replaced) is no longer let go: it finishes and becomes the beat's picture, as if the scene had not
been left (ruling C2); one still waiting for an earlier picture, the director or the GPU lane stops as before. W86b
(ruling C1): Make the video's confirmation names the beats whose end picture is undone; the user goes back to remake
them or goes on, and they are made without one. W66's hold-back of a beat whose end picture was gone or of another size
is replaced by that one rule.

### Confirmation

`tests/unit/test_storyboard.py`, `tests/unit/test_storyboard_pictures.py`, `tests/contract/test_browser_storyboard.py`,
`web/src/storyboardRules.test.ts`, `tests/windows_gpu/storyboard_smoke.py`, `tests/windows_gpu/storyboard_pictures_smoke.py`;
W47s: `tests/contract/test_browser_storyboard.py::test_an_upload_from_the_card_focus_after_stop_and_a_made_beats_redo`;
W66: `tests/unit/test_start_again_storyboard.py`, `tests/contract/test_browser_start_again.py`,
`web/src/screenRules.test.ts`.

## More Information

* Authority: `docs/architecture.html` "Storyboard", "Tips".
* Code: `domain/storyboard.py`, `application/runtime_storyboard.py` (`render_storyboard`, `_send_beats`,
  `start_storyboard`, `_again_start`), `server/routes_storyboard.py`, migration 26 (`storyboards`), `web/src/Storyboard.tsx`.
* Commits: `f6334ca` (W42, 2026-11-29); W44 (2026-11-29): `steering/endframe.py`,
  `application/runtime_storyboard.py` `make_beat_picture`, `web/src/Storyboard.tsx`.
