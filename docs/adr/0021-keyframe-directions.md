---
status: accepted
date: 2026-11-29
decision-makers: the project owner
---

# A direction may carry an end keyframe the user made and approved with the words

## Context and Problem Statement

A direction says what should happen, but not where the shot should end. The earlier answer, an end still made
automatically by the image model inside the render ("Preserve styling"), kept the reference's framing and so its
pose. How does the user control the last frame of a segment?

## Decision Drivers

* The project owner: offer start and end images each time; "I would make any required keyframes, approve them along with the
  text for what should happen between them, as a single action."
* Measured: pinning the whole last frame to a picture of the intended end pose lands that pose.
* Nothing should be made automatically that the user did not approve.

## Considered Options

* An optional end keyframe set by the user and sent with the words in one submit (chosen).
* The end-frame hold: an automatic end still per held direction (superseded; its records stay readable).
* A face-only guide that frees the pose: measured in W40 as not doing so, and not built.

## Decision Outcome

Chosen: every direction and every seeded opening has an optional end keyframe. It is made in one of four ways (an
image-model edit, Generate, an upload, or a frame of a published segment or of a never-published video-model
preview) and normalized like an upload to the scene's size as a draft. One submit sends the words and the keyframe.
When the render starts, the keyframe is verified by SHA-256, copied into the job's own folder and carried as the
request's last conditioning item: a guide at the render's last frame, strength 1.0. The director sees the start and
the keyframe with the words. Without a keyframe a direction renders exactly as before. A keyframe lives exactly as
long as its segment's media; a draft is kept while the page or a waiting, rendering or failed revision holds it.

Amended by W86 (2026-12-02, ADR 0033): every picture made is kept at once in its scene's storyboard row (the
end-picture place of the next direction or of the opening, or a beat's pictures) until the user removes it; a draft is
kept while a row holds it or a direction record not made into a segment names it, in any scene (a failed, cleared or
stopped direction keeps its end picture until its History entry or scene is deleted). The page holds none and deletes
none.

### Consequences

* Good: the user decides the end pose; identity hold and a keyframe composed (until W49 removed identity hold).
* Good: the keyframe is made outside the render's GPU turn, so no image model shares the render's memory.
* Bad: the words must describe the movement that leads to the keyframe, or the render dissolves onto it (measured).
* Bad: edits and previews are GPU work beside the coordinator's transactions and need their own exclusion and holds.

### Confirmation

`tests/unit/test_keyframes.py`, `tests/contract/test_browser_keyframes.py`, `tests/windows_gpu/keyframe_smoke.py`.

## More Information

* Authority: `docs/architecture.html` "Keyframe directions", "Keyframe directions" (superseded).
* Code: `application/runtime_keyframes.py`, `media/keyframes.py`, `server/routes_keyframes.py`,
  `inference/protocol.py` (the end guide), `imagegen/still.py` (`KEYFRAME_PROMPT`), migration 25
  (`scenes.keyframe_json`), `web/src/KeyframeSlot.tsx`.
* Commits: `e57b24e` (W41, 2026-11-29), `244bb56` (W41b, 2026-11-29).
* W44 (2026-11-29): in a storyboard, confirming a beat's words is the user's request for its end picture: it is made
  then, through the same edit path, shown on the beat's card and sent only when the user makes the video (ADR 0022).
  "Automatically" in this record means inside a render without the user asking; that stays excluded.
