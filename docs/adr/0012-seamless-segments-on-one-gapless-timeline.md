---
status: accepted
date: 2026-11-18
decision-makers: the project owner
---

# Segments continue from the previous action's tail and play on one gapless timeline

## Context and Problem Statement

A scene is built one direction at a time. What plays while the next segment renders, and how do two independently
rendered segments join?

## Decision Drivers

* The picture must never freeze or wait on the GPU.
* A join must not repeat or skip a frame.
* No GPU time should be spent on video that only fills a wait.

## Considered Options

* Continue each segment from the frames that played before it; append segments to one media timeline; repeat the
  scene or the segment while waiting (chosen).
* The baseline: an idle loop rendered for each segment and played between actions (superseded).
* HLS, WebRTC or a second media element: excluded in slice S09.

## Decision Outcome

Chosen: nothing idle is generated. A continuation is conditioned on the previous action's last 24 frames plus its
exact last frame (the anchor), pinned at the start of the render; those 25 regenerated frames are dropped, so the
published segment starts on the frame after the anchor. The anchor's reconstruction loss is faded into the first
frames, and the audio is cut and faded so two tracks join without a click. The browser plays one Media Source
Extensions buffer: each segment's `action.mp4` is remuxed on request to fragmented MP4 and appended behind the
previous one. At the end of the timeline the Repeat toggle chooses the scene or the current segment.

Amended by D6, W38 and W38c: a segment's length follows its action, up to a longest-segment setting, inside the
model's 20 s position range.

### Consequences

* Good: joins are buffer boundaries, not player events; the published scene keeps playing during a render.
* Good: the scene on disk is exactly what an export joins.
* Bad: the jump back to the start of the scene is an accepted cut.
* Bad: a render is longer than its published length by the carried frames.

### Confirmation

`tests/unit/test_media_prefix.py`, `tests/contract/test_browser_player.py`, `tests/windows_gpu/test_seamless_app.py`,
`web/src/playback/machine.test.ts`.

## More Information

* Authority: `docs/architecture.html` "Seamless segments (post-S13 E)", "Continuous playback and bounded storage",
  "Browser transport", "Segment length and parts (D6)", slice S09; `docs/implementation-readiness.md` item 4.
* Code: `media/prefix.py`, `inference/protocol.py` (the `prefix` object), `media/stream.py`,
  `server/routes_media.py`, `web/src/playback/`.
* Commits: `d0c4294` (motion prefix, 2026-11-18), `f6d2633` (seamless segments, 2026-11-18), `be2a8ee` (D6,
  2026-11-23).
