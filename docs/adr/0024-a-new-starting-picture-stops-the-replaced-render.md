---
status: accepted
date: 2026-11-29
decision-makers: the project owner
---

# A new starting picture stops the render of the scene it replaces

## Context and Problem Statement

A new starting picture opens a new scene and supersedes everything of the one it replaces (ADR 0006, ADR 0007): the
waiting directions are cleared and the result of the render in flight is discarded when it arrives. Until W47 that
render ran to its end first, because the worker protocol had no cancel message (ADR 0005): up to 20 s of video and
minutes of GPU time that nobody would see, while the new scene's opening waited for the GPU. The project owner was asked
whether such a render should stop right away, and answered (2026-11-29): "I would let queued renders finish their work
unless the task is for the current item, then interrupt it to let the replacement start." How is a render for a
replaced scene stopped, and what else stops with it?

## Decision Drivers

* The replacement's opening starts as soon as the GPU is free.
* Nothing of the stopped render is published, and no bundle is published half (ADR 0008); the coordinator and the
  database stay consistent; active and leased media are never discarded (ADR 0011).
* GPU work that is not the replaced scene's segment runs to its end.
* No upstream patch beyond a small compatibility adaptation; a render request stays byte for byte what it was when no
  cancel is involved.
* An exclusive job (a starting image, a training) keeps W45's and W46a's refusals (ADR 0023).

## Considered Options

* (a) A cooperative cancel: the worker stops the render at its next check point and keeps its models (chosen).
* (b) Terminate the worker's process tree and start a new worker (W45's close-time mechanism, F9).
* Keep letting the render run to its end (the earlier rule).

## Decision Outcome

Chosen: (a). The scene start's step marks the replaced scene's segment superseded, as before, and emits
`StopRender` for it when it is still rendering (`domain/coordinator_directions.py` `_supersede_epoch`). The runtime
runs it inline, never waiting (`application/runtime_jobs.py` `_stop_render`): the renderer's `cancel` sends the worker
a `cancel` line when the render's request is with the worker, else refuses to send it later; the runtime itself never
starts a render it stopped while the render waited on the GPU lane or prepared (`_check_stopped`). The worker takes the
cancel off stdin on its reader thread (`inference/worker.py` `Worker.intercept`) and its progress callback raises
`RenderCancelled` at the next finished denoising step or phase start, never at `loading` (inside a model fill); the
upstream stage unwinds (its streaming model closes its scheduler), the worker answers `CANCELLED` (not fatal) and serves
the next request with its models loaded. The stopped render's outcome is discarded as a superseded job's, with its
staging. A transaction past its render (packaging, staging an image-only anchor) is short and is not stopped; it is
discarded the same way. The publish and its commit run inside the runtime lock in one step, so a scene start never
falls between them.

Measured on the real worker (768x448, 10 s openings, the new scene asked after the old opening's second step), from
the request: (a) stopped in 0.82 s, the replacement's render started 0.84 s, its first step 10.1 s, published 29.2 s;
(b) stopped in 0.69 s, the replacement's render started 7.3 s (a new worker), its first step 70.7 s (the models loaded
again), published 90.6 s. Both replacements decoded to the same video, bit for bit.

### Consequences

* Good: the replacement starts about a second after the request, on the loaded models; (b) would reload them on every
  scene replacement (about a minute).
* Good: the per-step hook is the worker's own progress callback, already handed to upstream's loop; no upstream code
  is patched, and the protocol gains one message and one error code, a render request unchanged.
* Bad: a render is not stopped inside a model load, a decode or an encode; it stops where that phase ends (the
  replacement then waits that long).
* Bad (until W47s, below): a video-model preview or an end picture (an image-model edit) waiting on the GPU lane when
  the scene is replaced still runs to its end before the replacement's opening, also one made for the replaced scene.

### Amendment: the replaced scene's previews and end pictures (W47s, 2026-11-29)

The supervisor ruled that the replaced scene's continuation previews and end pictures are "for the current item" too.
Amended decision: a keyframe job asked for the replaced scene (not for the scene about to start) and a request of that
scene's storyboard stop in the scene start's own step, never waiting
(`application/runtime_keyframes.py` `_stop_replaced_keyframe_work`, `application/runtime_storyboard.py`
`_stop_replaced_pictures`):

* waiting on the GPU lane or for the director: dropped (never edited or rendered; its folder goes);
* a running video-model preview: cancelled the W47 way (`RendererPort.cancel` with its job id, models kept); a renderer
  that cannot stop it lets it finish and nothing of it is kept;
* a running image-model edit (klein, seconds, no stop point): it finishes and its picture is discarded with its work
  folder (no draft kept); amended by W86 (2026-12-02, ADR 0033, ruling C2): it finishes and its picture is kept in its
  place (the replaced or left scene's end-picture place, or its beat), shown when the user comes back to that scene;
* each ends failed with one plain line ("A new starting picture replaced the scene this was for, so it was stopped.");
  a keyframe job asked for a scene already replaced is refused with it.

Work for the scene about to start (its storyboard's pictures, the starting-image panel's end picture or preview) runs to
its end, as in W47. A scene that starts again takes its storyboard along (W66, ADR 0022): that board's unfinished end
pictures stop too, and their cards say so and offer Try again. Confirmation: `tests/unit/test_supersede_stop.py` (the W47s tests). No worker change, no protocol
change.

### Amendment: leaving a scene (W83, 2026-12-02)

Amended by ADR 0032: continuing another scene ends the left scene's work in progress with the same stop, in the
continue's own step (its render, its waiting directions, its end pictures and previews; the words name the switch:
"You went on with another scene, so this was stopped."). A render or director call of a scene that was left stays
stale, also once the user is back in that scene. Confirmation: `tests/unit/test_continue_scene.py`,
`tests/unit/test_continue_coordinator.py`.

### Confirmation

`tests/unit/test_supersede_stop.py` (an interrupt mid-render, the publish window from both sides, the replaced scene's
queue dropped, a render stopped before it was sent, a preview for the next scene not stopped, the exclusive jobs'
refusals, the worker's check points), `tests/unit/test_coordinator.py::test_a_new_scene_stops_the_replaced_scenes_render_once_and_discards_its_outcome`,
`tests/contract/test_gpu_worker_fake.py::test_a_cancel_stops_a_render_in_flight_and_the_worker_keeps_its_models`,
`tests/contract/test_gpu_worker_fake.py::test_a_new_starting_picture_stops_the_render_in_the_worker_and_the_new_scene_starts`;
the real check `tests/windows_gpu/supersede_smoke.py` (`--mode cancel` and `--mode terminate`).

## More Information

* Authority: the project owner's decision of 2026-11-29 (above); `docs/architecture.html` "A new starting picture stops the
  replaced scene's render (W47)", "Worker protocol (newline-delimited JSON, one persistent child)"; ADR 0005 and ADR
  0013 are amended by it.
* Code: `domain/types.py` (`StopRender`), `domain/coordinator_directions.py` (`_supersede_epoch`),
  `application/runtime_jobs.py` (`_stop_render`, `_check_stopped`), `application/runtime_ports.py`
  (`RendererPort.cancel`), `inference/client.py` (`GpuWorkerClient.cancel`, `RenderCancelled`),
  `inference/protocol.py` (`CancelRequest`), `inference/worker.py` (`Worker.intercept`, `Worker._progress`),
  `inference/engine.py` (`RenderCancelled`), `inference/ltx_adapter.py` (`LtxAdapter.render`).
* W47 (2026-11-29).
