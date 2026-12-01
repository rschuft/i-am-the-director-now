---
status: accepted
date: 2026-11-29
decision-makers: the project owner
---

# One owner decides what may use the GPU

## Context and Problem Statement

The GPU does one thing at a time, and some of its work needs all of it: a starting image (Fit, Generate) and an
actor's LoRA training run with the video worker stopped. Before W46a, whether GPU work could start was decided in
several places: the coordinator's active job, the runtime's render pause, the GPU lane's backlog and, since W45, the
keyframe-busy checks. The architecture review of 2026-11-29 found the cost (F1): keyframe edits, storyboard end
pictures and video-model previews ran on the GPU lane outside every one of those checks, so a training could stop the
worker under a preview, and an edit asked during a training failed with a memory error instead of a plain reason. W45
fixed F1 by adding checks; nothing stopped the next new kind of GPU work from needing its own. Who decides whether GPU
work may start?

## Decision Drivers

* One GPU job at a time, and an exclusive job (a starting image, a training) never beside video work
  (ADR 0004, "Resident inference services and GPU memory custody").
* The refusals the user sees stay W45's plain reasons.
* A new kind of GPU work must not need a check of its own to be safe.
* No new framework or library; the coordinator stays pure (ADR 0006).

## Considered Options

* One object owns the GPU's work and answers "may this start now, and if not, why" for every kind (chosen).
* Keep the checks where each kind of work is (W45's state): every new kind adds a check, and the checks drift apart.
* Move all GPU work into the coordinator's transactions: end pictures and previews are not scene revisions, and the
  pure coordinator would have to model image-model jobs and runner holds.

## Decision Outcome

Chosen: `GpuOwner` (`application/runtime_gpu.py`) owns the GPU lane (its thread, backlog and running item), the hold an
exclusive job takes, the GPU work outside the coordinator (end pictures and previews, registered from their acceptance
until they end), early work (the image model loaded ahead of a keyframe edit), the worker's restart after a crash and
the room check at each hand-over to video work. `GpuOwner.refusal(work)` is the one rule, for every `GpuWork` kind:
renders, end pictures and previews wait their turn on the lane and are refused only while an exclusive job holds the
GPU; a starting image or a training needs the whole GPU (no other exclusive job runs, and nothing renders, waits to
render, is directed for a render, or runs or waits on the lane). `GpuOwner.take` is that rule checked and held in one
step. The runtime's methods that the server, the runners and the tests call (`training_busy_reason`, `pause_renders`,
`stop_renderer`, `gpu_view`, ...) delegate to it.

### Consequences

* Good: a new kind of GPU work is a new `GpuWork` kind under the same rule, not a new check.
* Good: the rule is tested on its own, on a stub host (`tests/unit/test_gpu_owner.py`).
* Bad: the owner shares the runtime's lock and reads the scene through it, so it is not separable from the runtime.
* Bad: end pictures and previews must register and release their claim at each place they end.

### Confirmation

`tests/unit/test_gpu_owner.py` (the rule per kind, the hold), `tests/unit/test_keyframe_gpu_exclusion.py` (W45's
scenarios, unchanged), `tests/unit/test_training_c2a.py::test_nothing_loads_on_the_gpu_while_a_training_holds_it`;
the real check `tests/windows_gpu/gpu_owner_smoke.py` (an end picture, a render guided by it, a starting image refused
while it renders).

## Note of 2026-12-01 (W63): an exclusive job holds the GPU lane itself

The decision stands: one owner decides. How a starting image and a training hold the GPU changed, because a flag alone
was not enough. The flag was checked when work was submitted, but models are loaded later, on the lane, and the two could
come apart. Two races showed it, each for a training, Generate and Fit:

* **A scene start** passed its one check and prepared its picture; a job took the GPU; the scene's render, which the lane
  did not check again, then started a worker beside the job's process.
* **A klein preload** passed its check and looked up its model before it said that it was loading; a job took the GPU,
  found no early work to wait for and started its process; klein then loaded beside it.

A third problem was found with them: Train and Generate pressed together could block each other for good. Each runner
asks this owner under its own lock, and the owner read whether the other one runs under the other's lock. The races were
reproduced with the real runtime, owner and runners over fake models and processes, and the deadlock with the two
runners' locks and the owner's rule, not by running both `start()` methods to their end. None of them was seen in real
use, and how often they would happen was not measured.

**The hold is an item of the lane** (`GpuHold`), as every model is loaded there or by the job that holds it:

* `take` checks the rule, holds the GPU and puts the item on the lane in one step under the runtime lock. It returns the
  item, the job's **token**.
* `hand_over` waits until the lane grants that item, so whatever was there before has ended (a klein preload too), and
  only then releases klein and stops the worker. Not granted within the 120 s of before, it refuses in plain words, touches
  no model, and the lane passes the item whenever it reaches it. (Before, it recorded that and went on.)
* The item occupies the lane until `give_back` of that token. A late, repeated or wrong `give_back` changes nothing, and an
  item that is over never counts as GPU work.
* Work that comes meanwhile is refused with the job's reason, as before. Work that reaches the lane all the same waits its
  turn and is not failed for being late.

**The limit.** The hold promises the lane's order, not that a render outlives a deliberate change of its bundle. A
training selects the models again before it gives the GPU back, and the worker's client then no longer knows the bundles
of before, so a render bound to one that changed would fail. Renders are not made again for another bundle, and old ones
are not kept. Instead, accepted work does not wait across a training:

* **It is asked again in the locked step that accepts it.** Directions, queued edits, redos and retries are asked in the
  step that delivers them (a storyboard's beats are directions: those sent stay sent, the next one says why it was not, as
  before). End pictures, previews and storyboard pictures are asked and registered in one step (`GpuOwner.claim`). Every
  claim is released however its work ends, also when its lane item cannot be put or its thread cannot start. The check of
  end pictures and previews on the lane is gone: no job can take the GPU while they wait.
* **A scene start holds its place from its first step** (`GpuWork.SCENE_START`, `GpuOwner.starting_scene`) until it is
  delivered or refused; by its release its opening counts as GPU work. A late refusal was rejected. A scene start adopts
  the model picks before its locked step, and only that step tells the coordinator their bundle and LoRAs. Refused in
  between, the next scene start found no pick to adopt, asked for the new bundle without its LoRAs and was refused too
  (shown with the real runtime and coordinator), until the models were selected again. A preview of the next scene adopts
  the picks too, so it is claimed first. A job that reaches for the GPU meanwhile fails plainly ("a scene is being
  started; start this when it is ready"), as it does while a scene renders.
* **A restored queue** that its scene's unanswered length or director question holds. A direction that waits in it keeps
  a job from the GPU, as any waiting direction does. The reason is then the queue's, not a segment's, as nothing is being
  made (corrected with the code on 2026-12-01: this record said that such a queue keeps no job away, and the refusal that
  a segment was being made). The queue's *Stop* clears it there too. *Remove* takes one direction out, but others may
  still wait behind it, so the reason names *Stop* (W66: until then the others went on). Only a direction whose render was cut off and that waits for its
  re-run keeps no job away, as the re-run exists once the queue goes on. Instead, an answer that would let a held queue
  go on is refused while the GPU is held, before anything of it is kept, so it can be given afterwards. A queue that goes
  on by itself (its models arrived) does so once, after the give-back.

**Closing.** The close's first step is `ModelProcesses.close` (`application/model_processes.py`): no model process starts
after it, also for work past every check, and that work is left as work the close cut off. `GpuOwner.begin_close` comes
after the downloads are closed and before either runner is, whose give-back would let the lane go on. From then on takes, claims and other new work are refused, a hold that waits or is granted no
longer occupies the lane, and what still waits there loads no model: a render, a worker's restart, a preload, an end
picture or a preview (their claims are released). A skipped render is stored as one the close cut off, so the next start
recovers it in the same way. What was already loading ends as before. Packaging and an image-only opening load no model
and run as before, and a job that waits or holds ends as interrupted.

**The runners' locks.** `running` takes no lock in either runner; `take` still decides which job gets the GPU. No code
holds the runtime's or the storyboards' lock while it calls a runner.

Confirmed by `tests/unit/test_gpu_hold.py` (the races and the deadlock; they failed on f35a9e8) and
`tests/unit/test_gpu_hold_rules.py` (the grant and its timeout, the tokens, the acceptance, the claims, the restored queue
and the close); `tests/unit/test_model_downloads.py::test_a_job_refused_by_a_held_restored_queue_names_the_queue_and_its_stop_clears_it`
(failed before the correction).

## Note of 2026-12-01 (W66): the models are adopted in the accepted step

A scene start no longer adopts the model picks before its locked step. W63 kept a job from coming in between, but
another refusal there (a failed database write, words that are too long) still left the new models adopted, and asking
for the bundle of before again could itself be refused and hide the real reason. Now the models are only planned before
the step (`_plan_model_picks`; the worker's client learns their bundles, `RendererPort.learn`, and nothing it serves or
starts next changes). `SeedSubmitted` carries their bundle, LoRAs and per-cast bundles, the coordinator takes them with
the scene or refuses both, and the runtime adopts them inside that accepted step, before any of its work starts. There is
nothing to undo. A preview of the next scene does the same in the step that accepts it. Both still hold their place from
their first step, as the plan must not go stale under a training. One failure is left once a start is accepted, its save:
as for any step (W45) the new scene then runs whole with its models, nothing else can start, and the next start of the
app restores the scene before. Confirmed by `tests/unit/test_scene_start_models.py`.

## More Information

* Authority: `docs/architecture.html` "Declared ports and one owner of GPU work", "Correctness fixes from the
  architecture pass (W45)"; ADR 0004, ADR 0006.
* Code: `application/runtime_gpu.py` (`GpuOwner`, `GpuWork`, `GpuMixin`), `application/runtime_keyframes.py`
  (`_end_keyframe_job`), `application/runtime_storyboard.py` (`make_beat_picture`).
* W46a (2026-11-29). Since W46b the code lives in `application/` (it was `domain/runtime_gpu.py`); the rule is
  unchanged.
* Added by ADR 0031 (2026-11-30): the owner also decides how a picture's image model finds room beside the video worker
  or takes its place (`GpuOwner.make_picture`), and nothing that loads a model, the take-over included, goes ahead while
  another model's process may still be there.
