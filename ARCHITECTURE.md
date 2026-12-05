# Architecture

I Am the Director Now is a local Windows application: a starting image and short typed directions become one
continuous movie, rendered on the user's own GPU and played in a browser page served on loopback.

This file is the **structural map and the index of rules**. It says where things are and which rule governs them.

* [`docs/architecture.html`](docs/architecture.html) stays the canonical text of requirements and contracts. This
  file states no requirement of its own. Where the two disagree, `docs/architecture.html` governs and this file is the
  one to repair.
* [`docs/adr/`](docs/adr/README.md) records each settled decision once, with its reasons (36 records, 0001 to 0037, linked below; 0036 is kept for a record to come; 0020 deprecated by W49).
* Work is recorded in commit messages and decision records; there is no build diary or slice log.

Keeping them from drifting: this file holds the layout of the code (`docs/architecture.html` "Repository layout and
module ownership" points here). **A change that adds a process, a package, a table, a folder under `.local\` or a rule
updates this file in the same commit.** Section names of `docs/architecture.html` are quoted exactly so they can be
searched.

## 1. System context

```
 Browser page (React)                      the user's PC, one user
   |  HTTP on 127.0.0.1:8765, SSE events, ranged media
   v
 App process  (FastAPI + scene runtime + SQLite; never imports torch)
   |-- child: llama.cpp server, CPU only ........ the director (Gemma 4 E2B, vision)
   |-- child: LTX GPU worker, NDJSON pipes ...... video (LTX-2.5 distilled), one job at a time
   |-- child: image driver ...................... FLUX.2 [klein]: Fit, Generate, keyframe edits
   |-- child: LoRA trainer (own venv) ........... actor LoRA training (video: ltx-trainer; picture: diffusers' script)
   |-- child: model download
   `-- FFmpeg / ffprobe, one process per operation
 Hugging Face Hub: model downloads only, when an operation needs a model and the user says yes
```

Nothing renders in the cloud, and the server is reachable from this PC only
([ADR 0001](docs/adr/0001-local-only-loopback-single-user.md)). Everything installed or written lives in the clone's
`.venv\` and ignored `.local\` ([ADR 0002](docs/adr/0002-clone-local-installation-and-state.md)).

## 2. Processes and threads

| Process | Started | Owns | Must not |
|---|---|---|---|
| App (`python -m i_am_the_director_now`) | by `scripts\start.ps1` | HTTP, the scene coordinator and runtime, SQLite, media lifecycle | import torch; render |
| Director (llama.cpp, CPU) | at launch (after its model is downloaded); on a very small PC by its first use (ADR 0030) | one slot; scene work before background captions | use the GPU; write state |
| GPU worker | by the first job that needs the video model; reused | CUDA context, the pinned pipeline, one render or length request at a time (a `cancel` stops a render at its next step, W47) | read prompts' meaning; write SQLite; talk HTTP |
| Image driver | per Fit or Generate job, and for a picture LoRA's with/without pair (two steps of its training); resident for keyframe edits | the image model, with its own memory checks; loaded whole, or offloaded where it does not fit whole (ADR 0026), lean when the computer is short of memory (ADR 0029) | run beside video work on a small card, or unless the room check passes ([ADR 0031](docs/adr/0031-the-cards-memory-is-read-device-wide-and-a-small-card-holds-one-model.md)) |
| Trainer | per training step (`training/driver.py` for the video LoRA, `training/picture_driver.py` for the picture LoRA) | the trainer's venv and job folder | run beside any other GPU work |

Children start windowless in a kill-on-close job object with bounded output (`childproc.py`), so none outlives the
app ([ADR 0005](docs/adr/0005-inference-in-child-processes.md)). A child is the venv's launcher and the interpreter it
runs: it has gone only when the job object has no process left (`ManagedChild.gone`). The training environment's build
steps and its check run the same way (`training/environment.py` `run_child`); the check also has a time limit. Every
model process starts through `application/model_processes.py` `ModelProcesses`.

Threads in the app process: the event loop; worker threads for routes and for each open event stream; two lane
threads, `scene-director` and `scene-gpu` (`application/runtime_support.py` `_Lane`), one item at a time each; the media
timer `scene-gc` (every 60 s, `GC_INTERVAL_S`), which also carries out each planned reclaimer run's renames and
deletes with the runtime lock released (W46b); one reader per child; job threads for training, starting images,
downloads and exports; a thread per preview's director call (`keyframe-preview`) and per storyboard end picture
(`storyboard-picture`), each of which then waits for its turn on the GPU lane.

The GPU lane belongs to the **one owner of GPU work** (`application/runtime_gpu.py` `GpuOwner`,
[ADR 0023](docs/adr/0023-one-owner-of-gpu-work.md)): it holds the lane, the hold a starting image or a training takes
on the whole GPU, the end pictures and previews in flight or on their way, the scene starts being prepared, early work
(klein loaded ahead of a keyframe edit), the restart after a worker crash, how a picture's image model finds room
beside the video worker or takes its place (`GpuOwner.make_picture`), the room check at each hand-over to video work,
and that no model loads while another model's process may still be there, and answers one question for every kind of
GPU work (`GpuWork`): may it start now, and if not, why (`GpuOwner.refusal`).

Every model is loaded on that lane or by the exclusive job that holds it, so the hold is an item of the lane
(`GpuHold`, the job's token): `take` checks, holds and puts it there in one step under the runtime lock;
`hand_over` waits until the lane grants it (whatever was there before, a klein preload too, has ended; not within
`GPU_HANDOFF_WAIT_S`: refused in plain words, no model touched, and the lane passes the item whenever it gets there)
and only then releases klein and stops the worker; the item occupies the lane until `give_back` of that token.
Work that comes meanwhile is refused; work that reaches the lane anyway waits its turn and is not failed for it. What
is promised is the lane's order: a training selects the models again before it gives the GPU back, and a render
already bound to another bundle is not made again for the new one. That work therefore does not wait across a
training: what is accepted is asked again in the same locked step (`GpuOwner.claim` for an end picture, a preview and a
storyboard's picture; the step's own delivery for a direction, a redo and a retry), and what plans its models with the
model picks before its step (a scene start, `GpuOwner.starting_scene`, and a preview of the next scene) is claimed
before that, so that `take` is refused meanwhile. The planned models are adopted only in the step that is accepted
(W66): the coordinator takes them with the scene or refuses both, and only then does the runtime hold them
(`runtime_core.py` `_deliver`'s `accepted`). An answer
that would let a restored queue go on is refused while the GPU is held, before anything of it is kept; one that goes
on by itself does so once, after the give-back (`runtime_downloads.py` `_release_length_hold`).

The app's close begins with `ModelProcesses.close`. A start of a model process and that call exclude each other, so from
then on none starts, whatever asks for one and whatever it checked before (a render, a length request, a restart, a
bundle switch, a preload, a picture, a starting image, a training's step or check, the director); what is refused is
left as work the close cut off. A process that started before is its owner's to end; one that has no owner yet (the
director while it loads) is ended there. Then, before an exclusive job is cancelled, `GpuOwner.begin_close` ends every
hold's place on the lane and refuses anything new; a render, a worker restart, a preload, an edit or a preview that still waits there loads
nothing (its claim is released; a skipped render is stored as one the close cut off). An edit or a preload the image
model is making ends at once: `KleinStills.close` ends its process without the lock the edit holds while it waits for
its result, so the close never waits for it (the picture fails). Packaging and an image-only opening load no model and
run as before.

Locks, in the order they may be taken: the storyboard lock (`_boards`) or a runner's own lock (a training's, a starting
image's: never both, so the `running` that the GPU owner reads of each takes none), then the model-selection lock
(`_selecting`: one selection of the video models at a time, from its selection to its adoption, so a scene start and a
LoRA strength change never undo each other; `application/runtime_models.py`), then the runtime lock (one `RLock`
with its condition, `application/runtime_core.py`), then the store lock (`persistence/store.py`). The GPU client
(`inference/client.py`) has its own lifecycle, start, job and end locks. A worker's process tree is ended (up to about
30 s) under the end lock, one attempt at a time, never with the lifecycle lock held: a worker that failed is marked
under that one first. The lanes call the renderer and the director outside the runtime lock. One call is made inside
it: a scene start's `StopRender` (W47) and its stop of the replaced scene's previews (W47s) ask the GPU client to cancel
a render, which writes one line under the client's lifecycle lock and never waits (the client never takes the runtime
lock). Train reads the card (up to 15 s) with no lock held. The media reclaimer plans inside the runtime lock (holds, choice, the `retiring` mark) and
removes outside it, one run at a time; the bundle publish (verify, ready manifest, rename) stays inside it.

## 3. Module map

`src/i_am_the_director_now/` (about 56,000 lines of Python):

| Package | Responsibility | Imports today (other packages) |
|---|---|---|
| `domain/`: `coordinator`, `coordinator_*`, `types`, `references`, `lora_bindings`, `storyboard`, `takes`, `user_error` | The pure core: the scene's state machine (events in, effects and records out) and the pure rules beside it. No I/O, no clock, no threads. `user_error`, the base of the errors written for the user, is for every package | `domain.*`, `steering.scene_context`, `steering.typed_words` only, every module of the package (tested: `tests/unit/test_scene_runtime.py::test_domain_is_pure`) |
| `application/`: `runtime` (the public entry), `runtime_*`, `model_processes`, `models_in_use`, `storage`, `scene_model`, `free_space` | The application layer (W46b). `SceneRuntime`, the single writer: runs effects on the lanes, persists each step, holds media and removes leftovers, and stops new media at a free-space margin (`free_space`, W85); `runtime_ports` declares every collaborator it calls (one `Protocol` each, the explicit "cannot" of optional capabilities); `runtime_gpu` is the one owner of GPU work; `runtime_startup` composes the launch and wires the runtime in one typed step (`SceneRuntime.wire`) | every package; never torch (tested: `tests/unit/test_scene_runtime.py::test_domain_never_imports_torch`); imported only by `server/` |
| `steering/` | The director: the llama.cpp child, requests and reply parsers, editable prompts and guides, the bounded scene context | `models`, `settings`, `childproc` |
| `inference/` | The worker protocol and its server-side client (no torch); the worker child, the LTX adapter, the recipe, LoRA fusing, NVFP4, the GGUF block decoder (`gguf_decode.py`) and the GGUF transformer's header served to ltx-core's checkpoint reader (`weight_decode.py`) (torch, child only); the measurement-only VRAM cap (`vram_cap.py`, stdlib; torch only in the worker) | `models`, `media`, `settings`, `childproc`; `domain.references` (limits, in `protocol.py`) |
| `media/` | FFmpeg tools, packaging, anchors, the atomic bundle publish, motion prefix, stream remux, leases, the reclaimer, keyframe files, export | `inference` (protocol, recipe), `settings`, `childproc`; `steering.director` (one type, in `package.py`) |
| `models/` | Locks and downloads, bundle selection and identity, folder layout and overlay, picks, file formats (the GGUF block types the app decodes: `gguf_blocks.py`; a GGUF transformer planned onto the default's tensors: `gguf_checkpoint.py`; no torch), LoRA detection, the Hub account | `inference` (formats), `settings`, `childproc`, `vendored`; `domain.references` (a LoRA's id, in `lora.py`); `training` (two modules) and `imagegen` (one) |
| `persistence/` | The SQLite store, migrations, startup recovery, cast and training rows | `domain`, `steering`; `inference.recipe` and `media.bundle` (in `recovery.py`) |
| `server/` | The FastAPI app, the request guard, routes per area, request bodies and forms, JSON views, the media library, the event stream | the runtime and the packages whose views it serves; never torch (tested: `tests/unit/test_api.py::test_api_process_never_imports_torch`) |
| `imagegen/` | The image model: detection (a GGUF transformer planned as diffusers converts a FLUX.2 single file: `gguf_transformer.py`, stdlib), recipe, driver child, Fit and Generate jobs, keyframe edits | `models`, `media`, `childproc`, `training`, `domain` (two modules), and one module each of `cast`, `inference`, `persistence`, `steering`, `settings` |
| `cast/` | Actors, photos, crops, face detection, trigger words, LoRA reference images | `media`, `models`, `persistence`, `training`, `domain` |
| `training/` | Actor LoRA training: environment, dataset, driver children (video and picture), recipes, results, backgrounds | `models`, `cast`, `domain`, `inference` (recipe), `media`, `persistence`, `steering`, `childproc`, `vendored` |
| `vendored/` | A reviewed copy of BiRefNet's inference code (MIT) | nothing of the app |
| `settings.py`, `childproc.py`, `doctor.py`, `ops.py`, `__main__.py` | Paths and ports; child processes; diagnosis; the web stamp; the entry point | `settings.py` reads `models.layout` |
| `host_memory.py` | The one table of what each part of the app needs of the computer's memory (RAM available and commit, measured), the reading of what the computer has, and the plain words when it is short (W56) | `domain.user_error` only |
| `device_memory.py` | The graphics card's free memory now, device-wide (nvidia-smi's `memory.free`, matched to CUDA's device 0), read by the app and by its model children (W61); the doctor uses the match | nothing of the app (stdlib only) |
| `safe_paths.py` | The paths made from names that come from a request or from a file the app reads: a plain name, and strictly inside its folder | nothing of the app (stdlib only) |
| `page_errors.py` | The words the page shows for an error, live or stored: the words it was given for the user, else what the place that reports it says | `domain.user_error`; the few classes a stored error can name, when asked |

The two tested import rules are the hard ones: the app process never imports torch, and `domain/` imports nothing
outside itself but the two steering modules. Since W46b `domain` imports no other package, so `persistence`,
`imagegen`, `cast`, `inference` and `server` import it one way; packages still import each other in both directions in
places (`media` and `inference`, `models` and `training`). A constant two layers share is defined once in the lower one
(`media/leases.py` `UPLOAD_ID_RE`, `media/gc.py` `USER_DELETED_NOTE`). New code should not add a two-way import.

`web/src/` (React, TypeScript, Vite, about 16,000 lines without tests; only the compiled `web/dist` is served):

| Part | Responsibility |
|---|---|
| `feed.ts`, `model.ts` | The page model: one snapshot of `GET /api/state`, kept current by the event stream; events that do not carry everything trigger one coalesced re-read; a new server launch fetches the page's token again |
| `playback/` | The gapless player: a pure machine that decides which segment plays next (`machine.ts`), the Media Source Extensions stream (`stream.ts`), playback leases (`leases.ts`) |
| `api*.ts` | One typed client per API area; `apiCore.ts` holds the one JSON call |
| `errorWords.ts` | The words the page shows for an error: the app's, or its own; never an empty sentence |
| `*Rules.ts` (with `*.test.ts`) | Pure rules the page applies before it sends or shows anything; limits come from `GET /api/page-rules` |
| `App.tsx` and the screen components | The main screen, `Scenes`, `References`, `Storyboard`, `KeyframeSlot`, `Cast`, `Settings`, `Storage` |
| `Failure.tsx`, `revealRules.ts` | Why a button of the end-picture panel (and Fit or Generate) did not work: right below that button, for one attempt, brought into the window by the least movement while the user is still at the button |
| `PauseLine.tsx` | The one line, at the bottom of the window, that says why rendering is paused and to wait; what it must not cover; how a button the app would refuse is greyed out (it keeps the keyboard's focus and does nothing); an error that only said so goes |
| `directorSwitch.ts` | The director switch's one state for every place it shows: the user's choice, else the server's default, else not known yet |
| `tipTexts.ts`, `Tip.tsx` | The hint lines, one switch to hide them |
| `focusAfter.ts` | The keyboard focus after an action whose own control goes away or is greyed out while it runs: held on its container, then moved to the action's next control (never taken back from where the user moved it), and, for an action whose result may land outside the window, that result brought into it; also where the History's Delete dialog gives it back |

The page owns no scene authority, no model parameter and no file deletion.

## 4. Key flows

**A scene starts.** `POST /api/seed` -> the runtime cuts and normalizes the image into `media\uploads\`, plans the
models with the stored picks, and delivers `SeedSubmitted` with them: refused for whatever reason, the current scene
keeps its models and the picks stay pending (W66). Image only: the upload is staged and published as anchor A0 (an
anchor-only bundle). Image and seed prompt: the director writes the opening prompt from the upload, the worker
renders with the upload as frame 0, and A0 is the render's last frame
([ADR 0007](docs/adr/0007-two-ways-a-scene-starts.md)). The scene it replaces ends in the same step: its waiting
directions are cleared, and its segment still rendering is stopped at once (W47,
[ADR 0024](docs/adr/0024-a-new-starting-picture-stops-the-replaced-render.md)): the worker stops it at its next
denoising step and keeps its models, its result is discarded with its staging, and the new opening takes the GPU next.
The replaced scene's previews and end pictures stop in the same step (W47s): dropped while they wait, a running preview
cancelled the same way, a running image-model edit finished and its picture discarded; work for the scene about to
start runs to its end.

**Another scene is continued** (W83, [ADR 0032](docs/adr/0032-another-scene-can-be-continued.md)).
`SceneRuntime.continue_scene` holds a scene start's place on the GPU, plans the pending picks, and inside the lock
rebuilds the scene's committed state with the function recovery uses (`persistence/recovery.py` `restored_scene`),
its last segment verified on disk (W85: the app never removes a scene's media by itself, so it comes back whole). One
coordinator step
(`SceneResumed`) ends the current scene's work in progress as a new starting picture does, takes the models with it,
becomes that scene, and says which scene is edited; the store saves that in the step's own transaction, so a restart
resumes it. Still one live epoch; it need not be the newest.

**A direction becomes a segment.** `POST /api/scene` -> `InstructionSubmitted` -> the revision waits in the queue
([ADR 0013](docs/adr/0013-directions-queue-first-in-first-out.md)). When it is first in line and nothing renders:

1. Director lane: the prompt (and, when the scene changes, the scene description) from the committed anchor, the
   bounded context and the user's words. With the director off the words are the prompt.
2. The coordinator discards a proposal computed on an obsolete anchor, context, prompt or director, and asks again.
3. GPU lane, one transaction: switch the worker if the cast's LoRAs differ; choose the motion prefix; predict the
   length; render; package with FFmpeg into `media\staging\<job>\` (action, exact last frame, manifests).
4. The coordinator checks the commit rules; the publish (verify, ready manifest, one rename into
   `media\published\`) runs inside the critical section; the step, with the new head and context, is saved in one
   transaction ([ADR 0008](docs/adr/0008-atomic-action-anchor-bundle-publication.md)).
5. `bundle.published` reaches the page; the player appends the segment behind the previous one
   ([ADR 0012](docs/adr/0012-seamless-segments-on-one-gapless-timeline.md)).

A failure at any step keeps the previous head. A crash of the worker ends the revision and runs the direction again
once as a new revision.

**A keyframe.** The page asks for a draft under `media\keyframes\drafts\` (image-model edit, Generate, upload, or a
frame of a segment or of a never-published preview); the server keeps it at once in its scene's storyboard row (the
end-picture place of the next direction or of the next new scene's opening, or a beat's pictures) until the user
removes it ([ADR 0033](docs/adr/0033-a-scenes-prepared-pictures-stay-with-it.md)). The direction's submit names it and
empties the place. At render time it is verified, copied to `media\keyframes\<job id>\` and sent as the last
conditioning item, a guide at the last frame ([ADR 0021](docs/adr/0021-keyframe-directions.md)). Edits and previews run
on the GPU lane but are not coordinator transactions.

**A storyboard.** Beats (movement words, an end picture and its history) are kept in the `storyboards` table.
Confirming a beat's words makes its end picture (`application/runtime_storyboard.py` `make_beat_picture`): the director
writes how the beat ends from the picture the beat starts from and the words (`steering/endframe.py`,
`config/director.endframe.default.md`; with the director off, the words), then the image model edits that picture
through the keyframe edit path on the GPU lane; a later beat's picture waits for the earlier one. A picture made from
an earlier picture that changed since is marked, never remade. Make the video sends the beats, in order, as keyframe
directions into the same queue, with their movement words; the new scene's is the scene start with beat 1 as the
opening: its step also queues the later beats and its transaction moves the board to the scene (`BoardStart`). Start
again after a failed opening does the same with the failed scene's board and the beats that only went down with it
([ADR 0022](docs/adr/0022-storyboard-over-the-direction-queue.md)).

**References.** A scene has up to five reference pictures (uploads or cast actors). Each revision takes the set as it
was when it was typed. The director describes them for the scene's appearance; the render request does not carry them
(W48a removed its `references` key, which the worker ignored; W49 removed identity hold, which conditioned renders on
them through a reference adapter). An actor's LoRA is fused only into the segments that actor is in
([ADR 0018](docs/adr/0018-an-actors-lora-enters-only-its-segments.md)). An actor's picture LoRA (FLUX.2 [klein]) is
fused, by the same rule, only into the pictures that actor is in: Generate with the actor, and a keyframe edit in a
scene whose reference set has them (`imagegen/actor_loras.py`).

**Redo and takes.** A segment is a slot; a redo is a new revision of that slot, published only while the take it
replaces is still the active one. See `docs/architecture.html` "Takes and redo".

**The page across an app restart.** Each launch issues a new request token, set as a cookie with the page (`GET /`).
An open page that sees a new launch (a new stream id in `GET /api/state`) fetches `/` again before it goes on; a
request refused for the token in between says so plainly and the page recovers once (`web/src/apiCore.ts`).

## 5. Persistence

One file, `.local\data\state.sqlite3`: write-ahead log, full synchronous commits, one connection under a lock. The
runtime is the only writer; each coordinator step is one transaction
([ADR 0010](docs/adr/0010-sqlite-metadata-with-numbered-migrations.md)). The filesystem owns media bytes; rows store
paths relative to the managed roots.

| Tables | Hold |
|---|---|
| `sessions`, `scenes`, `takes` | One row per scene (epoch) with its committed head, queue, model and framing records; one row per revision; the active take per slot |
| `contexts`, `facts` | Each scene-context revision: summary, description with its origin, user constraints, observed facts |
| `scene_references`, `reference_descriptions` | The current reference set; cached descriptions |
| `assets`, `leases`, `deletions` | The media journal and its lifecycle states (a `deleted` row is purged once the id floors cover it); browser leases and server holds; each confirmed delete with its id floors |
| `storyboards` | The next scene's storyboard and each scene's, with the end picture being prepared for its next direction (the next scene's: its opening's) |
| `actors`, `actor_photos`, `crop_captions`, `lora_detections`, `training_jobs` | The cast and its trainings |
| `preferences`, `model_launches`, `schema_version` | Settings and picks; each launch's model selection; applied migrations |

The schema is one baseline, schema 27 (post-S13 W48a, `persistence/migrations.py` `BASELINE_VERSION`): exactly the
columns the current code reads and writes, created in one step on an empty database. A database from an earlier build
(schema 1 to 26), of no schema this build knows, or of a newer build is refused at start-up with a plain message (the
fact and what to do: remove it first) by the app, start.ps1's preflight and the doctor; it is only read, never changed,
moved or deleted (`migrations.refusal`). Later migrations are numbered from the baseline (28, 29, ...), run on open,
each in one transaction, with a backup before the first one on an existing database; the backup is deleted once that
start's checks pass. A new column is nullable and NULL means "as before". Migration 28 (W87) adds
`actors.image_lora_id`, the actor's picture LoRA (NULL: none); the schema is 28. Startup
recovery marks interrupted work non-publishable, restores the scene being edited (its committed head, context, queue
and its own newest records: `restored_scene`), adopts or reports a bundle of that scene published without its commit,
and reconciles staging and leases (`persistence/recovery.py`). Which scene is edited is one `preferences` key,
`edited_scene`, written in the transaction of the step that changes it (`persistence/store.py` `save_step`,
`live_epoch`); without it (an older database) the latest scene is restored, unless a delete ended the live scene.

## 6. Files under `.local\`

```
.local\
  models\downloaded\<kind>\<model>\<part>\   what the app fetched (locked by models.lock.json)
  models\overrides\<kind>\<model>\<part>\    what the user installed; overlays the same model part by part
  models\overrides\video\<model>\trained\    LoRAs the app trained for actors
  models\overrides\image\<model>\trained\    picture LoRAs the app trains for actors; the image overlay never reads it
  models\downloaded\<kind>\<model>\training\ the base checkpoint a trainer starts from; never a model part
  tools\        uv, llama.cpp, FFmpeg, the trainer's venv, the picture LoRA's pinned trainer script (picture-trainer\<commit>\)
  upstream\     the pinned LTX checkout
  cache\        download caches, recorded file hashes, the web build stamp: the app makes or downloads it again
  work\         coding agents' clones and temporary files (CLAUDE.md); the app never uses it
  config\       user edits of prompts and guides (a missing file means the shipped default), ffmpeg.json
  data\         state.sqlite3
  media\        uploads\  staging\  published\  trash\      the reclaimer's managed areas
                keyframes\{drafts,previews,work,<job id>}\  exports\  remux\  start-images\
  cast\<actor>\ photos and crops
  training\     job folders
  logs\
```

`IATDN_STATE_ROOT` moves `config`, `data`, `media`, `cast`, `training` and `logs` for tests (`ffmpeg.json` stays in the
clone's `.local\config\`). The Hugging Face token is the one thing kept outside the clone, by the Hub library. Model
files are laid out and chosen as [ADR 0014](docs/adr/0014-model-files-in-two-trees-with-an-overlay.md) describes.

## 7. Rules

Each rule, where the code enforces it, and where it is stated. "Arch" names a section of `docs/architecture.html`.

| Rule | Enforced in | Stated in |
|---|---|---|
| The server binds loopback only; requests are checked for Host, Origin, fetch site and a per-launch token; no CORS | `settings.py`, `server/security.py` | Arch "Browser transport"; [0001](docs/adr/0001-local-only-loopback-single-user.md) |
| All state under `.venv\` and `.local\`; the repository commits no binary or weight | `settings.py`, `.gitignore` | Arch "Repository layout and module ownership"; [0002](docs/adr/0002-clone-local-installation-and-state.md) |
| Setup runs only when the installation is missing or out of date (the start's check is local, offline and read-only), never while a program from the clone runs, never with the models (the app asks for those, a pin an update changed included), and never in a test clone's `.venv`; it names every missing prerequisite before it changes or downloads anything | `scripts/start.ps1`, `scripts/bootstrap.ps1`, `doctor.py` `install_checks`, `models/downloads.py` `bundle_changed`; `tests/contract/test_start_script.py`, `tests/contract/test_bootstrap_script.py`, `tests/unit/test_doctor.py`, `tests/unit/test_model_pin_change.py` | Arch "Install, start, update and doctor"; [0017](docs/adr/0017-models-fetched-and-loaded-only-when-needed.md) |
| Every fetched file is pinned and verified by size and SHA-256 before use | `models/downloader.py`, `models/resolver.py`, `media/ffmpeg_setup.py` | Arch "Resolved Windows dependency set"; [0003](docs/adr/0003-pinned-hash-verified-dependencies-and-models.md) |
| The director runs on the CPU; the GPU is for video; the image model shares it only on a card that is not small (ADR 0031) and when the room check passes | `steering/llama_server.py`, `imagegen/still.py`, `application/runtime_gpu.py` | Arch "CPU isolation, model context, and performance", "Resident inference services and GPU memory custody"; [0004](docs/adr/0004-cpu-only-director-gpu-reserved-for-video.md) |
| The app process never imports torch; requests carry paths, never bytes | the tests named in ADR 0005; `inference/protocol.py` | Arch "Worker protocol (newline-delimited JSON, one persistent child)"; [0005](docs/adr/0005-inference-in-child-processes.md) |
| One coordinator, pure, handled under one lock, in arrival order; one GPU transaction and one director call at a time | `domain/coordinator.py`, `application/runtime_core.py` | Arch "Render transactions and concurrency"; [0006](docs/adr/0006-pure-single-writer-scene-coordinator.md) |
| One owner decides what may use the GPU: renders, end pictures and previews take their turn on its lane and are refused only while a starting image or a training holds the whole GPU, also in the locked step that accepts them; those need the GPU free of everything else (a scene start being prepared too) and hold the lane itself, by their own token, from its grant until they give the GPU back. Once the app closes, nothing that waits on the lane loads a model, and no model process starts, the director's and those past their own checks included | `application/runtime_gpu.py` `GpuOwner.refusal`, `take`, `claim`, `hand_over`, `give_back`, `begin_close`, `application/model_processes.py` `ModelProcesses`; `tests/unit/test_gpu_hold.py`, `tests/unit/test_gpu_hold_rules.py`, `tests/unit/test_close_starts.py` | Arch "Declared ports and one owner of GPU work"; [0023](docs/adr/0023-one-owner-of-gpu-work.md) |
| Every collaborator the runtime calls is a declared port, called directly; an optional capability answers "cannot" explicitly (`Unsupported`, or a declared flag); nothing probes a collaborator or the runtime with `getattr` | `application/runtime_ports.py`; `tests/unit/test_ports.py` | Arch "Declared ports and one owner of GPU work" |
| Image only is a literal anchor; image and seed prompt is a seeded opening whose last frame is A0 | `domain/coordinator_gpu.py` | Arch "Starter image modes"; [0007](docs/adr/0007-two-ways-a-scene-starts.md) |
| Only validated, atomic action-and-anchor bundles are published; a published bundle is never rewritten | `media/bundle.py`, `domain/coordinator_gpu.py` | Arch "Durable commit policy"; [0008](docs/adr/0008-atomic-action-anchor-bundle-publication.md) |
| A new starting picture stops the render of the scene it replaces at once (nothing of it is published), and that scene's previews and end pictures not started yet (W47s; an image-model edit already running finishes and is kept, W86); work for the scene about to start runs to its end; within a scene a render is never interrupted | `domain/coordinator_directions.py` `_supersede_epoch`, `application/runtime_jobs.py` `_stop_render`, `application/runtime_keyframes.py` `_stop_replaced_keyframe_work`, `inference/worker.py` | Arch "A new starting picture stops the replaced scene's render"; [0024](docs/adr/0024-a-new-starting-picture-stops-the-replaced-render.md) |
| One scene is edited at a time; another one is made the edited scene only by the user's action (`continue_scene`), restored exactly as a restart restores it, its models applied as a scene start applies them; leaving a scene stops its work as a new starting picture does; which scene is edited is stored with the step that changes it, and a restart resumes it | `domain/coordinator.py` `_on_resumed`, `application/runtime_seed.py` `continue_scene`, `persistence/recovery.py` `restored_scene`, `persistence/store.py` `save_step`, `live_epoch`; `tests/unit/test_continue_scene.py`, `tests/unit/test_continue_coordinator.py`, `tests/unit/test_edited_scene.py` | Arch "Timeline: scenes, pause, play from here and export", "Recovery"; [0032](docs/adr/0032-another-scene-can-be-continued.md) |
| A request is never recorded as an observation | `steering/scene_context.py`, `persistence/store.py` | Arch "Grounded scene record and memory budget"; [0009](docs/adr/0009-requested-and-observed-stay-apart.md) |
| A failed database write stops new work with a plain reason until a restart; playback goes on | `application/runtime_core.py` `_storage_failed` | Arch "GPU exclusion, storage faults, locks and closing" |
| SQLite owns metadata, the filesystem owns media; one writer; one baseline schema, numbered transactional migrations after it; an earlier build's database is refused, never changed | `persistence/` | Arch "SQLite tables (minimal)", "Recovery"; [0010](docs/adr/0010-sqlite-metadata-with-numbered-migrations.md) |
| Media is removed by references, never by age; the app never removes what a scene has (segments, takes, starting and reference pictures, end pictures, and the pictures it prepares, W86): only leftovers the user never had and what the user deleted, and nothing held or leased | `media/gc.py`, `application/runtime_media.py` `_holds` | Arch "Non-negotiable contracts" (Storage), "Continuous playback and kept storage"; [0011](docs/adr/0011-media-kept-by-references-and-leases.md) |
| Work that writes new media (a direction's render, a redo, a Retry, a scene start, the storyboard's video) is refused in plain words while the media drive would keep less than the margin (the largest segment plus a 1 GiB floor), at submission and before each render; a made segment is not kept below the floor | `application/free_space.py`, `application/runtime_media.py` `check_free_space`, `application/runtime_jobs.py` `_gpu_step`, `_publish` | Arch "Non-negotiable contracts" (Storage); [0011](docs/adr/0011-media-kept-by-references-and-leases.md) |
| A reclaimer run is planned and journaled inside the runtime lock and carried out after it; a crash between the two converges on the next run; no new lease is taken on media a plan marked | `media/gc.py` (`MediaReclaimer.plan`, `act`), `application/runtime_media.py` | Arch "The application package and the reclaimer outside the lock"; [0011](docs/adr/0011-media-kept-by-references-and-leases.md) |
| A folder tree the app wrote is removed inside its root and never through a link | `media/trees.py` `remove_tree` | Arch "The application package and the reclaimer outside the lock" |
| A continuation starts on the frame after the previous action's last frame; nothing idle is rendered | `media/prefix.py`, `inference/recipe.py` | Arch "Seamless segments"; [0012](docs/adr/0012-seamless-segments-on-one-gapless-timeline.md) |
| Directions queue first in, first out, at most eight; a failed one holds the queue; a new scene, continuing another scene, Stop and deleting the scene clear it; playback never does | `domain/coordinator.py`, `domain/coordinator_records.py` | Arch "Direction queue"; [0013](docs/adr/0013-directions-queue-first-in-first-out.md) |
| A queue restored at a launch starts nothing until the user answered what its models ask, whatever event comes; its directions typed as-is never wait for a missing director, unless one that needs it is before them; nothing of it is lost when the app closes while it waits | `domain/coordinator.py` `_startable`, `application/runtime_downloads.py` `_how_far`, `queue_wait`, `persistence/recovery.py` `_rerun_waits`; `tests/unit/test_queue_hold.py` | Arch "Direction queue"; [0013](docs/adr/0013-directions-queue-first-in-first-out.md) |
| Model files: two trees, overlay part by part, picks with a fallback chain; a video pick applies when a scene starts, is continued or is restored at launch, never inside a segment | `models/`, `application/runtime_models.py` `_plan_model_picks` | Arch "Model folders: two trees and an overlay"; [0014](docs/adr/0014-model-files-in-two-trees-with-an-overlay.md) |
| A model file is what its header says; an ambiguous file never activates; nothing is converted | `models/weight_formats.py`, `models/overrides.py` | Arch "Drop-in replacement rules"; [0015](docs/adr/0015-model-files-identified-by-their-headers.md) |
| A model folder can only name the classes the app uses: an image model's `model_index.json` names, for each part, a class written in the code, and its text encoder's `config.json` the model type the app builds; a folder naming other code is refused with the reason by the detection, and again by the image driver before it imports or loads anything. A video text encoder with its own Gemma configuration names exactly the official file's model types, processor and sub-processor types and no `auto_map`; any other is refused with the reason by the overlay, and again by the GPU worker before the pipeline is built | `imagegen/detect.py` `Family.components`, `check_code`, `imagegen/driver.py` `component_classes`, `check_model_code`, `models/text_encoder_code.py` `refusal`, `models/overrides.py` `validate_ltx_file`, `inference/ltx_adapter.py` `check_text_encoder_code`; `tests/unit/test_image_model_code.py`, `tests/unit/test_text_encoder_code.py`, `tests/contract/test_text_encoder_code.py` | Arch "Drop-in replacement rules"; [0015](docs/adr/0015-model-files-identified-by-their-headers.md) |
| FP8 is the default; NVFP4 is picked, kept 4-bit, never the default | `inference/nvfp4.py` | Arch "Compute"; [0016](docs/adr/0016-fp8-default-nvfp4-kept-four-bit.md) |
| A GGUF of the image model's transformer, placed alone in a model folder of the image overlay, pairs with the installed klein model; its tensors, named and cut as diffusers converts a FLUX.2 single file, must be the installed transformer's exactly; the driver decodes it to BF16 onto the device the model loads on, so the LoRAs fuse as before; its key/value metadata is never read; anywhere else it is refused with where it goes | `imagegen/gguf_transformer.py`, `imagegen/detect.py` `detect_gguf`, `_pair`, `imagegen/driver.py` `klein_gguf_transformer`, `inference/gguf_decode.py` `decode_pieces`; `tests/unit/test_gguf_image.py`, `tests/contract/test_gguf_image_transformer.py`, `tests/contract/test_browser_models_gguf_image.py` | Arch "Supported slots", image-edit backend; [0035](docs/adr/0035-a-gguf-video-transformer-is-decoded-into-the-defaults-tensors.md) |
| Of the video model's slots, a GGUF is read in the transformer slot only, placed by hand: its tensors must map exactly onto the default's (the default's name prefix added, nothing else renamed), it is decoded while it loads into the default's names, shapes and dtypes through ltx-core's own checkpoint reader with the default's configuration and version, its key/value metadata is never read, and another ltx-core than the pinned one refuses it and keeps the default | `models/gguf_checkpoint.py`, `models/overrides.py` `validate_gguf_file`, `inference/weight_decode.py` `install_gguf_sources`, `_read_gguf_header`, `inference/ltx_adapter.py` `PositionalSafeOpen`; `tests/contract/test_gguf_transformer_loader.py`, `tests/unit/test_gguf_overlay.py`, `tests/contract/test_browser_models_gguf.py` | Arch "Supported slots"; [0035](docs/adr/0035-a-gguf-video-transformer-is-decoded-into-the-defaults-tensors.md) |
| A model is downloaded only after asking and loaded only when a job needs it | `models/downloads.py`, `inference/client.py` | Arch "No video model ahead of need"; [0017](docs/adr/0017-models-fetched-and-loaded-only-when-needed.md) |
| An actor's LoRA is fused only into that actor's segments | `domain/lora_bindings.py` | Arch "Identity LoRAs: triggers and the cast per segment"; [0018](docs/adr/0018-an-actors-lora-enters-only-its-segments.md) |
| An actor's Train trains the video LoRA, then the picture LoRA, under one GPU hold, each part with its own job row and folder; the video part ends completely before the picture part starts, and a video part that does not end done starts none; a picture part that does not end done leaves the video LoRA bound and selected and the actor's earlier picture LoRA in place. "Train the picture LoRA" trains the picture part alone. The picture base transformer's SHA-256 is verified before each training; the picture LoRA lives in `overrides\image\flux2-klein-4b\trained\` in one id space with the video LoRAs, with a with/without pair made by the app's image model | `training/jobs.py` `TrainingRunner._run`, `_picture_part`, `training/picture_part.py`, `training/picture_assets.py`, `training/export.py` `new_lora_id`, `retire_earlier`, `models/downloads.py` `Requirement.parts`, `doctor.py` `check_picture_training`; `tests/unit/test_picture_training.py`, `tests/unit/test_picture_assets.py`, `tests/contract/test_browser_picture_training.py` | Arch "Actor LoRA training" (Picture trainer, Picture LoRA); [0034](docs/adr/0034-an-actors-train-makes-a-video-lora-then-a-picture-lora.md) |
| An actor's picture LoRA is fused only into the pictures that actor is in (Generate's actors; a keyframe edit in a scene: the cast of its reference set now; a picture for the next new scene (its opening's edits, its storyboard's pictures, their early load): the actors chosen in the seed panel, sent with the request as `cast`; Fit: none), read by its header from the actor's binding (a job records its SHA-256, cached by path, size and time in `.local\cache\model-hashes.json` like the video LoRAs'), at the actor's picture strength (0: none), in LoRA-id order after the user's plain klein LoRAs, its trigger put where the prompt names the actor; one trained for another transformer size is skipped with the reason; with no picture LoRA an image job's file is byte for byte as before | `imagegen/actor_loras.py`, `imagegen/recipe.py` `job_loras`, `imagegen/start_jobs.py`, `imagegen/still.py`, `application/runtime_models.py` `picture_cast`, `seed_picture_cast`; `tests/unit/test_picture_loras.py`, `tests/fixtures/image_jobs/`, `tests/contract/test_browser_seed_cast_pictures.py` | Arch "Actor LoRA training", "Identity LoRAs: triggers and the cast per segment"; [0018](docs/adr/0018-an-actors-lora-enters-only-its-segments.md), [0034](docs/adr/0034-an-actors-train-makes-a-video-lora-then-a-picture-lora.md) |
| A training's new LoRA, video or picture, retires the actor's earlier one (by its header, and the one the actor was bound to: a restored actor's; never one another actor is bound to) only after its checks (a refused one, or one whose earlier LoRA cannot be retired, is withdrawn and the earlier one stays bound and in place). Deleting an actor deletes their current and retired LoRAs of both kinds, recorded first so a held file is hidden at once and deleted when let go, never one another actor has; Storage counts and removes picture LoRAs with the video ones; LoRAs without an actor lists both kinds, and Restore actor brings one actor back with both of their LoRAs | `training/jobs.py` `_export`, `actor_deleted`, `delete_orphan_lora`, `finish_deletes`, `training/export.py` `actor_deletion_folders`, `cast/library.py` `orphan_loras`, `restore_lora_actor`, `application/storage.py` `Places`; `tests/unit/test_training.py`, `tests/unit/test_picture_training.py`, `tests/unit/test_picture_lora_storage.py`, `tests/contract/test_browser_picture_lora_storage.py` | Arch "Actor LoRA training", "Settings > Storage"; [0034](docs/adr/0034-an-actors-train-makes-a-video-lora-then-a-picture-lora.md) |
| A video LoRA's switch belongs to one model file; a key's size follows from the Windows names it is made of | `models/picks.py` | Arch "Model folders: two trees and an overlay"; [0019](docs/adr/0019-lora-switches-belong-to-a-model-file.md) |
| A keyframe (the end picture) is made at the user's request and sent with the words; nothing makes one inside a render | `application/runtime_keyframes.py` | Arch "Keyframe directions"; [0021](docs/adr/0021-keyframe-directions.md) |
| A scene's prepared pictures stay with it until the user removes them: each picture made is placed at once in its scene's storyboard row (released to the collector only once the row is saved); the collector keeps what a row holds and what a direction record not made into a segment names, in any scene; leaving a scene, a restart or closing a panel lets none go, and the page deletes none | `application/runtime_keyframes.py` `_new_draft`, `_named_drafts`, `_prune_keyframes`, `application/runtime_storyboard.py` `_place_draft`, `_empty_place`, `persistence/store.py` `unmade_keyframe_drafts`, `web/src/usePlace.ts`; `tests/unit/test_kept_pictures.py`, `tests/contract/test_browser_kept_pictures.py` | Arch "Keyframe directions", "Storyboard"; [0033](docs/adr/0033-a-scenes-prepared-pictures-stay-with-it.md) |
| A prepared picture is workable or undone by lineage (its own file, then its source down the chain), computed when a view is built and never stored; an undone one is made again only by the user's Remake, and nothing starts by itself; Make the video names the beats whose end picture is undone and, when the user goes on, sends them without one, byte for byte as a beat that never had one (ruling C1) | `domain/storyboard.py` `undone`, `application/runtime_storyboard.py` `_workable`, `_check_beats`, `_send_beats`, `web/src/storyboardRules.ts` `makeVideoConfirm`; `tests/unit/test_undone_pictures.py`, `tests/contract/test_browser_undone_pictures.py` | Arch "Keyframe directions", "Storyboard"; [0033](docs/adr/0033-a-scenes-prepared-pictures-stay-with-it.md) |
| A scene that starts (or starts again) with a storyboard takes the board and the beats queued behind its opening in its own step and transaction, all or nothing; what Start again says it sends is the rule that sends it | `application/runtime_storyboard.py` `BoardStart`, `_board_start`, `domain/storyboard.py` `again`, `persistence/store.py` `save_step`; `tests/unit/test_start_again_storyboard.py` | Arch "Storyboard"; [0022](docs/adr/0022-storyboard-over-the-direction-queue.md) |
| A storyboard beat is one keyframe direction in the ordinary queue, never split; its end picture is made when its words are confirmed, through the keyframe edit path, and never remade by itself | `application/runtime_storyboard.py` | Arch "Storyboard"; [0022](docs/adr/0022-storyboard-over-the-direction-queue.md) |
| The app's code is MIT; third-party code, models and pictures keep their own licences and are named; GPL code gives ideas only, never code; copied or transcribed permissive code carries its attribution and licence copy; tracked files name no file of the user's overrides | `LICENSE`, `THIRD_PARTY.md`, `docs/licenses/`, `tests/fixtures/images/PROVENANCE.md`, `tests/windows_gpu/smoke_picks.py` | Arch "Licence, fixtures and smaller cards"; [0025](docs/adr/0025-mit-licence-and-third-party-material.md) |
| Until 1.0.0 no further end-to-end performance tuning; performance work, quality (the director's and the video model's) and speed and resources, is planned after 1.0.0 in the Performance milestone; no comparative frameworks or runtime bake-offs; RAM and VRAM guards are hard gates; render time is measured and reported, never a pass/fail ceiling | `AGENTS.md` "Policy", `CLAUDE.md` "Product rules for agents", `host_memory.py`, `device_memory.py` | Arch "Non-negotiable contracts" (Build-first policy); [0037](docs/adr/0037-performance-work-is-planned-after-1-0-0.md) |
| `IATDN_GPU_WORKER_VRAM_CAP_GIB` (measurement only) makes the card look smaller to the worker's allocator (no headroom), the room check and the image model's fit, Generate and Fit included; unset, nothing changes | `inference/vram_cap.py` | Arch "Licence, fixtures and smaller cards" |
| What decides about other processes' card memory reads it device-wide (`device_memory.read`), never `torch.cuda.mem_get_info`, which leaves them out here; a model child reads it before its own CUDA context exists, and its allocator limit leaves the headroom and that context free. A card that cannot be read, or not told apart from another, counts as small: a picture loads offloaded with the video worker stopped, klein goes before video work, and a training or a background step is refused in plain words. Train refuses a card that cannot hold the trainer before it asks to download anything or unloads a model, and the doctor describes the same card | `device_memory.py` `read`, `device_0`, `imagegen/still.py` `allocator_limit_gib`, `imagegen/driver.py` `limit_vram`, `inference/vram_cap.py`, `training/jobs.py` `TrainingRunner.start`, `training/handoff.py` `card_refusal`, `doctor.py` `check_gpu`, `training/driver.py` `check_handoff`, `training/backgrounds.py` | Arch "Resident inference services and GPU memory custody"; [0031](docs/adr/0031-the-cards-memory-is-read-device-wide-and-a-small-card-holds-one-model.md) |
| Alone on the card (an edit with no worker running, Generate, Fit) the image model loads by one rule: whole when it fits, else offloaded (sequential CPU offload, layer by layer: the same picture, slower) when that and its host RAM fit, else it is refused in plain words. On a small card (its whole memory below klein whole + the worker + the headroom, 25.1 GiB) one model is loaded at a time: the worker stops before a picture, and klein is gone, its process too, before a worker starts, renders or fills; it stays between pictures, and nothing is preloaded. On a larger card klein loads whole beside the worker when it fits; short of host RAM only, a full worker releases its optional parts first (ADR 0028); otherwise the worker stops and the one rule decides. The worker stops only when klein could load then (what is free plus what a stop gives back by measurement, and the RAM with the memory table's figure). An offloaded klein holds its weights in host RAM and goes before any worker starts | `imagegen/still.py` `exclusive_mode`, `beside_worker_mode`, `small_card`, `KleinStills.shortfall`, `imagegen/driver.py`, `application/runtime_gpu.py` `GpuOwner.make_picture`, `GpuOwner.make_room` | Arch "Resident inference services and GPU memory custody", "Keyframe directions"; [0026](docs/adr/0026-the-image-model-offloaded-on-smaller-cards.md), [0031](docs/adr/0031-the-cards-memory-is-read-device-wide-and-a-small-card-holds-one-model.md) |
| No model loads while another model's process may still be there. "Ready" and "a process is there" are two questions: the worker's client, the edits' image client, the director's server, and the steps of a starting image's and a training's job, however they end, forget a process only once its whole tree is confirmed gone; until then it is never used again. Whatever would load or use a model (an edit, a preload, a render, a worker's start, restart or switch, a starting image, each step of a training, the take-over of the whole GPU), also one that is loaded already, makes one more bounded attempt to end it, then refuses in plain words; once it has gone, work goes on without a restart of the app. Ending a process never replaces the error being reported, and the worker's client never does it with its lifecycle lock held | `childproc.py` `ManagedChild.gone`, `end_confirmed`, `StepProcess`, `ProcessStuckError`, `inference/client.py` `GpuWorkerClient._condemn`, `_end`, `process_left`, `imagegen/still.py` `KleinStills.process_left`, `steering/llama_server.py` `LlamaServer.stop`, `imagegen/start_jobs.py` `StartImageRunner.end_process`, `training/jobs.py` `TrainingRunner.end_process`, `application/runtime_gpu.py` `GpuOwner._jobs_gone`, `GpuOwner.clear_stills`, `GpuOwner.make_picture`, `GpuOwner.hand_over` | Arch "Resident inference services and GPU memory custody"; [0031](docs/adr/0031-the-cards-memory-is-read-device-wide-and-a-small-card-holds-one-model.md) |
| Before the video worker fills its weights (no worker serves the bundle, or it has not rendered), the GPU lane compares the picked transformer's measured need plus the 6 GiB floor with the RAM available and the commit left, and refuses in plain words when short (below the lean need, ADR 0028); a page-lock refused for memory ends the worker (`HOST_MEMORY`) with plain words too. Every memory need of the video and image models is stated once, measured, in `host_memory.py`; the doctor warns from the same table (RAM, and RAM plus the page file). A training's needs are its recipe's, measured: `training/recipe.py` (the video LoRA) and `training/picture_recipe.py` (the picture LoRA): the card, RAM and (#72) the commit left, checked at the hand-off and again in the trainer's process before anything loads | `host_memory.py`, `training/recipe.py`, `training/picture_recipe.py`, `application/runtime_gpu.py` `GpuOwner.check_video_memory`, `inference/ltx_adapter.py` `_windows_host_bytes`, `doctor.py` `check_ram`, `check_commit` | Arch "Resident inference services and GPU memory custody"; [0027](docs/adr/0027-the-computers-memory-checked-before-the-video-model-loads.md) |
| The video worker keeps every part but the text encoder page-locked only on a computer with RAM for the app's whole budget and the full need available now; otherwise it runs lean (the transformer only; the other parts read from their files at each use, the same output bit for bit). The choice is made per worker start, through upstream's placement policy, and reaches the worker as `IATDN_GPU_WORKER_LEAN` (render requests unchanged); a full worker short of host RAM for the image model releases its optional parts (`release_parts`) instead of stopping when they give enough back, and stays lean until it restarts | `host_memory.py` `video_retention`, `application/runtime_gpu.py` `GpuOwner.check_video_memory`, `GpuOwner.release_parts`, `inference/ltx_adapter.py` `RetainOnlyCheckpoint`, `release_optional_parts`, `inference/client.py` `GpuWorkerClient.use_retention` | Arch "Resident inference services and GPU memory custody"; [0028](docs/adr/0028-the-video-model-runs-lean-when-the-computer-is-short-of-memory.md) |
| An offloaded image model keeps its text encoder in host RAM only on a computer with RAM for the app's whole budget and the full need available now; otherwise it runs lean: the text encoder is built empty and each layer's weights are read from its files straight to the GPU while a new prompt is encoded, the last prompt's embeddings kept (the same pictures bit for bit). The image child chooses right before the load (edits, Generate and Fit); its job files do not change for it. An offloaded klein is never beside a video worker (ADR 0031) | `host_memory.py` `image_retention`, `imagegen/still.py` `offload_retention`, `imagegen/driver.py` `host_choice`, `FileWeights`, `klein_streamed_text_encoder` | Arch "Resident inference services and GPU memory custody", "Keyframe directions"; [0029](docs/adr/0029-the-image-model-runs-lean-when-the-computer-is-short-of-memory.md) |
| Below `RAM_LEAN_GIB` of total RAM (the load check's lean FP8 need beside Windows and the director) the 4-bit video model is recommended where it is picked (never picked for the user), not when the LoRAs on would make it need as much. Below `RAM_DIRECTOR_GIB` the director's switch starts off without a stored choice, and the director starts at its first use instead of at launch; it then stays loaded until the app closes. The page takes that default from the server and shows nothing that uses the switch until it is known. The thresholds are derived, not measured | `host_memory.py` `four_bit_advice`, `director_starts_off`, `director_notes`, `application/models_in_use.py` `four_bit_recommendation`, `application/runtime_downloads.py` `start_deferred_director`, `application/runtime_ports.py` `ServiceDirector`, `application/runtime_gpu.py` `GpuOwner.check_video_memory`, `server/page_rules.py`, `web/src/directorSwitch.ts`, `doctor.py` `check_ram` | Arch "Resident inference services and GPU memory custody"; [0030](docs/adr/0030-small-pcs-get-the-4-bit-model-recommended-and-the-director-off.md) |

Rules that have a section in `docs/architecture.html` and no decision record yet: segment length and parts ("Segment
length and parts (D6)"), takes and redo ("Takes and redo"), the director's two requests ("Two director requests
per direction (W24)"), deletes ("Deleting scenes, segments and history"), content-tagged media URLs ("Browser
transport"), and words on the page ("Plain words, the director’s slot and Models in use").

Working rules for a change:

* A new kind of GPU work is a new `GpuWork` kind under the GPU owner's one rule (it asks `refusal` at its submission,
  and is asked again and registered in one step when it is accepted, `claim`, until its last use of the GPU; before
  anything else when its preparation changes the models), loads its model on the lane, and holds the media it reads.
* A new collaborator, or a new member the runtime calls on one, is declared in its port (`application/runtime_ports.py`);
  a fake answers what it cannot do explicitly (the port's `...Cannot` base), never by leaving the member out.
* A new revision field is a nullable column; a missing value means the behaviour before it existed.
* A request the worker accepts must be byte for byte the earlier request when the new option is off.
* What the page checks before sending comes from the code that enforces it (`GET /api/page-rules`).
* No user-facing text names a slice, a bundle id or an exception class (`tests/unit/test_plain_words.py`).
* An error reaches the page through `page_errors.py` (in the page, `errorWords.ts`): the app's own words, else what
  failed and what to do next. An error written for the user is a `UserError` (`domain/user_error.py`), made with its
  words for the user. Answers, other errors and whatever is kept to be shown later use only those words, never an
  error's own text (`str()`, its arguments, notes, cause or traceback), so a technical error has nothing to show,
  whatever catches it. The technical error goes to the log and, for a direction, under the History's Details
  (`page_errors.recorded`). One more text is a library's: where the user's own TOML file is wrong, which its parser
  says only in its error's message (`models/formats.py` `toml_refusal`).
* A route or another error repeats an error's words (`words_or_raise`) only when it catches a `UserError` (a missing
  thing is `domain/types.py` `NotFound`), never a broad class such as `ValueError` or `KeyError`. Any other error, and
  one that has no words, is left to `server/refusals.py`, which answers it, and a request that does not fit its route,
  in fixed words, without the request's values, and logs the details, a defect's traceback once (the server the app
  runs on does not log it again: `server/api.py` `LoggedOnce`).
* A path made from a name that comes from a request or from a file the app reads is checked by `safe_paths.py` where it
  is made, before anything opens, lists or stats it. Only `domain/references.py` `is_lora_id` says what a LoRA's id may
  be. The page's own files are served by `server/api.py` `PageFiles`, which checks the path the same way.
* The page makes a blob URL from a user's file only in `web/src/filePreview.tsx`: its type comes from the file's own
  first bytes, never from its name, and it is always a picture's.
* `docs/http-api.md` lists every registered route; a new route is added there in the same commit.

## 8. Tests

| Tier | Where | What it uses | Run |
|---|---|---|---|
| Unit | `tests/unit/` | In-memory state, fakes for the director, the worker and the media port | `pytest` (the default) |
| Contract | `tests/contract/` | Real FFmpeg, real HTTP, the fake worker pipeline, the built page in the installed Edge through Playwright | `pytest` (the default); the browser timing tests are marked `serial` |
| Real GPU | `tests/windows_gpu/` | The RTX 5090 and the real models | `pytest -m windows_gpu`, only after a change to inference or weights |
| Live director | marked `director_live` | The real CPU director | `pytest -m director_live` |
| Page rules | `web/src/*.test.ts(x)` | Pure functions and a few components | vitest in `web/` |

A test run refuses to import another checkout's `src` (`tests/conftest.py`, `tests/checkout.py`). `pytest -n auto` is
opt-in. The helpers the GPU smokes share (the host-memory guard `memwatch.py`, the device-memory sampler
`hold_smoke.py`, the path guard `guard.py`, `scratch_roots.py`, `smoke_picks.py`) live beside them in `tests/windows_gpu/`;
they are evidence tooling, not tests.

## 9. Known gaps (review of 2026-11-29)

Current gaps found by the architecture review, scheduled for fixing. Recorded so that nobody mistakes them for
intended design.

* **F1.** Closed by W45: keyframe edits, storyboard end pictures and previews count as GPU work for the other GPU jobs
  (in flight, waiting on the GPU lane, or on their way to it), are refused with the current reason while another job
  holds the GPU (none can take it while they wait), and hold the media they read (a delete or Delete history waits) (`application/runtime_keyframes.py` `_hold_keyframe`; since W46a the GPU owner's one rule,
  `application/runtime_gpu.py` `GpuOwner.refusal` and `GpuOwner.claimed`).
* **F2.** Closed by W46a and W46b. `SceneRuntime` is still one class across thirteen modules that also hosts
  training, image jobs and downloads. W46b (b): the application layer moved out of `domain/` into `application/`;
  every module of `domain/` is pure and tested so (`test_domain_is_pure`). W46a: (a) every
  collaborator is a declared port listing every member the runtime and the server call, called directly; optional
  capabilities answer "cannot" explicitly; the `getattr` probes are gone (domain: 87 on collaborators or the runtime
  itself before, 0 after; server: 88 on the runtime before, 0 after); the collaborators built around the runtime are
  wired in one typed step; `tests/unit/test_ports.py` fails when a real implementation, a fake or the runtime misses
  a member. (c) one owner of GPU work (`application/runtime_gpu.py` `GpuOwner`, ADR 0023) answers "may this start" for
  every kind of GPU work; W45's F1 checks are that one rule.
* **F3.** Closed by W45: a failed store write after a coordinator step is a storage fault: new work and scene changes
  are refused with a plain reason, shown in `GET /api/state` (`storage_fault`) and on the page; playback and Stop go
  on, and the next start's recovery converges (`application/runtime_core.py` `_storage_failed`).
* **F4.** Closed by W45 and W46b. W46b: the media reclaimer plans and journals a run inside the runtime lock and
  renames and deletes on `scene-gc` after it, so `snapshot()` and `GET /api/state` never wait on the disk
  (`media/gc.py` `MediaReclaimer.plan` and `act`, `application/runtime_media.py`); the publish stays inside the lock;
  the keyframe and end-still collectors still prune inside it after each run. W45: the GPU client waits for a worker's
  exit outside its lifecycle lock (`serving()` and `status()` answer meanwhile; W61: a stop's and a start's end of its
  tree too), and a playback heartbeat whose lease
  set is unchanged and whose journaled deadline is more than half a TTL away is not written again.
* **F5.** Closed by W43: a page left open across an app restart now fetches the new request token.
* **F6.** Closed by W45: every coordinator read goes through the locked `SceneRuntime.snapshot()`; the test suite
  asserts the lock in the coordinator's `snapshot()` and `handle()` (`runtime_core.CHECK_COORDINATOR_LOCK`).
* **F7.** Closed by W45: the media library's caches (manifests, action timings, upload hashes) are least recently used
  and never evict the current scene's media; a bundle's miss hashes each file once (`server/media_library.py`,
  `media/bundle.py` `read_published_bundle`).
* **F8.** Closed by W46b: a `deleted` asset row whose entry is gone and whose ids the id floors cover is purged by the
  next reclaimer run, which reads the journal once; `GET /api/state` lists the takes from their shown columns
  (`persistence/store.py` `published_takes`), never whole records. The scene list and the history still read the
  records they show.
* **F9.** Closed by W45: closing the app (or stopping the worker) with a render in flight terminates the worker tree at
  once; the result is discarded and the next start's recovery marks the revision interrupted. The project owner's open
  question, a render superseded by a new starting picture, is settled by W47 (ADR 0024): it is stopped at once, the
  worker keeping its models; within a scene a render is still never interrupted.

Release hardening: W48b settled the licence (MIT, ADR 0025), the test fixtures (generated, fictional people), the
attribution of the format readers and the README's install criteria; W51 let the image model run on smaller
cards, offloaded (ADR 0026); W52 made FLUX.2 [klein] the one image model (another family's files are refused like any
unknown file); the remaining public material is tracked separately and is not part of this map.
