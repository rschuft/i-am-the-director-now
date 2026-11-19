# I Am the Director Now

A local, continuously steerable video director for Windows. An uploaded image is
the opening scene; an optional seed prompt describes the action it opens with
(it cannot move the scene to a different place or change its look; the pinned
model always starts from the image as uploaded). Short follow-up directions
steer new action segments separated by animated idle loops. A small CPU visual
director (Gemma 4 E2B QAT, via llama.cpp) interprets scene intent, while the
official LTX-2.5 pipeline renders synchronized video and audio on the GPU.
Everything runs on your machine; the web server listens on `127.0.0.1` only.

> **Version 0.1.0: the first working release (S00-S13 complete).** Install with
> `scripts\bootstrap.ps1`, start with `scripts\start.ps1`, open the page, upload an
> image, watch its idle loop and type what happens next. Update with
> `scripts\update.ps1`, check with `scripts\doctor.ps1`. See [What to expect](#what-to-expect),
> [Known limitations](#known-limitations) and [Status](#status).

## Requirements

| | |
|---|---|
| OS | Windows 11 x64, PowerShell 7 (`pwsh`), Git on `PATH`, internet access for setup |
| GPU | NVIDIA RTX 5090-class with 32 GB VRAM and a current driver (CUDA 13.2 ships in the PyTorch wheels; no CUDA toolkit needed) |
| RAM | ~64 GB (LTX keeps about 27 GiB of weights page-locked in host memory and streams the text encoder from disk on every render) |
| Python | 64-bit CPython 3.12 reachable as `py -3.12`, e.g. via the Python install manager (`py install 3.12`); 3.12.10 is the verified version |
| FFmpeg | 8.0.1 full build (gyan.dev) with `ffmpeg.exe` and `ffprobe.exe`, including the `libx264` and `aac` encoders |
| Node.js | 24 with npm, only to build the `web\` browser UI (bootstrap builds it; Node is not used at run time) |
| Browser | Microsoft Edge (part of Windows 11) or another current browser with H.264/AAC playback |
| Disk | ~80 GB free in the clone's drive (model files ~75 GB, `.venv` ~3.5 GB) |

## Install

All commands run from the clone root in PowerShell 7. Check the result at any
time with `scripts\doctor.ps1` (see *Doctor*).

### 1. Bootstrap the environment

```powershell
pwsh -NoProfile -File scripts\bootstrap.ps1 -Dev
```

Bootstrap is idempotent; a re-run only re-verifies hashes and the environment.
It:

1. creates `.venv` from `py -3.12` (recreating it if it is not 64-bit CPython 3.12);
2. downloads the pinned `uv` into `.local\tools\uv` and verifies its SHA-256;
3. syncs `.venv` exactly from the committed `uv.lock` (`uv sync --locked`) and runs `pip check`;
4. checks out the pinned LTX-2 source, read-only, under `.local\upstream\LTX-2`;
5. downloads the pinned CPU llama.cpp build into `.local\tools\llama` and verifies its hashes;
6. locates FFmpeg and records it in `.local\config\ffmpeg.json`;
7. builds the browser UI into `web\dist` (`npm ci` and `npm run build`, npm cache under
   `.local\cache\npm`) when it is missing or its sources, `package-lock.json` or the Node
   version changed; otherwise it only checks the stamp in `.local\cache\web-build.json`.

Switches:

| Switch | Effect |
|---|---|
| `-Dev` | Also install the dev group (pytest, httpx, playwright). Without it, a sync removes them, so pass `-Dev` on every run if you want to run tests (`update.ps1` keeps the dev group when it is installed). |
| `-Models` | Download (only missing or corrupt files) and hash-verify the model bundles; see step 3. |
| `-FFmpegDir <folder>` | Folder that holds `ffmpeg.exe` and `ffprobe.exe`. Overrides the default from `components.lock.toml` (`[ffmpeg].default_dir`) and is remembered for later runs. |
| `-Lock` | Maintainers only: re-resolve `uv.lock` from `pyproject.toml` before syncing. |

FFmpeg must report version 8.0.1 and provide `libx264` and `aac`; a binary
whose hash differs from `components.lock.toml` is accepted with a warning.

Do not `pip install`, `uv pip install` or `hf update` into `.venv`: it is synced
exactly from `uv.lock`. If it drifts or breaks, re-run `scripts\bootstrap.ps1`
to repair it.

### 2. One-time Hugging Face access (LTX-2.5 weights are gated)

1. Sign in at https://huggingface.co and accept the license on
   https://huggingface.co/Lightricks/LTX-2.5.
2. Log this machine in with the CLI from the clone environment:

   ```powershell
   .venv\Scripts\hf.exe auth login
   ```

The token is kept by the Hugging Face library in its standard per-user location,
never in the clone. The Gemma director bundle is not gated.

### 3. Download the models

```powershell
pwsh -NoProfile -File scripts\bootstrap.ps1 -Dev -Models
```

This fetches the CPU director bundle (`unsloth/gemma-4-E2B-it-GGUF`, ~4 GB) and
the LTX-2.5 bundle (`Lightricks/LTX-2.5`, ~71 GB) at the revisions in
`models.lock.json`, verifies every file's size and SHA-256, and writes
`.local\models\bundles.json`. The bundles are independent: if the gated LTX
download is refused, bootstrap prints one actionable message and exits with code
3 while the director bundle still completes. Fix access and re-run; finished
files are not downloaded again.

The same step without bootstrap:

```powershell
.venv\Scripts\python.exe -I -m i_am_the_director_now.models fetch [--bundle director|ltx]
```

## Start

```powershell
pwsh -NoProfile -File scripts\start.ps1            # http://127.0.0.1:8765/
pwsh -NoProfile -File scripts\start.ps1 -Open      # ... and open it in the default browser
pwsh -NoProfile -File scripts\start.ps1 -Port 9000
```

`start.ps1` runs the app with the clone's `.venv` in isolated mode, never installs,
updates or downloads anything, and binds to `127.0.0.1` only. Before launching it
checks that `.venv`, the browser build (`web\dist`) and the verified model bundles
are there and that the port is free; each problem is one line naming the script
that fixes it (see *Troubleshooting*), and nothing starts.

At startup the CPU director starts at once and the console prints

```
INFO:     I Am the Director Now 0.1.0 is ready at http://127.0.0.1:8765/ (started in 3.4 s; Ctrl+C stops it)
```

after a few seconds. The page works from then on. In the background the GPU worker
loads the video pipeline and pre-encodes the fixed idle-loop prompt, so the first
scene does not pay for that (`GPU worker ready in 21-25 s` on the target PC; it
takes about 12 GiB of RAM at that point, which the first scene would otherwise
take). A scene started before that line appears waits for it. `-NoWarmup` leaves
the GPU worker to the first scene instead.

Stop the app with **Ctrl+C** in its console: the server shuts down, the GPU worker
and the director stop, and the console prints `Stopped.` (within about 8 s). Closing
the console window also ends the app, the director and the GPU worker at once.
Whatever was committed is kept (see *Scene memory and restarts*).

| Switch | Effect |
|---|---|
| `-Port <n>` | Loopback TCP port (default 8765) |
| `-Open` | Open the default browser at the app's URL once it is ready |
| `-NoWarmup` | Do not start the GPU worker at startup; the first scene starts it |
| `-NoOverrides` | Ignore every model replacement in `.local\models\overrides\` for this run (see [Replacing models](#replacing-models)) |

### Using the player

Open **http://127.0.0.1:8765/** in Microsoft Edge (or the port you passed). The page is
one large widescreen player with the direction box underneath:

1. **Add a starting image.** Choose a photo and press *Start scene*. Leave the optional
   prompt blank and the image itself opens the scene. With a prompt ("describe what
   happens from this image"), the scene opens with that action starting from this exact
   image; the prompt cannot move the scene to another place or change its look.
2. The image appears at once as a still labelled **Starting image** while the status
   line says *Initializing*. The GPU worker loads at startup (about 25 s, see *Start*);
   a scene started before it is ready waits for it.
3. The still gives way to the moving **idle loop** (with a seed prompt, the opening
   action plays first, then its idle loop). The loop repeats for as long as you like.
4. Type what happens next ("set the table") and press Enter or *Direct →*. You can type
   a direction while the scene is still initializing; it waits as *queued*. While the
   next scene renders the idle keeps looping ("Idling while the next scene renders").
   When the new scene is ready it starts at the end of a loop cycle, plays its whole
   action (about 9-10 s) and settles into its own idle loop.

The status line shows *Initializing*, *Rendering next scene* or *Ready*, plus errors.
While a direction is worked on, a **progress bar** next to it shows its steps: the
director writing the prompt (CPU), the action render (conditioning, diffusion, decoding,
encoding), finishing, the idle render and publishing. Only the diffusion phase has a real
count (the 8 + 3 denoising steps, shown as "diffusion 5/11" and a filling segment); the
other steps show as running (striped) without a percentage. "+1 waiting" means another
direction waits behind it. The bar clears to *Ready* when the scene publishes, fails or is
replaced. The current scene's size (for example 576×320 · 24 FPS) is shown on the right.
*History* (collapsed under the box) lists your directions verbatim, the prompt each one
was rendered with, and its status.

**Director switch.** The *Director on/off* switch right next to *Direct →* (and next to
*Start scene*) applies to each submission as it is set when you press the button; the page
remembers your last choice. On (the default), the CPU director turns your words into the
detailed LTX prompt. Off, your text goes to LTX **exactly as typed**: no rewrite, and the
scene's fixed description of its people is not added in front. The pictures still continue
from the last frames that played (the same frame, motion and scene-reference conditioning),
and a seed prompt sent this way still starts from your image. *History* marks such
directions *direct*.

**Settings.** *Settings* (top right) opens a window with:

- **Render size** for the **next new scene**: 576×320 (default; an action renders in about
  15 s), 768×448 (about 21 s) or 1024×576 (about 32 s), measured on this PC with the GPU
  worker warm; memory use is the same at every size. A running scene keeps its size (every
  opening, action and idle of one scene has the same size); the new size starts with the
  next image you add. Larger is sharper, not more stable (see *Known limitations*).
- **Prompts**: the director system prompt, the director's appearance-description request and
  the idle prompt (the LTX prompt of every idle loop). Edit and *Save*; an edit applies from
  the next direction on, never to a render that is running. *Restore original* brings back
  the shipped text. An empty or over-long text, control characters or chat-template tokens
  are refused. The video is scaled up smoothly to
the width of the window; double-click it (or use *Full screen*) for full screen. If the
browser blocks sound until you interact, the player starts muted; *Sound on* unmutes it.

To start over with another image, press *Add image* next to the direction box; the new
image begins a new scene. Reloading the page, or restarting the app, brings back the
last finished scene's idle loop.

### What to expect

Measured on the target PC (RTX 5090, 64 GB RAM) in the release acceptance run
(details in `docs\build-provenance.md`, "Release acceptance on the target PC"):

| | Typical |
|---|---|
| App ready after `start.ps1` / GPU worker warmed up | about 3-5 s / about 25 s |
| Your image on screen after *Start scene* | under 0.1 s |
| First idle loop of a new image (no prompt), first scene after a start | about 40 s (the first render also loads the video model into RAM) |
| A direction, from Enter until its action starts playing | about 36-39 s (director ~4-6 s, render ~23 s, idle loop ~7-8 s) |
| An image with a seed prompt, until the opening action plays | about 35 s (once the model is loaded) |
| The first direction after a restart or after a GPU worker failure | about 75-80 s (the GPU worker starts and loads the model again) |

- **Actions are about 9-10 seconds** (241 frames rendered at 24 FPS, 576×320, scaled up
  smoothly), with sound. A direction continues from the last second of the idle loop that
  was just playing: that second is rendered again as the start of the clip and then cut,
  so the action you see is 217 frames (about 9 s) long; the opening action and a
  direction after a zoom idle are the full 241 frames. Each one plays to its end; nothing
  cuts into it.
- **Idle loops are about 2 seconds** (4 s for the zoom fallback, see *Known
  limitations*) and repeat until the next action is ready; the
  switch happens at the end of a loop cycle (about 33 ms between the last and the next
  frame in the measurements).
- While a direction renders, the current idle keeps looping and the status line says
  *Rendering next scene*. One direction renders at a time; a newer direction typed
  meanwhile replaces one that has not started yet.
- **A seed prompt describes action that starts from your image.** It cannot move the
  scene to another place, change the look or add a new setting: the pinned model always
  starts from the image as uploaded. Describe what the people in the picture do.
- Write directions as visible action ("she sets the table", "he nods slowly"). The CPU
  director turns them into a detailed prompt grounded in the current frame; *History*
  shows what was rendered.
- If something fails (for example the GPU worker crashes), the idle keeps looping, the
  status line names the failure in one line, and the next direction starts a fresh GPU
  worker automatically.

### HTTP API

The page uses the loopback HTTP API (S07):

| Route | Purpose |
|---|---|
| `POST /api/seed` | Multipart `image` plus an optional `seed_prompt` (and `direct=true` to send it to LTX as typed). Image only = the image is the first scene (literal anchor); with a seed prompt, an opening action renders from it first. Starts a new scene at the size chosen in Settings; returns `epoch` and `revision`. |
| `POST /api/scene` | JSON `{"instruction": "...", "direct": false}`: the next direction (kept verbatim, at most 2000 characters; `"direct": true` = director off, sent as typed). Returns its `revision`. Sent before the first idle loop is ready, it waits. |
| `GET /api/state` | Current action/idle/anchor media URLs, preview, rendering status, recent directions, preferences, the startup recovery report, the read-only model selection (`diagnostics.models`) and media storage (`diagnostics.media`). |
| `GET /api/events` | Server-sent events of every state change, resumable with `Last-Event-ID` (or `?after=<seq>` from the state). |
| `PATCH /api/preferences` | The render size for the next new scene: `{"width": 768, "height": 448, "fps": 24}` (576x320, 768x448 or 1024x576 at 24 FPS). Saved and restored at the next launch; a running scene keeps its size. |
| `GET /api/settings` | The editable prompts (text, shipped default, edited or not) and the size choices with their measured action time. |
| `PUT /api/settings/prompts/{id}` | JSON `{"text": "..."}`: save an edit of `director_system`, `appearance_request` or `idle` (applies from the next direction). |
| `POST /api/settings/prompts/{id}/restore` | Back to the shipped text. |
| `POST /api/playback` | Lease heartbeat/release for the media the player holds (kept across restarts until they expire). |
| `GET /media/{id}/{file}` | Published media and the normalized upload, with HTTP range requests. |
| `GET /api/scene-context`, `GET /api/director/context`, `GET /api/director/status` | Read-only diagnostics. |

Security: only `Host: 127.0.0.1:<port>` or `localhost:<port>` is answered, and a
cross-origin or cross-site request is refused. Every POST/PATCH needs the
per-launch token cookie that loading `/` sets (HttpOnly, SameSite=Strict); a
script or another tool first loads `/` with a cookie jar. Submissions accept an
`Idempotency-Key` header, so a retried request does not create a second revision.

## Update

```powershell
pwsh -NoProfile -File scripts\update.ps1
```

Updates are explicit: the app never updates itself, and an update never runs at
startup. `update.ps1`:

1. refuses while the app (or any other program from this clone) is running, and
   while the clone has local changes; nothing is changed then;
2. runs `git pull --ff-only` on the current branch (never a merge or a rewrite);
3. prints the new commits and the areas they touch (Python packages, pinned
   tools, model pins, browser UI, database schema, ...);
4. runs `bootstrap.ps1`, which re-syncs `.venv` exactly from the new `uv.lock`,
   re-verifies the pinned tools and rebuilds `web\dist` when its sources changed.
   It adds `-Models` only when `models.lock.json` changed, and keeps the dev group
   if it is installed (or pass `-Dev`);
5. records the step in `.local\logs\update.log` and prints the rollback command.

A change to the scene database layout is applied by the app at its next start,
after it saves a backup next to the database (`state.sqlite3.v<N>-<time>.bak`).

**Rolling back** (printed by the update with the exact commit):

```powershell
git reset --keep <previous commit>
pwsh -NoProfile -File scripts\bootstrap.ps1
```

If the newer version already migrated the database, the older version refuses
it; copy the `.bak` it saved back over `.local\data\state.sqlite3` (with the
app stopped).

## Doctor

```powershell
pwsh -NoProfile -File scripts\doctor.ps1          # add -Deep to re-hash the ~75 GB of model files
```

The doctor changes nothing. It prints one line per check, `OK`, `WARN` or `FAIL`,
with the fix for anything that is not OK, and exits with code 1 if anything
FAILs. It checks Windows and PowerShell, Git, the base CPython 3.12, `.venv`
against `uv.lock` (`uv sync --check`) and `pip check`, the pinned `uv` and
llama.cpp file hashes, FFmpeg's version, encoders and hash, whether `web\dist`
matches its sources (it asks for Node.js only when a rebuild is needed), the
NVIDIA GPU and driver (`nvidia-smi`), free disk on the clone's drive (counting
models still to download), RAM, both model bundles (sizes against the verified
manifest; `-Deep` re-hashes them), whether you are logged in to Hugging Face
(yes/no from `hf auth whoami`; the token is never read or shown), model
overrides, the scene database's schema version, the media folder against its
2 GiB ceiling, and whether the port is free (`-Port <n>`). Example:

```
OK    gpu: NVIDIA GeForce RTX 5090, driver 616.64, 32607 MiB
FAIL  models.ltx: LTX-2.5 bundle: not installed  -> fix: accept the license at https://huggingface.co/Lightricks/LTX-2.5, run .venv\Scripts\hf.exe auth login, then pwsh -NoProfile -File scripts\bootstrap.ps1 -Models (about 71 GB)
```

## Troubleshooting

| You see | Do this |
|---|---|
| `[start] Not installed yet (no .venv)` | `pwsh -NoProfile -File scripts\bootstrap.ps1 -Models` |
| `[start] The browser UI is not built` | Install Node.js 24, then `pwsh -NoProfile -File scripts\bootstrap.ps1` |
| `FAIL  models.ltx: ... not installed` (from `start.ps1` or the doctor) | Accept the LTX-2.5 license, `.venv\Scripts\hf.exe auth login`, then `bootstrap.ps1 -Models` (see *Install*) |
| `FAIL  port: 127.0.0.1:8765 is in use by another program` | `start.ps1 -Port <another port>` |
| `WARN  port: the app ... is already running` | It is already open at that URL; or stop it with Ctrl+C in its console |
| `FAIL  venv-sync` or `FAIL  pip-check` | `.venv` was changed by hand (`pip install`, `hf update`): `pwsh -NoProfile -File scripts\bootstrap.ps1` restores it from `uv.lock` (add `-Dev` for tests) |
| `FAIL  web: web\dist is older than the web sources` | `pwsh -NoProfile -File scripts\bootstrap.ps1` |
| `FAIL  ffmpeg` | Install FFmpeg 8.0.1 (gyan.dev full build) and run `bootstrap.ps1 -FFmpegDir <folder with ffmpeg.exe>` |
| `FAIL  gpu: nvidia-smi not found` | Install the current NVIDIA driver |
| `GPU worker warm-up failed (the first scene retries)` | The first scene tries again; the reason is in `.local\logs\gpu-worker.log` |
| `The last direction failed: WorkerCrashed: GPU worker failed ...` | Type the direction again: the next direction starts a new GPU worker (about 75-80 s). The full error is in *History* (hover it) and in `/api/state`; if it repeats, run the doctor and check free RAM |
| `FAIL  database: schema version N is newer` | You went back to an older version: update again, or restore the `.bak` that version saved |
| Bootstrap fails with `Filename too long` | Setup writes files up to ~220 characters below the clone. Enable Windows long paths (as administrator: `New-ItemProperty -Path HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem -Name LongPathsEnabled -Value 1 -PropertyType DWORD -Force`) or clone into a shorter folder such as `C:\src`; bootstrap already turns on Git's long-path support for its own Git calls |
| `[update] Local changes in the clone` | Commit, stash or revert them; the update changed nothing |
| `[update] The app or another program from this clone is running` | Stop the app (Ctrl+C) and rerun |
| Anything else | `pwsh -NoProfile -File scripts\doctor.ps1`; logs are in `.local\logs\` (`gpu-worker.log`, `director-llama-server.log`, `update.log`) |

## Running tests

```powershell
.venv\Scripts\python.exe -I -m pytest -q
npm --prefix web test
```

The default run uses mocks, in-memory data and short real FFmpeg/process
contracts; it needs the `-Dev` bootstrap but no models or GPU (the FFmpeg
contracts skip themselves if bootstrap has not recorded FFmpeg). It includes a
browser contract (`tests\contract\test_browser_player.py`, about 15 s) that
drives the built `web\dist` in the system Microsoft Edge, headless, against the
real app with fake rendering; it skips without Edge or a built `web\dist`. No
browser is downloaded. `npm --prefix web test` runs the frontend unit tests
(vitest; set `npm_config_cache` to `.local\cache\npm` to keep npm's cache in
the clone).
Two opt-in markers exercise real hardware and models; they are deselected by
default:

```powershell
# Real RTX 5090 / CUDA contracts; with the models downloaded this starts the GPU worker and renders
.venv\Scripts\python.exe -I -m pytest -m windows_gpu tests\windows_gpu

# Real CPU llama-server with the Gemma director bundle
.venv\Scripts\python.exe -I -m pytest -m director_live tests\contract\test_director_live.py

# Model replacements across real launches (hard links; runs only while .local\models\overrides is empty)
.venv\Scripts\python.exe -I -m pytest -m director_live tests\contract\test_model_overrides_live.py

# start.ps1 in a hidden pseudo console: Ctrl+C after the GPU warm-up (GPU), and closing the console (CPU only)
.venv\Scripts\python.exe -I -m pytest -m windows_gpu tests\windows_gpu\test_console_lifecycle.py
.venv\Scripts\python.exe -I -m pytest -m director_live tests\windows_gpu\test_console_lifecycle.py

# Release acceptance (about 6 and 5 minutes; real media and scene memory, like a user session):
# literal + seeded sessions and a prompt edit through headless Edge; then worker/app crash recovery
.venv\Scripts\python.exe -I -m pytest -m windows_gpu tests\windows_gpu\test_release_acceptance.py
```

Run the real GPU tests one at a time in the foreground; `tests\windows_gpu\memwatch.py`
wraps one run with a memory log and a low-memory guard (see its docstring).

## Where things live

Nothing below is committed; `.venv\` and `.local\` are Git-ignored.

| Path | Contents |
|---|---|
| `.venv\` | CPython 3.12 environment synced from `uv.lock` |
| `.local\tools\` | Pinned `uv` and llama.cpp binaries |
| `.local\upstream\LTX-2\` | Read-only pinned LTX-2 source checkout |
| `.local\models\downloaded\<bundle>\` | Verified model files |
| `.local\models\bundles.json` | Read-only list of the bundles verified on this machine |
| `.local\models\overrides\<slot>\` | Your replacement models (see *Replacing models*); empty = the downloaded defaults |
| `.local\config\ffmpeg.json` | FFmpeg location and hashes recorded by bootstrap |
| `.local\config\director.system.md`, `appearance.request.md`, `idle.prompt.md` | Your edits of the built-in prompts (Settings); a missing file means the shipped original |
| `.local\cache\` | uv, Hugging Face and other download caches; `model-hashes.json` caches replacement-model SHA-256; `web-build.json` stamps the `web\dist` build |
| `.local\media\` | Generated media, capped at 2 GiB (see *Storage*): `staging\`, `published\`, `uploads\`, `trash\` |
| `.local\data\state.sqlite3` | Scene memory (SQLite): scenes, directions, scene context, preferences, model selection per launch |
| `.local\logs\` | Logs: `gpu-worker.log`, `director-llama-server.log` (a new file at each start; the previous runs are kept as `.log.1` ... `.log.4`, at most 4 MiB each), `update.log` |

## Scene memory and restarts

The scene survives a restart. `.local\data\state.sqlite3` keeps small metadata
only - the starting image's mode and seed prompt, every direction as you typed
it with its resolved prompt and outcome, the latest committed scene (its bundle
and anchor frame), the short scene context the director reads, and your
preferences. Media stay files under `.local\media\`; no image bytes and no model
cache are stored in the database.

When the app starts again it shows the last committed scene's idle loop at once
and the next direction continues from it, with the same scene context the
director would have had without the restart. A scene that was still rendering
when the app stopped is not replayed: it is marked interrupted in the history,
and its request is never counted as something that happened.

To start a new scene, upload a starting image: that begins a new scene and the
previous one is no longer continued. Deleting `state.sqlite3` and its
`-wal`/`-shm` files (with the app stopped) forgets all scenes and preferences; media already in `.local\media\`
are left alone. Before a future version changes the database layout it saves a
copy next to it (`state.sqlite3.v<N>-<time>.bak`).

## Storage

Generated media in `.local\media\` is kept under an internal ceiling of **2 GiB**. The
app cleans up after each new scene, when a new starting image is uploaded, every minute
and at startup. It never decides by age alone; it looks at what is in use.

Always kept:

- the scene that is playing now (its action, idle loop and anchor frame), and the first
  scene of the current starting image (its canonical first frame, A0);
- the current starting image;
- whatever the player is holding: the player renews a short lease (30 s) on the clips it
  is showing or has preloaded, and those leases survive an app restart until they expire;
- the inputs and the half-written output of the scene that is rendering now.

Removed right away: leftovers of renders that were superseded, failed or interrupted, and
media from earlier runs that no scene record refers to. Removed only when the ceiling is
reached: older scenes and earlier starting images, oldest first. Their directions stay in
the history (what you typed and the prompt used), without the video. A clip that is open
at that moment (for example while it is being sent to the browser) is skipped and removed
on a later pass.

Cleanup only ever touches `.local\media\`. Models (`.local\models\`, including your
replacements), the database, configuration and logs are never removed. Logs do not grow
without bound: each child-process log starts a new file at every app start and rotates at
4 MiB, keeping at most four older files (the previous runs, so a crash report survives a restart).

## Replacing models

You can replace the CPU director model or single LTX components by dropping files
into `.local\models\overrides\<slot>\`. There is no model menu: the folder name is
the file's role, and replacements are read **only when the app starts**. A running
app never swaps models between scenes; restart it to adopt (or drop) a
replacement. The downloaded files in `.local\models\downloaded\` are never
changed.

| Slot folder | Put exactly | Must match |
|---|---|---|
| `director\` | `model.gguf` + `mmproj.gguf` (+ optional `manifest.toml`) | A Gemma 4 E2B-compatible multimodal GGUF (fine-tune or other quantization) and its matching vision projector |
| `transformer\` | one `.safetensors` (+ optional `manifest.toml`) | The LTX-2.5 22B distilled transformer, in one of the weight formats below |
| `text_encoder\` | one `.safetensors` (+ optional `manifest.toml`) | The LTX-2.5 Gemma text encoder with projection, in one of the weight formats below |
| `video_vae\` | one `.safetensors` (+ optional `manifest.toml`) | The LTX-2.5 video VAE |
| `audio_vae\` | one `.safetensors` (+ optional `manifest.toml`) | The LTX-2.5 audio VAE |
| `spatial_upscaler\` | one `.safetensors` (+ optional `manifest.toml`) | The LTX-2.5 x2 latent spatial upscaler |
| `lora\` | checked for format only, **never applied** | The locked recipe uses no LoRA |

At startup each non-empty slot is checked without loading any weights:

- **LTX slots**: the checkpoint must be complete (its header's data extent equals
  the file size) and, once decoded, have exactly the tensor names, shapes and
  dtypes of the downloaded component. The `transformer\` and `text_encoder\`
  slots read the weight formats below directly (nothing is converted on disk);
  the VAE and upscaler slots take the downloaded component's own dtypes only. A
  file meant for another slot (for example the audio VAE in `video_vae\`), a
  GGUF, a format not in the table, a truncated or still-downloading file, a
  sub-folder or a second file is rejected.
- **Director**: both files must be complete GGUF; `model.gguf` must have the
  default's architecture (`gemma4`: layers, widths, attention heads), tokenizer,
  vocabulary size and a chat template; `mmproj.gguf` must be the same kind of
  vision projector, projecting to the model's width. Then the director must pass
  its real image test (it is shown a red square and must answer "red"). If that
  fails, the director starts on the downloaded default instead, and video is
  unaffected.
- `manifest.toml` is optional provenance and is validated when present (an
  unknown key, another family or another recipe rejects the slot). For the
  director: `family = "gemma4-e2b"`, `base_model`, `model_format = "gguf"`,
  `modalities = ["text", "image"]`, `projector_source`, `quantization`. For LTX
  slots: `base_model`, `recipe_id = "distilled-2.5-two-stage"`, `source`, `notes`.
  A manifest never makes a structurally different file acceptable.

Weight formats read by the `transformer\` and `text_encoder\` slots (detected
from the file header; the slot report names the format):

| Format (as reported) | What the file stores |
|---|---|
| `native BF16/...` | The downloaded component's own dtypes (read as stored) |
| `F16 cast to BF16`, `F32 cast to BF16` | Another float dtype |
| `plain F8_E4M3`, `plain F8_E5M2` | Unscaled FP8 tensors |
| `prequant scaled fp8` | FP8 `X.weight` with a scalar `X.weight_scale` (Lightricks' prequantized convention; `input_scale` is ignored) |
| `comfy float8_e4m3fn`, `comfy float8_e5m2` | ComfyUI FP8 layers (`comfy_quant` + scalar `weight_scale`) |
| `comfy scaled_fp8` | ComfyUI's older `scaled_fp8` marker + `scale_weight` |
| `comfy int8_tensorwise convrot g256` (or without `convrot`) | ComfyUI INT8 layers (`comfy_quant` + `weight_scale`), e.g. the "INT8 ConvRot" community files |

Every format is decoded tensor by tensor, while the model loads, into the
downloaded component's dtypes; the render recipe (FP8 transformer, streamed text
encoder) then runs unchanged. An INT8 text encoder is streamed from disk as INT8
and decoded on the GPU, so each new prompt reads about 14 GB instead of 25 GB. A
file whose format is not in the table is rejected with the format named, for
example `uses an unsupported weight format: ...: ComfyUI quantization format
'nvfp4' is not supported`; other ComfyUI formats (NVFP4, MXFP8, W4A4/W4A8),
per-row FP8 scales and GGUF weights are not read in this release.

A rejected slot keeps the downloaded default for that role; the other slots are
unaffected. Every launch gets bundle ids computed from the files actually used
(role, source, relative path, size and SHA-256 - plus, for a file decoded while it
loads, its format and the decoder version - and the LTX source commit, render
recipe and weight policy, or the llama.cpp build for the director). A replacement
file is hashed once and cached by path, size and modification time, so later
restarts are quick. Each scene records the bundle ids it was made with.

Where to see what happened: `GET /api/state` → `diagnostics.models` (selected
files, every slot with `selected`/`rejected`/`disabled` and the reason, the
director fallback, and the previous launch as `last_known_good`) and
`GET /api/director/status` → `models`. The same report is stored per launch in
`state.sqlite3` (`model_launches`).

**Running without your replacements (files stay in place):** set
`IATDN_DISABLE_OVERRIDES` before starting. `1`, `true` or `all` ignores every
slot; a comma-separated list of slot names ignores just those (for example
`director` or `transformer,text_encoder`); unset, empty, `0` or `false` is the
normal behaviour. An ignored slot is reported `disabled` with the reason
"disabled by IATDN_DISABLE_OVERRIDES" (in `diagnostics.models` and in
`scripts\doctor.ps1`); its files are not read, and the bundle id is exactly the
one of an empty slot. A value naming no slot stops the start with the list of
valid slots. `scripts\start.ps1 -NoOverrides` ignores all of them for one run.

```powershell
$env:IATDN_DISABLE_OVERRIDES = 'director'; pwsh -NoProfile -File scripts\start.ps1
Remove-Item Env:IATDN_DISABLE_OVERRIDES   # back to normal in this console
```

**Rolling back:** stop the app, delete the slot folder (or the whole
`overrides\` folder), start again. To save disk space you can create a hard link
instead of a copy (`New-Item -ItemType HardLink -Path <slot>\model.gguf -Target <file>`,
same drive); deleting the link leaves the original file alone.

## The director prompt and the other prompts

`config\director.system.default.md` is the shipped instruction policy for the CPU
director. Edit it in *Settings* (or edit `.local\config\director.system.md` by hand): the
file holds only YOUR edit, and without it the shipped default is used, so an update's new
default takes effect by itself. (Before this version the app copied the default there on
first use; at the next start a copy that is identical to the default is removed, and a
copy you changed is kept.) Each edit applies to the next director request, not to one
already running. An invalid edit (empty, oversized, control characters or chat-template
tokens) is rejected and the last good revision stays in use. *Restore original* (or
deleting the file) brings back the default. The appearance-description request
(`appearance.request.md`) and the idle prompt (`idle.prompt.md`) work the same way.
Every direction records the fingerprint (SHA-256) of each prompt it used.

The model switches and the prompts are independent: `IATDN_DISABLE_OVERRIDES` (see
*Replacing models*) still only chooses which model files load at start, and your prompt
edits apply to whichever director model runs. The *Director* switch decides per direction
whether any director runs at all; with it off, no director prompt is used.

Every scene starts with one fixed description of its people and setting: the
director writes it once from the scene's opening image, and every video prompt of
the scene begins with it word for word, followed by the action for your direction.
The director describes the people again only when your direction changes their
appearance, clothing or setting (for example "she puts on a coat"). The policy's
"Appearance description mode" and "Write only the action" sections control this; a
copy edited before this change lacks them, so use *Restore original* to take the new default.

## Project documents

| File | Purpose |
|---|---|
| `docs\architecture.html` | Canonical requirements, contracts and rationale |
| `docs\work-packages.json` | Slice order (S00-S15), dependencies and acceptance |
| `docs\dependency-pins.json` | Researched hardware baseline and direct version pins |
| `docs\implementation-readiness.md` | Reviewed implementation decisions and constraints |
| `docs\build-provenance.md` | What was observed on the target Windows machine |
| `components.lock.toml` | Pins and hashes for non-Python components (uv, llama.cpp, LTX source, FFmpeg) and the render recipe |
| `uv.lock` | Exact Python packages and hashes |
| `models.lock.json` | Model revisions, file sizes and SHA-256 |
| `THIRD_PARTY.md` | Third-party components and their licenses |
| `AGENTS.md` | Rules for coding agents working in this repository |

## Known limitations

Measured on the target PC; none of them blocks the release. Details and numbers are in
`docs\build-provenance.md`.

- **The camera is steadier, not locked.** Every direction continues from the frames that
  played just before it (the end of the idle loop), not from one still, so the framing and
  the motion carry across the cut: in the stability test the black-and-white close-up
  stays a close-up (before: the first direction cut to a wider colour shot) and the
  half-body table shot held its framing in the first direction (before: it zoomed in a
  little more with every direction, to a face close-up after five). An action can still
  move the camera: in the same test one later direction ("she smiles") pushed in from the
  half-body shot to a close-up of the face, and the following ones kept that close-up. The
  scene description the director writes can name a framing ("shown from the chest up")
  that differs from the picture, which invites such a push-in. After a zoom idle (see
  below) a direction starts from the still frame alone, as before. A direction that asks
  for a camera move ("the camera pulls back to show the room") now gets that move instead
  of a held frame; the video model does not always render it, and the next direction can
  push in again.
- **Short single actions stretched to 10 s can overshoot.** A seed prompt such as
  "slowly turns his head" has been seen to keep turning until the face is out of view,
  which leaves a weak first frame (A0) for the next direction (R1). Describe a movement
  that ends in a held pose ("turns toward the window, then holds still").
- **Some idle loops are a gentle zoom instead of animation.** When the rendered idle of
  an anchor is near-still or fails validation, a labelled zoom ping-pong of the anchor
  frame is used instead (2 of 8 idles in the release run). This zoom is what makes the
  background drift in such an idle: the edges of the picture change about 4-7 times as
  much as in an animated idle (mean difference 3.9-6.7 vs 0.5-1.3 of 255 between the
  loop's first and last frame; 19 of 96 idles in the stability runs were zooms).
- **Frame 0 is not pixel-identical to the anchor.** LTX reconstructs the conditioning
  frame at about 27-35 dB PSNR against it, so fine detail can shift slightly at the
  start of an action (S05/R1).
- **Every new prompt re-reads the text encoder from disk** (about 22.7 GiB, 12-15 s of
  each render) because 64 GB of RAM cannot keep it resident next to the other weights.
  The idle prompt is cached, so idle loops do not pay this.
- **The first frames of a new clip can start late in the browser.** The first `play()`
  of a video element can take up to about 130 ms; later switches start in about 50-67 ms
  (S09).
- **Identity is steadier, not locked.** Every prompt of a scene starts with the same
  description of the people and the setting, so a person's described age, hair, clothing
  and the background no longer change from direction to direction (before: 4-27
  attribute changes in a chain of five directions; now 0-1). The video model can still
  change a face or skin tone a little from clip to clip, mostly in the first direction.
  The description is written once by the small director and can be wrong (it has called
  a young woman "middle-aged", given her glasses she does not wear, or named a shirt that
  a close-up does not show); the wrong detail then stays for the whole scene. Upload the
  image again to start over. Over a longer scene faces still drift: in a ten-direction
  test both people had become visibly different people after three or four directions.
  Every direction now also sees the picture that opened the scene (or the result of the last
  requested change of look) as an extra reference: it keeps the framing and the setting a
  little steadier in the first directions, but it does not stop the faces drifting
  (`docs\build-provenance.md`, D5c).
- **Clothing and new people are only partly tracked.** A direction that changes clothing
  ("he puts on a red scarf") or brings someone in ("a second person walks in") is carried
  out, and a requested scarf stayed on in the tests, but the small director updates the
  scene's fixed description only part of the time (for clothing about half the time), so
  later prompts may still describe the old look.
- **No visual fact check.** Nothing inspects the rendered frames: the scene memory keeps
  what you asked for and what was rendered, never what is actually visible ("observed
  facts" stay empty). The small CPU director can also misdescribe what is in the frame
  (in 1 of 20 test prompts it called a woman "the man").
- **Director prompt example (fixed after the release run).** Up to S13 the shipped director
  prompt described one concrete person as an example (the test image's "young woman in the
  light grey hooded jacket"), and the small director copied it into other scenes: 6 of 40
  portrait test prompts gave the bearded man a hooded jacket. The prompt now has no concrete
  person example (0 of 40). If you edited the director prompt, your edit keeps the old
  text; *Restore original* in Settings takes the new default.
- **Headless measurements.** The timings above come from headless Edge; a headed
  browser with other tabs and applications open was not measured.

## Future iterations (not in this release)

- An opening from text only, without a starting image.
- Openings in a new setting from an image (an LTX edit LoRA; the Owner is researching it).
- Longer or variable-length action segments.
- Keeping the text encoder resident on machines with more RAM (removes the per-prompt
  re-read).
- **S14**: a native NVFP4 Windows build of the LTX kernels.
- GGUF weights for the LTX slots (together with S14 or later); today they are rejected.
- **S15**: further performance tuning.

## Status

**S00-S13 are complete; version 0.1.0 is the first working release.** S14 (native NVFP4
Windows build) and S15 (further performance tuning) are deferred enhancements and
were not started.

Landed:

- **S00** Repository bootstrap and clone-local environment
- **S01** Pinned dependencies (`uv.lock`, `components.lock.toml`) and verified model assets
- **S02** CPU visual director, opening resolution and editable prompt
- **S03** Resident LTX GPU worker (protocol v1) with Windows CPU-offload support
- **S04** FFmpeg action packaging, exact last-frame anchor and atomic bundle publish
- **S05** Canonical animated idle loops for literal, seeded and action anchors
- **S06** Pure scene coordinator, anchored commits and the real director-to-publish runtime
- **S07** Loopback HTTP API: uploads, directions, state, server-sent events and ranged media, with Host/Origin checks and a per-launch request token
- **S08** Widescreen browser player, starting image and idle loop, direction input, status and history
- **S09** Two-element playback: the next clip preloads underneath; actions always play whole and idles loop until the successor is ready, cutting only at the idle seam
- **S10** Persisted scene memory (SQLite) and restart recovery: the last committed scene and its director context resume after a restart
- **S11** File-drop model replacements, validated at launch, with recorded bundle identity and fallback to the downloaded defaults
- **S12** Media cleanup under a 2 GiB ceiling that never removes current, A0, leased or in-use media; durable playback leases; startup cleanup of interrupted work

- **S13** The Windows release: `update.ps1` and `doctor.ps1`, friendly `start.ps1`
  checks with `-Open`, the startup warm-up of the GPU worker, Ctrl+C / console-close
  shutdown, version 0.1.0, and the real acceptance on the target PC (a literal and a
  seeded session, a prompt edit, a GPU worker crash and a killed app, each recovered).
