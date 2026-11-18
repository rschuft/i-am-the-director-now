# I Am the Director Now

A local, continuously steerable video director for Windows. An uploaded image is
the opening scene; an optional seed prompt describes the action it opens with
(it cannot move the scene to a different place or change its look; the pinned
model always starts from the image as uploaded). Short follow-up directions
steer new action segments separated by animated idle loops. A small CPU visual
director (Gemma 4 E2B QAT, via llama.cpp) interprets scene intent, while the
official LTX-2.5 pipeline renders synchronized video and audio on the GPU.
Everything runs on your machine; the web server listens on `127.0.0.1` only.

> **Work in progress.** The inference, direction and media building blocks are
> in place, but the user-facing app is not: `scripts\start.ps1` currently serves
> a placeholder page and a health endpoint. The player and instruction UI arrive
> with the remaining slices (through S13). See [Status](#status).

## Requirements

| | |
|---|---|
| OS | Windows 11 x64, PowerShell 7 (`pwsh`), Git on `PATH`, internet access for setup |
| GPU | NVIDIA RTX 5090-class with 32 GB VRAM and a current driver (CUDA 13.2 ships in the PyTorch wheels; no CUDA toolkit needed) |
| RAM | ~64 GB (LTX keeps about 27 GiB of weights page-locked in host memory and streams the text encoder from disk on every render) |
| Python | 64-bit CPython 3.12 reachable as `py -3.12`, e.g. via the Python install manager (`py install 3.12`); 3.12.10 is the verified version |
| FFmpeg | 8.0.1 full build (gyan.dev) with `ffmpeg.exe` and `ffprobe.exe`, including the `libx264` and `aac` encoders |
| Node.js | 24, only to build the `web\` frontend (not served yet) |
| Disk | ~80 GB free in the clone's drive (model files ~75 GB, `.venv` ~3.5 GB) |

## Setup

All commands run from the clone root in PowerShell 7.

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
6. locates FFmpeg and records it in `.local\config\ffmpeg.json`.

Switches:

| Switch | Effect |
|---|---|
| `-Dev` | Also install the dev group (pytest, httpx). Without it, a sync removes them, so pass `-Dev` on every run if you want to run tests. |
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

## Starting

```powershell
pwsh -NoProfile -File scripts\start.ps1            # http://127.0.0.1:8765/
pwsh -NoProfile -File scripts\start.ps1 -Port 9000
```

`start.ps1` runs the app with the clone's `.venv` in isolated mode, never installs
anything, and binds to `127.0.0.1` only. Stop it with Ctrl+C. Today it serves a
placeholder page at `/` and `GET /api/health`
(`{"status": "ok", "version": ...}`); it does not yet render or play scenes.

## Running tests

```powershell
.venv\Scripts\python.exe -I -m pytest -q
```

The default run uses mocks, in-memory data and short real FFmpeg/process
contracts; it needs the `-Dev` bootstrap but no models or GPU (the FFmpeg
contracts skip themselves if bootstrap has not recorded FFmpeg).
Two opt-in markers exercise real hardware and models; they are deselected by
default:

```powershell
# Real RTX 5090 / CUDA contracts; with the models downloaded this starts the GPU worker and renders
.venv\Scripts\python.exe -I -m pytest -m windows_gpu tests\windows_gpu

# Real CPU llama-server with the Gemma director bundle
.venv\Scripts\python.exe -I -m pytest -m director_live tests\contract\test_director_live.py
```

## Where things live

Nothing below is committed; `.venv\` and `.local\` are Git-ignored.

| Path | Contents |
|---|---|
| `.venv\` | CPython 3.12 environment synced from `uv.lock` |
| `.local\tools\` | Pinned `uv` and llama.cpp binaries |
| `.local\upstream\LTX-2\` | Read-only pinned LTX-2 source checkout |
| `.local\models\downloaded\<bundle>\` | Verified model files |
| `.local\models\bundles.json` | Read-only list of the bundles verified on this machine |
| `.local\models\overrides\` | Reserved for replacement models (file-drop support arrives in S11) |
| `.local\config\ffmpeg.json` | FFmpeg location and hashes recorded by bootstrap |
| `.local\config\director.system.md` | Your editable director prompt (see below) |
| `.local\cache\` | uv, Hugging Face and other download caches |
| `.local\media\` | Generated media: `staging\`, `published\`, `uploads\` |
| `.local\data\`, `.local\logs\` | Application data and logs |

## The director prompt

`config\director.system.default.md` is the shipped instruction policy for the CPU
director. The first time the director runs it copies the default to
`.local\config\director.system.md`, and that copy is the active prompt. Edit it
to change how scenes are directed; each edit applies to the next director
request, not to one already running. An invalid edit (empty, oversized, control
characters or chat-template tokens) is rejected and the last good revision stays
in use. Delete the file to restore the default.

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

## Status

Landed:

- **S00** Repository bootstrap and clone-local environment
- **S01** Pinned dependencies (`uv.lock`, `components.lock.toml`) and verified model assets
- **S02** CPU visual director, opening resolution and editable prompt
- **S03** Resident LTX GPU worker (protocol v1) with Windows CPU-offload support
- **S04** FFmpeg action packaging, exact last-frame anchor and atomic bundle publish
- **S05** Canonical animated idle loops for literal, seeded and action anchors
- **S06** Pure scene coordinator, anchored commits and the real director-to-publish runtime

In progress: S07-S13 (API, player UI, persistence, cleanup and the Windows
release). S14 (native NVFP4 Windows build) and S15
(further performance tuning) are deferred enhancements, not part of the first
release.
