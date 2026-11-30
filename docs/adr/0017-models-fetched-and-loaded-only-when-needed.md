---
status: accepted
date: 2026-11-27
decision-makers: the project owner
---

# Models are downloaded and loaded only when an operation needs them, after asking

## Context and Problem Statement

The app uses several large models, some gated behind a licence. Setup instructions are often skipped, and loading a
model that is not needed yet takes memory another model may need first. When are models fetched and loaded?

## Decision Drivers

* The owner: "We don't need it in the setup instructions ... if the app just supports the condition."
* The owner: "The warmups aren't efficient": the first step is often Fit or Generate, which needs the image model.
* A download must be asked for, verified, and must not leave a half-installed model.

## Considered Options

* Ask, download, verify and continue at the moment an operation needs a model; start the video worker with the first
  job that needs it (chosen).
* Start the GPU worker at launch and warm it (S13), or warm every worker generation after it is ready (W1): removed.
* Require every model at setup: kept only as an option (`bootstrap.ps1 -Models`).

## Decision Outcome

Chosen: an operation that needs a model that is not installed asks first; on Yes the app checks the Hugging Face
sign-in and licence acceptance for gated repositories, downloads into a staging folder, verifies size and SHA-256,
installs, and then runs what was waiting; on No the operation does not run and says so. The launch starts the CPU
director and builds the GPU client; it starts no GPU worker and loads no video model. The first video job starts the
worker and the page says the model is loading. The image model is released when video work needs its room.

### Consequences

* Good: a fresh clone starts without any model and becomes usable step by step.
* Good: the first image job has the GPU and host RAM to itself.
* Bad: the first render of a run is slow (it loads the model inside the render).
* Bad: every operation needs a gate that knows which models it requires.

### Confirmation

`tests/unit/test_model_downloads.py`, `tests/unit/test_startup_launch.py`, `tests/unit/test_director_download.py`,
`tests/contract/test_browser_model_downloads.py`.

## More Information

* Authority: `docs/architecture.html` "Every operation downloads the models it needs, after asking (W16)", "The Hugging Face sign-in and the licenses in the app; a launch without the video model (W16c)", "The app handles its own preconditions: the director, the training environment, FFmpeg (W17)", "No video
  model ahead of need (W18)", "Resident inference services and GPU memory custody".
* Code: `models/downloads.py`, `models/hub_account.py`, `application/runtime_downloads.py`, `inference/client.py`
  (`_worker_for`), `application/runtime_startup.py`, `application/runtime_gpu.py` (`_make_room`).
* Commits: `fa01b69` (W16, 2026-11-27), `d8b5d76` (W16c), `7d647ff` (W17), `b8eddee` (W18).
