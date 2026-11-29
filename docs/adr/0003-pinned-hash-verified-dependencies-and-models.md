---
status: accepted
date: 2026-11-17
decision-makers: the project owner
---

# Pin every dependency and model file, and verify each by hash

## Context and Problem Statement

The app depends on a specific CUDA wheel set, a specific upstream LTX commit, native tools and model files whose
revisions change upstream. How is an installation made repeatable, and how is a downloaded file trusted?

## Decision Drivers

* The same clone must install the same stack on the target PC every time.
* A download is untrusted until its bytes are checked.
* A changed pin must be a deliberate, reviewable change.

## Considered Options

* Exact locks in the repository, with a SHA-256 and size for every fetched file (chosen).
* Version ranges, or "latest" model revisions: excluded ("Do not re-pin major dependencies ad hoc").

## Decision Outcome

Chosen: `uv.lock` (Python, including the CUDA wheel index), `web/package-lock.json`, `components.lock.toml` (upstream
LTX commit, uv, llama.cpp, FFmpeg, recipe) and `models.lock.json` (Hub revision, file, size and SHA-256 per model
file). A file is used only after its size and hash match; a mismatch stops the step and nothing is re-pinned
automatically. An archive is treated as untrusted data: only named members are taken out and each is hashed before anything runs it. One recorded exception (W17): an FFmpeg already on the PC is used when it is the pinned version with the required encoders; its SHA-256 is recorded, and one that differs from the pins is accepted with a warning.

### Consequences

* Good: a model or tool that changed upstream cannot enter silently.
* Good: the bundle id of a model selection is derived from verified content, so records name what rendered.
* Bad: every upstream update is a manual pin change with its own verification.

### Confirmation

`tests/unit/test_components_lock.py`; the doctor's checks (`src/i_am_the_director_now/doctor.py`).

## More Information

* Authority: `docs/architecture.html` "Resolved Windows dependency set", "Exact primary pins", "Bootstrap contract",
  slice S01; `AGENTS.md` "Execution rules"; `docs/dependency-pins.json`.
* Code: `models/manifest.py`, `models/downloader.py`, `models/resolver.py`, `media/ffmpeg_setup.py`.
* Commits: `0426ad6` (S01b, 2026-11-17); `7d647ff` (W17, FFmpeg setup, 2026-11-27).
