# AGENTS.md — I Am the Director Now

Rules for any contributor or coding agent working in a clone of this repository. Treat it as a small
open-source Windows application, not as a platform or framework project.

## Authority and order

1. `docs/architecture.html` — the requirements, contracts and rationale (the current state).
2. `docs/adr/` — the settled decisions, one record each, with their reasons.
3. `ARCHITECTURE.md` — the structural map and the rules index.
4. `docs/dependency-pins.json` — researched direct pins; runtime verification is still required.
5. `config/director.system.default.md` — the director's default instruction policy.

When texts conflict, follow the higher source; repair the inconsistent one and explain the actual defect rather
than inventing an architectural alternative. A new requirement from the project owner can supersede this baseline
explicitly; the decision is then recorded in an ADR.

## Policy

The engineering decisions in this repository are settled: implement the product, do not research architecture
alternatives.

- Own only small integration code. Favour the pinned upstream `ltx-core` / `ltx-pipelines`, llama.cpp, FastAPI,
  React, FFmpeg, SQLite and the standard library.
- No general-purpose plugin framework, message broker, ComfyUI, chat framework, custom diffusion, TensorRT
  conversion or additional runtime. No comparative frameworks, runtime bake-offs, exploratory research matrices,
  custom model training or large harnesses to find an ideal architecture.
- One exception to "no custom model training": the Cast trains an actor's identity LoRAs, video and image, with
  pinned upstream trainers ("Actor LoRA training" in `docs/architecture.html`, ADR 0034). Nothing else is trained.
- When an exact integration is blocked, inspect the pinned upstream implementation, make the smallest necessary
  compatibility adaptation, and continue on the product path.
- The official Windows FP8 path is the default. NVFP4 transformer files are an option the user picks, kept 4-bit;
  never block a release on them. Until 1.0.0, no further end-to-end performance tuning; performance work, quality
  and speed, is planned after 1.0.0 in the Performance milestone
  ([ADR 0037](docs/adr/0037-performance-work-is-planned-after-1-0-0.md)).
- The project owner is the only user until the first release. Until then, build no upgrade, migration or retirement
  paths for other installs.
- Do not re-pin major dependencies ad hoc. Exact versions and hashes come from actually downloaded bytes, recorded
  in the locks.
- Treat quality limitations (imperfect identity persistence, visible joins, generation lag) as measured product
  limitations, not as a reason to invent new subsystems.

## Product rules

- Keep all installation and state under the clone's `.venv` and ignored `.local`. One exception: the Hugging Face
  sign-in token is kept by the Hub library in its own per-user place, never in the clone, the database or the logs.
- The CPU director (Gemma) directs scenes and never uses the GPU. The GPU is reserved for the video model, with one
  exception: the image-edit model may stay resident beside the idle video worker for keyframe edits when the
  measured room check passes, except on a small card (below 25.1 GiB), where only one of the two is loaded at a time
  (ADR 0031). Fit, Generate and training take the GPU with the video worker stopped.
- Always separate requested action from observed scene changes.
- Image plus seed prompt is a seeded opening: the normalized upload is the first frame and the seed prompt
  describes the action (it cannot change the setting). The opening render's last frame, not the original upload,
  provides canonical A0.
- Only validated, atomic action+anchor bundles are published.
- Never discard active or leased media; do not leak tokens, weights or uploads.
- All image and video rendering stays local: no cloud or hosted generation API.
- Downloads: a permissive licence (MIT, BSD, Apache-2.0 or similar), or the project owner decides first (never
  copyleft, non-commercial, research-only, unclear or unusual terms without that). Each download is pinned
  (repository, revision, SHA-256 of the bytes), asked for first, checked for free space first and kept in the app's
  own folders. Accepting a gated licence and signing in stay the user's own acts.

## Working practice

- Work one bounded change at a time, with its focused tests. Commit verified work with exact paths staged; never
  rewrite unrelated history.
- Record work in commit messages, and each settled decision in `docs/adr/` (MADR format, like the existing
  records). Keep no build diary or slice log.
- Most tests are isolated, parallelizable mocks or in-memory data. Use focused real FFmpeg, HTTP, browser or
  Windows GPU contracts only where they add evidence, and do not repeat GPU checks of unchanged inference code and
  weights. Label untested Windows runtime or gated-asset assumptions clearly.
- The app handles its own preconditions (sign-in, gated licences, missing models) with a plain explanation and an
  action; avoid manual setup steps beyond a genuine external authorization.
- Respect the clone's existing Git policies.
