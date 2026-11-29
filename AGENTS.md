# AGENTS.md — I Am the Director Now

You are working in a user-selected Git clone. Treat this repository as a small
open-source-first Windows application, not as a platform/framework project.

## Authority and order

1. `docs/architecture.html` — canonical requirements, contracts and rationale.
2. `docs/work-packages.json` — canonical slice dependency/order and acceptance.
3. `docs/dependency-pins.json` — researched versions; runtime verification still required.
4. `docs/implementation-readiness.md` — reviewed implementation constraints.
5. `config/director.system.default.md` — initial director instruction policy.
6. `ARCHITECTURE.md` — the structural map and rules index (follows 1; repaired when they disagree).
7. `docs/adr/` — the decision records: one settled decision each, with its reasons.

If texts appear to conflict, follow the architecture and the dependency graph;
repair the inconsistent source and explain the actual defect rather than
inventing an architectural alternative. A new requirement from the owner can
supersede this baseline explicitly.

## Build-first policy

The engineering decisions in this repository are settled. **Implement the product, do not
research architecture alternatives.** Work in the stated order through S13 to
produce the first working Windows application. S14 (NVFP4 transformer files
kept 4-bit, detected by format) is implemented, on the Owner's request of
2026-11-28, with no compiled port and the FP8 default unchanged. S15 (optional
further performance tuning) is a **deferred enhancement**, not an automatic
next step or a requirement for release.

- No comparative frameworks, runtime bake-offs, exploratory research matrices,
  custom model training, or large test harnesses to find an ideal architecture.
- Implement the documented approach first. When an exact integration is blocked,
  inspect the pinned upstream implementation, make the smallest necessary
  compatibility adaptation, and resume the product path. Do not restart the
  architectural selection process.
- The first real GPU integration is a functional slice, not a research program.
  Run one narrow smoke with actual model assets and hardware; then focus on the
  user-facing movie experience. Re-run expensive checks only after relevant
  inference/model changes.
- Treat quality limitations (imperfect identity persistence, non-invisible
  transitions, generation lag) as measured product limitations, not as a reason
  to invent new subsystems before shipping.
- Keep the working official Windows FP8 path the default; an NVFP4 file is
  an option the Owner picks (S14). Do not block release on NVFP4.
- Stop after S13 with a runnable application and concise evidence. Do not
  autonomously begin S15 without a new owner request.

## Execution rules

- Work one bounded slice at a time, starting with S00. Advance when acceptance
  is evidenced; do not impose unrelated serial approval ceremonies. Complete
  S00–S13 first; keep S15 deferred.
- Favor upstream `ltx-core` / `ltx-pipelines`, llama.cpp, FastAPI, React, FFmpeg,
  SQLite and standard libraries. Own only small integration code.
- No general-purpose plugin framework, message broker, ComfyUI, chat framework,
  custom diffusion, TensorRT conversion, or additional runtime by default.
- Keep all installation/state under clone `.venv` and ignored `.local`. One exception: the
  Hugging Face sign-in token is kept by the Hub library in its own per-user place, never in
  the clone, the database or the logs.
- Do not re-pin major dependencies ad hoc. Check official wheel compatibility
  and record exact hashes on the Windows machine during S01.
- CPU Gemma directs scenes; it never uses GPU. RTX 5090 is reserved for LTX, with one Owner-approved exception:
  the image-edit model may stay resident beside the idle LTX worker for keyframe edits when the measured
  room check passes. Fit, Generate and training take the GPU with the video worker stopped.
- Always separate requested action from observed scene changes.
- Image plus seed prompt is a seeded opening: the normalized upload is the first
  frame and the seed prompt describes the action (it cannot change the setting).
  The opening render's last frame, not the original upload, provides canonical A0.
- Only validated, atomic action+anchor bundles are published.
- Never discard active or leased media; do not leak tokens, weights or uploads.

## Verification discipline

Most tests should be parallelizable isolated mocks/in-memory data. Use focused
real FFmpeg/HTTP/browser/Windows GPU contracts only where they add evidence.
Do not repeat GPU checks of unchanged inference code and weights. Clearly
label untested Windows runtime or gated asset assumptions.

## Workflow

Respect the clone's existing Git policies. Keep changes focused; commit
verified slices where authorized, and never rewrite unrelated history. Avoid
manual owner shell steps except genuine external authorization requirements.
