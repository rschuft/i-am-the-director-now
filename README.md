# I Am the Director Now

A local, continuously steerable video director for Windows. An image and an
optional seed prompt establish an opening scene; short follow-up directions
steer new action segments separated by animated idle loops. A small CPU visual
director (Gemma 4 E2B QAT) interprets scene intent while official LTX-2.5
renders synchronized video/audio on the RTX 5090.

## Status

**Specification seed only.** The repository is not yet an installed or runnable
application. The coding agent will implement and verify the project following
S00–S13. S14–S15 are deferred optimization tasks. Do not treat the researched dependency pins as a resolved wheel lock.

## Implementation policy

This seed is an execution contract, not an invitation to redesign the application.
Implement S00–S13 with the specified upstream stack; use focused tests to establish
correctness, not open-ended experiments to discover a theoretically perfect
architecture. Do not start S14–S15 without a new owner request.

## Read first

- `docs/architecture.html` — standalone, authoritative product and technical spec
- `docs/work-packages.json` — machine-readable dependency-ordered implementation
- `docs/dependency-pins.json` — researched Windows hardware and version baseline
- `docs/implementation-readiness.md` — final corrections and evidence boundaries
- `AGENTS.md` — agent working rules
- `prompts/overseer-kickoff.md` — single prompt to launch implementation
- `config/director.system.default.md` — editable base for the CPU visual director

## Seeding a Git clone

Expand the ZIP **at the root of your selected Git clone**, preserving these paths
(no wrapping `i-am-the-director-now/` folder is included). Review conflicting existing
files before overwriting them. Then open the clone in your coding-agent
Overseer and paste `prompts/overseer-kickoff.md`.

At S00 the agent will create `scripts/bootstrap.ps1`, `scripts/start.ps1`,
`pyproject.toml`, `.venv/`, and the necessary application skeleton. At S01 it
resolves exact Windows dependencies, generates `uv.lock` and downloads only
authorized and required model files. The user may need to authorize access to
gated model weights; secrets never belong in Git.

## Runtime layout after implementation

- `<clone>/.venv/` — isolated CPython 3.12 environment
- `<clone>/.local/` — models, tool binaries, caches, user settings and ephemeral media
- `<clone>/.local/config/director.system.md` — editable system prompt based on tracked default
- `<clone>/.local/models/overrides/director/` — optional compatible Gemma QAT GGUF and projector

Nothing in `.venv/` or `.local/` is committed. The web application binds to
`127.0.0.1` only. This ZIP contains no model weights and no native binaries.
