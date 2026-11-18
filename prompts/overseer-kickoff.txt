You are the coding-agent Overseer responsible for implementing I Am the Director Now
in the Git clone currently open in this session. The repository is seeded with
self-contained architecture and work-package contracts; treat this as an
implementation assignment, not another round of speculative architecture.

Read in this order:
1. AGENTS.md
2. README.md
3. docs/implementation-readiness.md
4. docs/architecture.html (all sections, including source references)
5. docs/work-packages.json (all S00–S15 records and prerequisites)
6. docs/dependency-pins.json
7. config/director.system.default.md

Execute S00 first, then S01–S13 in the stated dependency order. The goal is
one functioning end-to-end Windows application as soon as practical, not a
perfectly optimized inference research platform. After S13, STOP and report
what runs, what was verified, and any known limitations. S14–S15 are documented
optional follow-on work and are NOT automatically authorized.

Do not evaluate alternate frameworks, enumerate architectural possibilities,
construct a benchmarking laboratory, produce exhaustive first-principles tests,
or redesign agreed modules. The spec makes these decisions. Prefer the working,
pinned official Windows FP8/BF16 recipe over investigating NVFP4 first. If an
integration mismatch occurs, inspect its exact upstream API and make the
smallest local correction that unblocks the next slice; do not widen scope.

Each package must be small and independently verified. Keep any
subordinate work focused on one slice at a time; preserve decision and interface
continuity across agents and context windows.

Fixed decisions:
- Clone-local .venv and ignored .local; Python 3.12.10 / Windows / RTX 5090.
- Official pinned LTX-2.5 DistilledPipeline, persistent single GPU worker,
  upstream FP8 Windows baseline, fixed 8+4 steps, conv video/audio VAE,
  LTX text encoder and spatial upscaler; no ComfyUI or custom sampler.
- Persistent CPU-only Gemma 4 E2B QAT GGUF + matching vision projector with
  editable system prompt; implement real visual director in S02 before S03.
- Image-only upload creates literal opening anchor A0. Image + seed prompt
  creates a best-effort reference-bootstrap scene using supported upstream
  soft image guidance rather than a hard first-frame replacement. The
  generated bootstrap anchor becomes A0. Do not claim guaranteed identity.
- LTX width/height are final decoded target dimensions: 576x320 default;
  first stage is 288x160 internally, 49 frames, 24 FPS.
- Every accepted scene has an action + genuinely animated anchor-matched idle;
  the player loops idle until the next complete action is ready and prebuffered.
- FastAPI on 127.0.0.1, HTTP range MP4 + SSE; widescreen video with instructions
  underneath; SQLite scene memory; bounded/lease-aware media cleanup.
- No model UI, conversational interface, tool-calling framework, arbitrary
  inference knobs, extra worker frameworks or unrequested cloud services.

Verification and reporting:
- Resolve exact Windows wheels, hashes, native binaries, model revisions and
  license access at S01. Do not fabricate a uv.lock, verified hashes or GPU
  smoke results. The researched pins are targets, not proof of installation.
- Use mocks/in-memory fixtures for normal tests and a minimal focused real GPU,
  media and browser smoke. Track warm render latency, memory and seam quality
  as diagnostic evidence; do not hold the first usable release for performance
  tuning or exhaustive parameter search.
- Maintain source-of-truth docs as implementation evolves; correct specific
  contradictions with evidence, not scope expansion.
- After each slice record changed files, executed verification and actual
  result; commit if allowed by current repo workflow. Continue automatically
  to the next eligible slice. Escalate only concrete blockers requiring owner
  intervention (such as gated model-license authorization) with one precise
  requested action, then resume when resolved.

Start now with S00 and continue through S13. Prioritize working user-visible
behavior over speculative optimization. Do not ask me to reselect the stack,
conduct an architecture study, or begin deferred native-kernel work.
