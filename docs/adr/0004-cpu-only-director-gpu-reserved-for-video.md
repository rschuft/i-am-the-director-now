---
status: accepted
date: 2026-11-17
decision-makers: the project owner
---

# Direct scenes on the CPU; reserve the GPU for video

## Context and Problem Statement

Each direction needs two models: one that reads the current frame and the user's words and writes a prompt, and one
that renders video. Both want memory. Which device does each use?

## Decision Drivers

* The video model needs the whole RTX 5090 to render at the supported sizes.
* Directing must not delay or destabilize a render.
* The director is a prompt writer, not a conversation system.

## Considered Options

* A small vision-language model on the CPU as a resident private service; the GPU for video only (chosen).
* A general chat framework, tool calling or an agent runtime for directing: excluded in the requirements.

## Decision Outcome

Chosen: the director is Gemma 4 E2B (QAT GGUF with its vision projector) served by a pinned CPU-only llama.cpp child
with zero GPU layers, no offload device, one slot and a bounded thread count. Scene work takes the slot before
background captioning. The GPU belongs to the LTX worker.

One recorded exception (2026-11-23, amended by W18 and W41): the image model (FLUX.2 [klein]) may share the GPU beside
the idle video worker when a measured memory check passes; otherwise it runs strictly before or after video work on
the same lane. Fit, Generate and training take the GPU with the video worker stopped.

Note (2026-11-30, ADR 0031): the exception applies only on a card of at least 25.1 GiB; on a smaller one the two models
are never on the card together, and the memory check reads the card device-wide.

### Consequences

* Good: a direction's CPU work overlaps the previous render; the director never causes a GPU out-of-memory failure.
* Bad: a 2B-class model limits how well shorthand is interpreted; a failed request falls back to the user's literal
  words.
* Bad: the exception needs memory figures measured on the target PC and a hand-over rule on the GPU lane.

### Confirmation

`tests/unit/test_llama_server.py`; `tests/unit/test_early_gpu_work.py`, `tests/unit/test_end_hold.py` (room check).

## More Information

* Authority: `docs/architecture.html` "Component responsibilities and boundaries", "CPU isolation, model context, and
  performance", "Resident inference services and GPU memory custody" (GPU sharing for keyframe edits); `AGENTS.md` "Product rules".
* Code: `steering/llama_server.py` (`build_server_args`: `--device none`, `--n-gpu-layers 0`, `--parallel 1`;
  `CUDA_VISIBLE_DEVICES=-1`; `SlotGate`), `imagegen/still.py` (memory custody), `application/runtime_gpu.py` (`_make_room`).
* Commits: `4dfe5fa` (S02, 2026-11-17); `272ee12` (the image model beside the idle worker, first for the end-frame hold, 2026-11-23).
