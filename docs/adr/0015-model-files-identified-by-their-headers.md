---
status: accepted
date: 2026-11-18
decision-makers: the project owner
---

# A model file is identified by reading its header

## Context and Problem Statement

A user drops a checkpoint, a quantized variant, a GGUF pair or a LoRA into a folder. File names and folder labels
say little and are often wrong. How does the app decide what a file is and whether it may be used?

## Decision Drivers

* A mismatched or ambiguous file must never activate.
* The user should be able to swap a file and have it work when it is compatible.
* No file is converted or rewritten.

## Considered Options

* Open the file and decide from its header: metadata, tensor names, shapes and dtypes (chosen).
* Trust the file name or a required manifest: a small manifest is accepted only where the header cannot decide.

## Decision Outcome

Chosen: every candidate is opened and classified from its safetensors header (and small layer-config blobs) or its
GGUF header. A fixed table of weight formats says what each stored tensor decodes to; a supported format decodes,
tensor by tensor, to the default component's names, shapes and dtypes inside the pinned loader, so the locked recipe
applies unchanged. The director's model and its vision projector are told apart by GGUF header. A LoRA's kind, base
model and trigger are detected from its header. An image LoRA's role (outpaint) falls back to its file name only when
its header and model card say nothing (`imagegen/detect.py`, `OUTPAINT_NAME`). An unexplained, partial or ambiguous file is shown with its reason
and not used; the last known good selection stays.

Amended by W52 (2026-11-30): the fast-sampling role (a step-distilled LoRA's step count, from its header or its file
name) went with the image family it served; an image LoRA's role is outpaint or none.

Extended by S14 (2026-11-29): NVFP4 files are recognized by format and kept 4-bit (ADR 0016).

### Consequences

* Good: community quantizations of the supported family load without conversion or a second copy.
* Good: Settings > Models can say in plain words what each file is.
* Bad: each supported format is code the app owns and must keep exact against its source.
* Bad: a header cannot prove everything. A LoRA's base model is reported as declared, not verified, because LTX-2.3
  and LTX-2.5 share shapes.

### Confirmation

`tests/unit/test_weight_formats.py`, `tests/unit/test_comfy_int8.py`, `tests/unit/test_nvfp4.py`,
`tests/contract/test_weight_decode_loader.py`.

## More Information

* Authority: `docs/architecture.html` "Drop-in replacement rules", "Supported slots", "Replaceable Gemma 4 E2B
  director model", "LoRAs", "Compute", "Supported slots".
* Code: `models/weight_formats.py`, `models/comfy_int8.py`, `inference/weight_decode.py`, `models/containment.py`
  (GGUF headers), `models/lora.py`, `models/overrides.py`.
* Commits: `fe932af` (S11, 2026-11-18), `a166f44` (decode stage, 2026-11-18), `3b30409` (LoRA headers, 2026-11-19),
  `559d053` (S14, 2026-11-29).
