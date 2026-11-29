---
status: accepted
date: 2026-11-29
decision-makers: the project owner
---

# FP8 stays the default; an NVFP4 transformer is an option kept 4-bit

## Context and Problem Statement

The official native-Windows path casts the BF16 transformer to FP8. A 4-bit NVFP4 transformer needs much less
memory, but upstream's NVFP4 kernels require a Linux-only compiled extension. Should the app support NVFP4, and how?

## Decision Drivers

* The owner: "We don't want to convert anything, but supporting nvfp4 seems wise if we want efficient memory usage to
  be an option"; "I'm ok with sacrificing speed for smaller memory footprint."
* The working FP8 path must not change or depend on this.
* No compiled extension and no new dependency.

## Considered Options

* Read an NVFP4 file as stored, keep it 4-bit in host RAM, expand each layer at use (chosen).
* Port upstream's `nvfp4_cpp` extension to a Windows wheel (the earlier S14 plan; replaced).
* Convert the file to another format, or fuse LoRAs into the 4-bit weights: rejected (nothing is converted; fusing
  re-quantizes and loses most LoRA deltas).

## Decision Outcome

Chosen: the FP8 cast of the official BF16 checkpoint is the default and what a selection without a pick uses. An
NVFP4 transformer file (the official one, offered as an optional download, or a community one) is detected by format,
chosen only through the transformer picker, kept 4-bit in pinned host RAM and expanded per layer with the existing
matmul. On an NVFP4 transformer no LoRA is fused: every LoRA of the bundle is applied at run time. Only the
transformer slot reads the format.

### Consequences

* Good: a smaller memory footprint is available without changing the default or its output.
* Good: no build toolchain is needed to run the app.
* Bad: NVFP4 renders are slower, and run-time LoRAs cost extra memory for their factors.
* Bad: `docs/architecture.html` keeps the earlier plan's four passages, each marked superseded by S14 as built.

### Confirmation

`tests/unit/test_nvfp4.py`, `tests/contract/test_nvfp4_loader.py`; the measured acceptance in
`docs/build-provenance.md` (S14): the FP8 default renders the same frames as before.

## More Information

* Authority: `docs/architecture.html` "Compute", "Installed default: BF16 weights + FP8 cast"; `AGENTS.md`
  "Build-first policy"; `docs/work-packages.json` S14 (its `replaces` field: "the earlier S14 plan (port upstream's nvfp4_cpp extension to a native Windows wheel)").
* Code: `inference/nvfp4.py`, `inference/weight_decode.py`, `models/weight_formats.py`, `models/overrides.py`,
  `inference/ltx_adapter.py`.
* Commits: `3dc4ab1` (FP8 worker, 2026-11-17), `0d11d30` (S14, 2026-11-29).
