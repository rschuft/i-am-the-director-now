---
status: accepted
date: 2026-12-03
decision-makers: the project owner
---

# A GGUF video transformer is decoded while it loads into the default file's tensors

## Context and Problem Statement

Community quantizations of LTX-2.5's transformer are published as GGUF files (for example unsloth/LTX-2.5-GGUF): the
same tensors as the official file, stored in ggml's block types (Q2_K to Q8_0) beside BF16 and F32 tensors, under the
names without ComfyUI's `model.diffusion_model.` prefix. The pinned ltx-core loader reads safetensors only. May a user
place such a file in the overlay, and how does the app read it without converting it or changing the render path?

## Decision Drivers

* Model files are used as they are; nothing is converted, and nothing is downloaded the user did not ask for.
* Memory, render speed, the FP8 cast and LoRAs stay as they are with the default file.
* A file is what its header says (ADR 0015): key/value metadata never builds or chooses anything.
* A request with any other pick stays byte for byte today's.
* Own only small integration code beside the pinned upstream.

## Considered Options

* Decode the GGUF while the model loads into the default file's names, shapes and dtypes, reading it through
  ltx-core's own checkpoint reader (chosen).
* Keep the blocks quantized in memory and expand each layer while it runs, as NVFP4 is (ADR 0016).
* Offer a GGUF download or make one the default.

## Decision Outcome

Chosen, by the project owner on 2026-12-03: a GGUF is a file the user places in the video model's overlay
(`overrides\video\ltx-2.5\transformer\`), in the transformer slot only. It is decoded while the model loads into the
default file's names, shapes and dtypes, so memory, render speed and LoRAs are as with the default; the defaults do not
change and the app offers no GGUF download.

* **Recognised by its header.** `models/overrides.py` `validate_gguf_file` reads the GGUF header
  (`models/formats.py` `read_gguf_header`: complete, aligned, known types) and plans it with
  `models/gguf_checkpoint.py` `detect`: each tensor's name (the default's prefix added when every default name has it
  and no GGUF name does; no other renaming), and its shape (ggml's dims reversed) must match the default
  transformer's exactly, the whole set with nothing missing or extra. A block type becomes a `gguf` decode
  (`models/weight_formats.py` `TensorDecode`) to the default's dtype, a float type another than the default's a `cast`,
  the same float type is read as stored. A type the app cannot decode (`models/gguf_blocks.py`, ADR 0015's table) is
  refused by name. The file's key/value metadata is never read.
* **Read by the pinned loader.** The worker serves a picked GGUF to ltx-core's checkpoint reader by replacing its
  module-level `_read_header` (`inference/weight_decode.py` `install_gguf_sources`, `_read_gguf_header`): the GGUF is
  answered as a safetensors header in the default's names, each block tensor as `U8` of its byte count at its own
  offset, each float tensor in its own dtype, and `__metadata__` (the configuration and the version) borrowed from the
  default file. Every other file gets upstream's own answer. The decode stage then expands the blocks
  (`inference/gguf_decode.py` `decode_bytes`) before the recipe's FP8 cast, as for every other decoded format. The
  pipeline's version probe (`detect_model_version`) reads the same borrowed metadata through the metadata shim
  (`inference/ltx_adapter.py` `PositionalSafeOpen`), which serves nothing else under the GGUF's name.
* **Guarded.** The replacement is written for ltx-core 1.6.2's `loader/checkpoint.py` as pinned (its SHA-256 in
  `models/gguf_checkpoint.py` `CHECKPOINT_SOURCE_SHA256`). Another version or other bytes make `loader_refusal` refuse
  every GGUF in the overlay with the reason, and `install_gguf_sources` raise, so a re-pin keeps the default loading and
  makes someone re-review the shim.
* **Shown in plain words.** Settings > Models names a GGUF's types ("GGUF (Q4_K and F32), expanded at load"; in the
  Model file dropdown "GGUF Q2_K to Q8_0") and says its configuration and version are the default's
  (`overrides.py` `METADATA_NOTE`, shown by `application/models_in_use.py`). Its bundle id carries its format and the decoder version, as for any decoded file.

### Consequences

* Good: a smaller download of the same transformer is usable as it is, through the unchanged recipe.
* Good: a file whose tensors do not map onto the default's exactly is refused before anything loads.
* Bad: the RAM and card memory are those of the default (the blocks are expanded at load), so a GGUF saves disk and
  download, not memory.
* Bad: the app owns a replacement of one upstream function; the guard makes a re-pin visible, not free.
* Neutral: image-model GGUF and text-encoder GGUF are not read (another decision).

### Confirmation

`tests/contract/test_gguf_transformer_loader.py` (through the real pinned loader: equal to the default checkpoint
holding the decoded values, through the FP8 cast and the RAM-streamed build; the borrowed configuration; the guard),
`tests/unit/test_gguf_overlay.py` (selection, picks, refusals, the words), `tests/unit/test_models_in_use_api.py::test_a_gguf_transformer_shows_its_types_and_whose_configuration_it_uses`, `tests/contract/test_browser_models_gguf.py`, `tests/unit/test_gguf_decode.py`,
`tests/unit/test_gguf_blocks.py`, and one real opening and continuation on the GPU with a community GGUF.

## More Information

* Authority: `docs/architecture.html` "Supported slots", "Drop-in replacement rules"; ADR 0015 (headers), ADR 0016
  (NVFP4 kept 4-bit, the option not chosen here).
* Code: `models/gguf_checkpoint.py`, `models/overrides.py` `validate_gguf_file`, `models/containment.py`
  `video_family_of`, `models/weight_formats.py`, `inference/weight_decode.py`, `inference/gguf_decode.py`,
  `inference/ltx_adapter.py` `gguf_metadata_sources`.
