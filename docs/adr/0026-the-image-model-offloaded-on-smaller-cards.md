---
status: accepted
date: 2026-11-30
decision-makers: the project owner
---

# The image model loads offloaded on a card too small for it whole

## Context and Problem Statement

FLUX.2 [klein] 4B, the image model of end-picture edits, Generate and Fit, needs about 22.2 GiB of free video memory
to load whole (its measured load peak of 20.7 GiB plus the 1.5 GiB headroom). On a smaller card an end-picture edit was
refused in plain words (W48b2, `still.CARD_TOO_SMALL`), and Generate and Fit ran out of memory. The project owner
(2026-11-30): "allow for slower processing on small cards". How does the image model run on a card too small for it
whole, and what do the room checks, the residency and the texts then say?

## Decision Drivers

* Correctness outranks render time; the 6 GiB free-RAM floor and the VRAM headroom stay hard gates.
* Model files are used as they are: no quantization, no conversion.
* The 32 GB path stays as it is: the same requests, the same pictures, the same residency.
* The W18 rule ("just wait if it doesn't have room and run sequentially"): when an edit does not fit beside the video
  worker, the worker goes first.
* No new process and no change to the video worker's protocol.

## Considered Options

* diffusers' standard model CPU offload (`enable_model_cpu_offload`): the text encoder, the transformer and the VAE
  kept in host RAM and placed on the GPU one at a time (chosen).
* Quantizing klein's weights to fit: excluded by the rule that model files are used as they are.
* Sequential (per-layer) offload or group offload: a lower peak but slower still; not needed for the cards in
  question, and the project owner asked for no speed tuning beyond choosing the mode.
* Keep refusing: the project owner decided otherwise.

## Decision Outcome

Chosen: model CPU offload, chosen from the measured peaks by the image child's own fit check
(`imagegen/still.py` `device_mode`, used by `imagegen/driver.py` `serve` and `render`).

* **Whole** where klein fits whole now (beside the worker, or alone after the W18 stop): unchanged.
* **Offloaded** on a card whose whole memory is below the whole load's need (`still.small_card`): when the offload
  peak (`KLEIN_OFFLOAD_PEAK_GIB`, 10.4 GiB) plus the headroom fits now, beside the idle video worker if there is room.
  When the card's memory is short now, the edit is refused in plain words ("close other programs that use the
  graphics card") and the worker keeps serving: the idle worker streams its weights from host RAM and holds about 0
  VRAM (measured under a 12 GiB cap: 10.45 GiB free beside it and with it stopped), so stopping it cannot make room on
  the card (amended by W51b, 2026-11-30, the project owner's decision; W51 stopped it first). When only the host RAM is
  short, the W18 rule stops the worker (its RAM is what frees), then the edit loads offloaded; when both are short, it
  is refused without stopping the worker (`StillUnavailable.worker_stop_helps`). A larger card never offloads an
  edit: there the W18 stop and a whole load stay the rule.
* **Too small even offloaded**: a card below the offload peak plus the headroom (11.9 GiB) gets the plain refusal, as
  before, with the new figure; the worker keeps serving.
* **Host RAM**: an offloaded load holds klein's weights in host RAM, so the child's fit check also needs the floor plus
  `KLEIN_OFFLOAD_HOST_GIB` (17.9 GiB) plus the LoRAs' fusing term available; short, it answers no fit with the
  computer's memory named, and the W18 rule stops the worker (whose RAM it frees).
* **Resident offloaded** means klein's weights stay in host RAM between edits (the GPU holds only the child's CUDA
  context, 0.03 GiB of torch memory). The GPU hand-off (`application/runtime_gpu.py` `GpuOwner.make_room`) releases an
  offloaded klein before any video worker starts (that RAM is the worker's) and keeps it beside a running worker when
  the render's room check passes; every other release is as before.
* **Generate and Fit** hold the whole GPU: whole when it fits, else offloaded; the host RAM short is a plain failure.
  The measurement-only VRAM cap reaches them too (`vram_cap_gib` in their job only when it is set).
* **Qwen-Image-Edit** (a user-installed Fit model) loads as before: it already loads its parts one phase at a time and
  its FP8 transformer alone is about 20 GiB, so the model CPU offload would not lower its peak. Untested on the GPU (no
  Qwen model is installed on the measuring PC).
* LoRAs are fused into the CPU-held transformer one weight at a time on the GPU, so the fused weights, and the pictures,
  are the whole load's bit for bit.
* While a picture is made offloaded, its status line says so in plain words ("Making the picture (this card is small,
  so it takes longer)"; the keyframe edit and the storyboard's end picture likewise).

### Measurements (RTX 5090, 32 GB; smaller cards under the measurement-only cap, `IATDN_GPU_WORKER_VRAM_CAP_GIB`)

The offload figures (run m1, the product's `KleinStills` over the real `serve` child, a 1344x784 edit with the user's
0.34 GiB klein LoRA, nothing else on the card, nvidia-smi and host RAM sampled every 0.1 s, offloaded twice and whole
twice): the card's use rose by 10.36 GiB over an offloaded load and edit (torch reserved 9.74 GiB; whole 19.83, torch
19.22), and available host RAM fell by 16.97-17.12 GiB (whole 2.48-2.58). Offloaded and whole gave the same PNG bytes.

The product at 768x448 (an opening, an end-picture edit of its last frame, a continuation; then one Generate and one
Fit with outpaint), the same picks and seeds as W48b2:

| Card (capped) | Opening | End-picture edit | Continuation | Generate | Fit | Card peak | Torch peak | Min. free RAM |
|---|---|---|---|---|---|---|---|---|
| 32 GB | 84-89 s | whole beside the worker, 22.5-23.4 s (load 19 s, edit 2.1 s); the worker kept | 19.5-20.8 s | whole, 23.9 s | whole, 12.4 s | 26.3 GiB | worker 8.6 GiB alloc; klein 19.2 reserved | 15.3 GiB |
| 16 GiB | 85-99 s | offloaded, 31.8-34.2 s (load 18-19.5 s, edit 6.0-6.6 s); fitted beside the worker on the card (14.45 GiB free) but not in host RAM (18.9 GiB available, 24.6 needed), so the worker stopped first | 90-95 s (the worker loads again) | offloaded, 33.5 s | offloaded, 21.0 s | 12.35 GiB | worker 8.6 alloc; klein 9.7 reserved | 17.5 GiB |
| 12 GiB | 87-92 s | W51b: refused in 2.0 s, the worker kept serving (10.45 GiB free, the desktop 1.06 GiB and the child's context in use, 11.9 needed); W51 had stopped the worker first and found the same 10.45 GiB | 19.4 s (warm; W51: 90-91 s, the worker loaded again) | offloaded, 33.6 s | ran out of memory, refused in plain words | 10.92 GiB | worker 8.6 alloc; Generate 8.4 reserved | 17.5 GiB |

The videos were the same bit for bit at every cap; the 32 GB requests were byte for byte those of the previous commit
(42be96b) apart from the scratch root's paths, and its end picture the same PNG bytes. The offloaded edit, Generate and
Fit gave the same PNG bytes as the whole loads.

### Consequences

* Good: end pictures, Generate and Fit work on a 16 GB card, the same pictures, 2-3 times slower per picture.
* Good: the 32 GB path is unchanged: requests, pictures and residency.
* Bad: on a 64 GB PC an offloaded edit never fits beside the resident video worker in host RAM (it needs 24.6 GiB
  available, about 15-19 GiB are), so each edit on a small card stops the worker and the next segment loads it again
  (about 70 s more).
* Bad: a 12 GB card is large enough by its size (12.0 >= 11.9 GiB) but not with the desktop's own use, so the edit
  is refused (the worker keeps serving, W51b); Fit runs out of memory there (said in plain words).
* Bad: a capped card is not a slower card: the timings above come from the RTX 5090's speed and its PCIe bandwidth.

### Confirmation

`tests/unit/test_small_cards.py` (the mode per card and free memory, the host RAM side, residency at the hand-off, the
W18 sequences, Generate and Fit, the texts); `tests/unit/test_vram_cap.py::test_the_image_model_checks_and_caps_against_the_capped_card`;
`tests/unit/test_keyframes.py::test_the_worker_is_stopped_for_an_edit_only_when_the_edit_then_fits`;
`tests/unit/test_small_cards.py::test_only_a_refusal_a_worker_stop_can_fix_asks_for_it` (W51b).

## More Information

`docs/architecture.html` "Keyframe directions" and "Licence, fixtures and smaller cards"; README "Smaller cards";
ADR 0023 (the GPU hand-off), ADR 0021 (keyframe directions).

The stills port gained `offloaded` and `small_card` (`application/runtime_ports.py`); a test fake of it derives from
`StillsCannot`, as the browser rig's `FakeEditor` (`tests/contract/test_browser_keyframes.py`) now does, and
`tests/unit/test_ports.py` checks such fakes also in rigs loaded by file path (it reads their methods' source).

W51b re-measured on the RTX 5090: under a 12 GiB cap the edit was refused in 2.0 s with the worker still serving and the
continuation took 19.4 s (warm); under a 16 GiB cap the edit was again made offloaded after the W18 stop for host RAM
(30.7 s; 14.45 GiB free on the card, 18.7 GiB RAM available, 24.6 needed), the same PNG bytes.
