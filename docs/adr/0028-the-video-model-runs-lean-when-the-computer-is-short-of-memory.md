---
status: accepted
date: 2026-11-30
decision-makers: the project owner
---

# The video model runs lean when the computer is short of memory, and releases parts before it is stopped

## Context and Problem Statement

The video worker keeps 26.60 GiB page-locked in host RAM once its first render filled it (the FP8 transformer 18.12, the
embeddings processor 5.91, the video encoder 0.59, the spatial upscaler 0.92, the video and audio decoders 1.06; ADR
0027). The check before a fill (ADR 0027) needed 38.5 GiB available for a cold FP8 worker, the 6 GiB floor included,
which refuses many 48 GB PCs. Beside the image model the same weights forced a stop: when klein needs host RAM the app
stopped the video worker (the W18 rule, ADR 0026), and the next segment paid a cold reload (73 s instead of about 28 s).

Only the transformer is used at every step of every render. The other parts are used briefly: the embeddings processor
only while a new prompt is encoded, the video encoder while the pictures that guide a render are encoded, the upscaler
and the decoders once per render. The project owner asked (2026-11-30): "Can you selectively unload if total RAM size is
too small or available RAM is low?" and decided: the worker keeps those parts page-locked (today's behaviour, the
fastest) only when the computer has room; otherwise it runs lean, and they are read again when used; large PCs keep
today's behaviour and speed.

## Decision Drivers

* The output is the same video, byte for byte, in both ways.
* A render request is byte for byte the earlier one (the worker's protocol rule); a full worker's start is unchanged.
* Upstream code is used through its own extension points; no upstream patch, no converted file.
* The owner's PC (61.6 GiB) keeps today's speed in normal use.
* The 6 GiB floor stays a hard gate; a plain refusal only below what even the lean way needs.

## Considered Options

* **Retention chosen per worker start through upstream's placement policy, plus a release message** (chosen).
* **Stop and restart the worker lean when memory runs short**: the same lean weights, but a cold reload (about 44 s) at
  every hand-over, which is what the release avoids.
* **A per-request flag**: the choice would travel with each render, but a request with the option off must stay the
  earlier request byte for byte, and the parts are retained across requests anyway: the choice belongs to the worker.
* **Streaming the transformer from disk** (upstream `OffloadMode.DISK`): it would save the 18 GiB that dominate, at a
  cost on every diffusion step; a separate question, not part of this decision.

## Decision Outcome

Chosen: the worker's retention is a choice made per worker start, from the computer's memory, with upstream's
`PlacementPolicy`; a running worker can turn lean between jobs.

* **Is it worth it?** Upstream `StateLoader.load_unit` fills a unit whose placement is "no retention" straight from its
  checkpoint onto the GPU (ltx-core `loader/state_loader.py:149-153`) and keeps nothing in host RAM; every block but
  the transformer is a `SimpleBuilder` built per call, which resolves the registry's policy at each build
  (`SimpleBuilder.resolved_placement_policy`). So not retaining those parts frees their 8.49 GiB between uses and re-reads them per
  use: measured retained_pinned 18.11 GiB lean against 26.60 full (FP8), 11.51 against 20.00 (NVFP4).
* **The worker** (`inference/ltx_adapter.py`): `RetainOnlyCheckpoint` keeps only the units read from the transformer's
  file alone (lean, `recipe.RETENTION_LEAN`); `RetainAllButCheckpoint` stays the full policy. The client sets
  `IATDN_GPU_WORKER_LEAN=1` in a lean worker's environment (`recipe.LEAN_ENV`; absent for a full start, whose
  environment and requests are what they always were). The protocol's `release_parts` message (between requests only)
  makes a full worker lean: it switches the registry's policy and drops every retained state the lean policy would not
  keep (`release_optional_parts`), and answers `parts_released` with the bytes dropped and still retained.
* **The choice** (`host_memory.video_retention`, in `GpuOwner.check_video_memory` before a fill): full when the
  computer's RAM is at least the app's whole budget (`RAM_RECOMMENDED_GIB`, 52.1 GiB) and the full need fits the memory
  available now (38.7 GiB RAM and 48.7 GiB commit with FP8, the floor included); otherwise lean, whose need is then
  checked (30.1 GiB RAM and 39.0 commit with FP8, 23.5 and 34.8 with NVFP4); refused in plain words only below that.
  The renderer is told (`use_retention`) before anything fills; the check's record (`host_memory`, with `retention`)
  and every render's record (`retention`) say which way the worker ran.
* **The release before a stop** (`GpuOwner.release_parts`, in the keyframe edit's W18 rule): when the image model's
  load is short of host RAM (`StillUnavailable.host_short_gib`) by no more than a full, loaded worker's parts give back
  (`host_memory.VIDEO_PARTS_GIB`, 8.49 GiB), the worker releases them and keeps serving, lean until it is restarted; the
  edit is then made. Otherwise, when the load is still short after the release, or when the release fails, the worker
  stops as before. A shortage of card memory keeps W51b's rule (no stop on a small card).
* **The doctor**: OK from 52.1 GiB; between `RAM_LEAN_GIB` (43.6 GiB: the app's peak with the worker lean beside
  Windows, plus the floor) and that, a warning that the video model runs the slower lean way, with what it costs; below,
  the earlier warning with the lean figures. (ADR 0030 replaced how `RAM_LEAN_GIB` is computed: 46.0 GiB.)

### Measured (RTX 5090, 61.6 GiB RAM; official files, `IATDN_DISABLE_OVERRIDES=1`, no picks; 768x448, 5 s)

An opening, a continuation with new words, a second with new words and a third with the same words, in each way; lean
forced only through an injected memory reading (a 32 GiB total) or the worker's own switch, never by filling the PC.

| | Full (full1, full2) | Lean (lean1, lean2) | Release (release1, 12 GiB card cap) |
|---|---|---|---|
| Video streams | opening `fb0dbe56...`, continuation `5b1d0ba2...` (= W56 new2), second `0e3c788b...`, third `26981ab3...` | the same four | the same four |
| retained_pinned after each render | 26.60 GiB | 18.11 GiB | 26.60, then 18.11 after the release |
| Worker peak working set | 31.14-31.16 GiB | 22.62-22.63 GiB | 31.15 GiB |
| Available RAM fell / commit rose (worker alone) | 29.39-31.92 / 40.05-41.94 GiB | 23.25-23.40 / 32.00-32.23 GiB | (klein beside it) |
| Continuation with new words (worker total) | 26.04, 28.42 s | 31.69, 31.92 s | 32.98 s (after the edit, lean) |
| Second with new words | 25.19, 26.91 s | 31.22, 31.12 s | |
| Third with the same words | 11.86, 12.03 s | 12.56, 12.50 s | 12.77 s |
| The edit | | | short 6.81 GiB, released 8.49 GiB in 1.0 s, made in 25.2 s; the worker kept (same process) |

NVFP4 lean (nvfp4lean1): the same videos as W55's full run (`8deae7ec...`, `06eb9074...`), retained_pinned 11.51 GiB,
available RAM fell 16.74 GiB, commit rose 28.09 GiB. A first lean run started by the worker's own switch (leancall1)
gave the same videos and cost 8.4 s per new prompt while Windows' Disk Cleanup ran.

### Consequences

* Good: a 48 GB PC loads the FP8 video model (the lean way needs 30.1 GiB available) where it was refused at 38.5.
* Good: beside the image model the worker gives back 8.49 GiB and keeps serving; the next segment needs no cold
  reload (33 s with new words, against 73 s after a stop).
* Good: the same video, bit for bit, either way; full PCs are unchanged.
* Bad: lean costs about 0.5-0.7 s per segment (the encoder, upscaler and decoders read again) and 3.5-6 s per segment
  with new words (the embeddings processor too), more with a cold file cache.
* Bad: a worker turned lean by a release stays lean until it restarts (a stop, a switch or a crash), even when the
  memory comes back.
* Neutral: the table's FP8 figures grew with these runs (31.92 / 41.94 GiB measured; checked need 38.7 / 48.7).

### Confirmation

`tests/unit/test_memory_budget.py` (the choice, the lean needs, the lane's check telling the renderer, the release
before a stop and when it does not apply); `tests/contract/test_lean_worker.py` (the policies on upstream's placement
interface, the release dropping exactly the optional states, the protocol messages, the worker's answer, the client's
lean start and release over the real fake-mode worker, an unanswered release stopping the worker);
`tests/unit/test_small_cards.py::test_a_full_worker_releases_its_parts_for_the_image_model_instead_of_stopping` (the
keyframe edit's release, and the stop when it is not enough);
`tests/unit/test_doctor.py::test_ram_warns_below_what_the_app_reaches_at_its_peak`. The GPU runs above (evidence kept
outside the repository; the figures are cited in `host_memory.py`).

## More Information

Note (2026-11-30, ADR 0031): the release before a stop now happens only on a card that is not small (at least 25.1 GiB),
when klein whole beside the worker is short of host RAM; on a small card the worker stops for the picture. A shortage of
the card's memory no longer refuses without a stop ("W51b's rule" above): the worker stops when klein could load then. A
release that fails while the worker cannot be ended refuses the picture.

ADR 0029 (the image model's own lean way; until ADR 0031 tried before this release), ADR 0027 (the check and the table this extends), ADR 0026 (the image model's offload and the W18 rule), ADR 0016 (FP8
and NVFP4), ADR 0017 (models loaded only when needed). `docs/architecture.html` "Resident inference services and GPU
memory custody"; README "What you need" (RAM) and "Smaller PCs".
