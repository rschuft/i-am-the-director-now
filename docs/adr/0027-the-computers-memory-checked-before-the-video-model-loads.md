---
status: accepted
date: 2026-11-30
decision-makers: the project owner
---

# The computer's memory is checked before the video model loads, from one measured table

## Context and Problem Statement

The video worker loads its weights on the first render after it starts (or after a crash or a model switch): it
page-locks them in host RAM (26.60 GiB with the default FP8 transformer, 20.00 GiB with the NVFP4 file) and keeps them
there. Nothing checked the computer's memory before that fill. On a PC with too little RAM, Windows refuses to page-lock
partway through the transformer, and the failure reached the page as an internal error ("could not page-lock ... host
bytes"). The image model and the training already checked host RAM before they loaded; the video worker did not.

A measurement of the whole app (W55) also showed that on Windows (WDDM) every CUDA allocation is charged to the system
commit, 1:1 and with no RAM behind it: the commit limit (RAM plus the page file) bounds the app as well as the RAM, and
the doctor spoke of RAM only. The README's RAM row and its text-encoder line were not the measured values.

The project owner approved (2026-11-30) plain explanations instead of failures when memory is short, and, as later
work, selective unloading on low-RAM PCs and a low-RAM recommendation of the 4-bit file. How does the app know what
its parts need, and where does it check?

## Decision Drivers

* Correctness first: the 6 GiB free-RAM floor is a hard gate; a plain refusal is better than a failure halfway.
* The owner's normal use is never refused.
* A request the worker accepts is byte for byte the earlier one: no protocol option, no new request field.
* One place states what each part of the app needs, so that later work (unloading parts, the 4-bit recommendation, the
  director off on small PCs) plugs into the same figures.
* User-facing text names the specific fact and what to do, in plain words.

## Considered Options

* A check in the app, at the GPU lane's hand-over to video work, before the worker fills (chosen).
* A check inside the worker before it fills its first unit: exact about what it holds, but it needs a new error answer
  for a refusal and words written in the worker, and the length prediction would already have started the fill.
* A check in the GPU client: it knows when it starts a worker, but not which transformer a bundle carries or the plain
  words, and it would need both injected.
* A check at submission: immediate, but the memory at submission is not the memory at the fill (the image model may
  be released in between, a running worker may be switched), and the scene's bundle is decided at its start.

## Decision Outcome

Chosen: the app's check on the GPU lane, from one table of measured needs.

* **The table** (`src/i_am_the_director_now/host_memory.py`, stdlib only): per part and mode, the physical RAM available
  and the commit it takes at its measured peak, each figure with its measurement cited in a comment; a checked need is
  the largest measured value plus 0.7 GiB (the image model's margin since the hold measurement), rounded up to 0.1.
  It also reads the computer's memory (`GlobalMemoryStatusEx`: RAM available, the commit charge and its limit) and holds
  the plain words. The image model's host-RAM figures moved there (`imagegen/still.py` keeps its names as aliases).
* **The check** (`application/runtime_gpu.py` `GpuOwner.check_video_memory`): on the lane, right after the hand-over that
  may release the image model and before the length prediction (which starts the worker and fills the prompt encoder's
  part), for a render or a keyframe preview whose worker will fill its weights (no worker serves the bundle yet, or the
  one serving it has not rendered: the same fact the "loading the video model" phase is reported from). The picked
  transformer's need (FP8 or NVFP4 from its file's weight format; an NVFP4 file adds its LoRAs' page-locked run-time
  factors) plus the floor is compared with the RAM available and with the commit left; a running worker for another
  bundle that has rendered is stopped by the GPU client before the new one fills, so its retained weights count as
  available. Short: the render fails with the plain words and nothing reaches the worker; a warm worker is never
  checked. The check's figures go to the render's record (`host_memory`) and the log.
* **The race** (memory taken by another program after the check): the Windows page-lock shim
  (`inference/ltx_adapter.py` `_windows_host_bytes`) raises `HostMemoryShort` when the registration fails for memory
  or the mapping hits the commit limit; it is the protocol's `HOST_MEMORY` error, always fatal, so the worker exits
  and gives back everything it filled; the GPU client turns it into `WorkerMemoryError` with plain words. A length
  prediction whose fill runs short ends the worker the same way.
* **The doctor** keeps its RAM check, now against the table (the app's peak beside Windows plus the floor, 52.1 GiB),
  and adds `commit`: a warning when RAM plus the page file is below 82.9 GiB (the app's measured peak commit, 60.3 GiB,
  beside Windows' 16.6 GiB, plus the floor) with the fix (let Windows manage the page file, or the size it names),
  unless Windows already manages the page file's size (it grows it). Neither fails.
* **The words** (each under the 200 characters the page shows): "The computer has 22 GB of memory available; loading
  the video model needs 38 GB. Close other programs, then try again."; with the default file when the 4-bit one would
  load now, "Close other programs, or pick the 4-bit model file (it needs 30 GB) in Settings > Models > Video."; for
  commit, "Windows can give the app 30 GB more memory (RAM plus page file); the video model needs 47 GB. Close other
  programs, or let Windows size the page file (Advanced system settings > Virtual memory)."; after the race, "The
  computer ran out of memory while the video model was loading, so it was stopped and its memory given back. Close
  other programs, then try again."

### The measured budget (RTX 5090, 61.6 GiB RAM, a 100.6 GiB commit limit; official files, 768x448, 5 s segments)

| Part, mode | RAM available it takes | Commit it adds | Checked need (+ the 6 GiB floor) |
|---|---|---|---|
| Video worker, FP8 (from no worker to its peak: start, fill, the text encoder's pass) | 29.2-31.7 GiB (peak working set 31.2) | 36.0-40.6 GiB | 38.5 RAM, 47.3 commit |
| Video worker, NVFP4 | 23.5 GiB (peak working set 24.6) | 32.5 GiB | 30.3 RAM, 39.2 commit |
| What the worker keeps page-locked after its first render | FP8 26.60 GiB (transformer 18.12, embeddings processor 5.91, video encoder 0.59, upscaler 0.92, decoders 1.06); NVFP4 20.00 | the same (page-file-backed sections) | given back by a stop |
| Director (llama.cpp, CPU) | 3.6 GiB | 2.8 GiB | not checked |
| Image model, a whole load beside the worker | 3.0 GiB (load transient) | 24.4 GiB (mostly its card memory) | its own checks |
| Image model, offloaded (lean: ADR 0029, 10.6 and 17.2 GiB; its runs raised the commit figure to 27.2) | 17.9 GiB | 26.3 GiB | its own checks |
| The whole app at its peak | 33.8 GiB | 60.3 GiB | the doctor: 52.1 GiB RAM, 82.9 GiB commit |

The text encoder (22.18 GiB) is read through the file cache for each new prompt (14.7-17.4 s): available RAM covers
it, it is not locked.

### Consequences

* Good: a PC that cannot hold the video model gets a plain refusal before anything loads, with what it has, what is
  needed and what to do; the owner's PC passes with about 8 GiB to spare (38.5 needed, 44.5-47.1 available before the
  worker in the W56 runs).
* Good: the worker's start no longer maps two checkpoints copy-on-write (below), so it needs no commit beyond its fill.
* Good: one table holds the budget; the doctor's thresholds and the checks read it.
* Bad: the figures were measured at 768x448 and 5 s segments; a larger or longer render can reserve more card memory,
  which is commit too and not in the table (the margin and the floor are what is left for it; one such render: the note
  of 2026-12-01, W64).
* Bad: the NVFP4 figure is one run.
* Neutral: the check is conservative after a crash restart (the started worker's own ~1 GiB is counted twice).

### Confirmation

`tests/unit/test_memory_budget.py` (the table, enough / RAM short / commit short / the 4-bit file / a model switch, the
lane's check, an opening refused before anything reaches the worker, the texts' length, the worker's `HOST_MEMORY`);
`tests/unit/test_doctor.py::test_ram_warns_below_what_the_app_reaches_at_its_peak`,
`tests/unit/test_doctor.py::test_commit_warns_below_what_the_app_commits_at_its_peak_unless_windows_sizes_the_page_file`;
`tests/contract/test_ltx_adapter_binding.py::test_the_shim_tells_the_computers_memory_running_short_apart`,
`tests/contract/test_ltx_adapter_binding.py::test_the_metadata_shim_is_guarded_and_reads_the_same_without_mapping`.
A GPU run (an opening and a continuation, official files) gave the same videos bit for bit as before (video streams
`fb0dbe56...`, `5b1d0ba2...`), the opening's check recorded and the continuation not checked.

## More Information

**A defect the measurement exposed** (W56): at the worker's start two upstream metadata reads open a checkpoint with
`safetensors.safe_open`, which on Windows maps the whole file copy-on-write (the trap the GemmaAssets shim already
avoided): ltx-pipelines' `detect_model_version` (the 39.13 GiB transformer, from `should_use_ancestral_sampler`) and
ltx-core's `_gemma4_unified_is_comfy_flat` (the 24.46 GiB text encoder, at each prompt-encoder build). A 2 ms probe of
the worker's load saw its peak private bytes rise by 78.4 and 49.0 GiB for an instant, and the reference PC's commit
peak since boot was 100.28 of its 100.62 GiB limit. `inference/ltx_adapter.py` `install_windows_metadata_shim` serves
both from the header (`PositionalSafeOpen`), guarded by the upstream sources' hashes; the peak at the start is now
3.4 GiB.

`tests/windows_gpu/memwatch.py` names each process by its module (`app`, `gpu_worker`, `image_worker`, `director`,
`trainer`, `downloader`, `app:<module>`) and records each one's shared commit (`SharedCommitUsage`): the worker's
page-locked weights are page-file-backed sections, which private bytes leave out (its shared commit peaked at 28.5 GiB),
while on Windows its private bytes include its card memory.

Next steps the project owner approved as later work (context, not decided here): unloading the video worker's parts on
low-RAM PCs (decided in ADR 0028: the lean worker, and the release of its parts before a stop; its runs also raised
the FP8 figures to 31.92 GiB of RAM and 41.94 of commit, a checked need of 38.7 and 48.7); unloading the image model's text encoder; recommending the 4-bit file on low-RAM PCs and the director off
by default on very small machines (both decided in ADR 0030). Each reads its figures from `host_memory.py`.

Note (2026-12-01, W64): one larger and longer render, measured once (1536x896, a 20 s opening; official FP8 files, no
LoRA, neither the director nor klein loaded, the worker keeping all its parts, a test cap of 30.3 GiB). Available RAM
fell by 29.96 GiB, within the table's 32.7. Commit rose by 46.69, above the table's 42.7 but under the 48.7 that the
check requires, so it would use 4.0 of the 6 GiB floor in that check. One run; the table and every threshold are
deliberately unchanged. The whole app's peak with klein and the director was not measured at that size.

Note (2026-12-01): **klein's own checks read the card and the RAM available, not the commit left** (`imagegen/still.py`
`KleinStills._run` before its child starts or takes a job; in the child, `imagegen/driver.py` `host_choice` before an
offloaded load). Only the video worker's check reads commit.

* The app's commit peak (60.3 GiB) is klein whole beside the worker. On a PC with a small, fixed page file that load can
  fail with the allocator's own error instead of plain words. That is suspected from the code and was never run.
* klein gets no such check. On a PC where Windows manages the page file, the commit left now is not what there can be,
  as Windows can grow the file. A check on it would unload the video model, or refuse the picture, for nothing. That is
  the reason, not a measurement.
* So the doctor's `commit` check is the only guard, and only when the user runs it (a launch's own checks leave it out).
  It does not look at what is left either: it compares the limit as it is now (RAM plus the page file) with 82.9 GiB. At
  or above that it is OK. Below, it is still OK, saying so, when the registry's `PagingFiles` names a page file whose
  size Windows manages. Otherwise (fixed sizes, no page file, or an entry that cannot be read) it warns, and never fails,
  with the fix: let Windows manage the size, or set at least the size it names. It also warns when the computer's memory
  cannot be read.

Note (2026-11-30, ADR 0031): the same table's retained weights say what stopping the worker would give back in host RAM
before a picture stops it. No offloaded image model is beside a worker any more, so the host RAM that a warm render takes
(2.47 GiB) is no longer in the table.

`docs/architecture.html` "Resident inference services and GPU memory custody" and "Target machine (the reference PC)";
README "What you need", "Troubleshooting" and "Known limitations"; ADR 0004 (the director on the CPU), ADR 0016 (FP8 and NVFP4), ADR 0023 (the
one owner of GPU work), ADR 0026 (the image model's host-RAM checks).
