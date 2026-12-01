---
status: accepted
date: 2026-11-30
decision-makers: the project owner
---

# The image model runs lean when the computer is short of memory, its text encoder read from its files

Corrected by ADR 0031 (2026-11-30; the text below is kept as it was decided). An offloaded klein, full or lean, now only
runs with no video worker, so the order of making room beside the worker (below, "Making room for an edit beside the
video worker"), the check on the render's host RAM and the whole-app runs beside the worker are history; the lean way
and its figures (measured with klein alone) stand. The estimate "Klein whole on a 16 GiB card (not built)" is refuted:
its 14.45 GiB free beside the idle worker came from `torch.cuda.mem_get_info`, which here leaves the worker out. W60 ran
that way under a 16 GiB cap: the usual 768x448 edit with one LoRA beside the worker left 0.46 GiB of the card, where
1.5 must stay free.

## Context and Problem Statement

On a card too small for it whole, FLUX.2 [klein] runs with sequential CPU offload (ADR 0026): all its weights stay in
host RAM, the transformer (7.22 GiB), the Qwen3 text encoder (7.50) and the VAE (0.16). Loading it lowered available
RAM by 17 GiB, so with the 6 GiB floor an offloaded load needed 23.9 GiB available. A 32 GB PC seldom has that, even
with the video worker stopped; beside the resident video worker the 61.6 GiB reference PC has 17-18.5 GiB, so each edit
on a small card made the worker release parts (ADR 0028) or stop. Only a new prompt needs the text encoder: its output
(`prompt_embeds`, which the pipeline accepts) is all the denoising uses.

The project owner asked (2026-11-30): "Can you selectively unload if total RAM size is too small or available RAM is
low?" and decided, for klein as for the video worker: where the computer has room the offloaded image model keeps
today's behaviour; otherwise it runs lean, without its text encoder in RAM, and is refused only below the lean need.

## Decision Drivers

* The same pictures, byte for byte, in both ways; model files used as they are.
* The peak host RAM falls, not only what klein holds between edits.
* The image child's job files stay byte for byte the earlier ones; the whole-on-card load is unchanged.
* The 6 GiB floor stays a hard gate, also while a render runs beside a resident klein.
* Making room for an edit keeps the video worker whenever a cheaper way does.
* Only small integration code over accelerate, diffusers and the app's positional reader.

## Considered Options

* **The text encoder streamed from its files** (chosen): built empty, its layers' weights read straight to the GPU
  while a new prompt is encoded, never held in host RAM.
* **Loads in phases**: the text encoder into host RAM, the prompt encoded, the encoder freed, then the transformer and
  the VAE. This is what the slice set out to build. Measured (below), it did not give the memory back: the freed
  encoder stayed in the process (available RAM had fallen by 9.26 GiB both before and after it was freed), so the peak
  fell by 5.6 GiB instead of 7.5. New words on a resident model would also have to unload the transformer and load and
  fuse it again, since the two may not be in RAM together.
* **accelerate's own disk offload** (`disk_offload`): it writes its own copy of the weights in another file format, a
  conversion and 7.5 GiB more disk; its safetensors path memory-maps whole files (the commit-charge trap).
* **A second, short-lived child for the encoder**: its memory returns when it exits, but it is a new process and a
  protocol for tensors, for what the hooks already do.
* **Always lean**: simpler, but new words cost about 1 s more where there is room for the full way (more with a cold
  file cache); the owner's decision keeps today's behaviour there.

## Decision Outcome

Chosen: the text encoder streamed from its files, chosen per offloaded load by the image child.

* **How** (`imagegen/driver.py`). diffusers' sequential offload is accelerate's offload hook (`AlignDevicesHook`) over a
  map of the weights kept in host RAM. A lean klein gives the text encoder the same hooks over `FileWeights`, a map
  that reads each weight from its file when its layer runs (`klein_streamed_text_encoder`, `file_weights`):
  positional reads straight onto the GPU, at most 64 MiB at a time (whole rows, `PositionalSafeOpen.get_tensor`
  `rows`), so even the 0.72 GiB token embedding is never whole in host RAM. The tied output head reads the embedding.
  The pipeline is built without its text encoder, its other parts get the sequential offload, and the streamed encoder
  joins it after. There is nothing to free before the transformer loads. The prompt is encoded by the pipeline's own
  `encode_prompt`, and the last prompt's embeddings are kept (8 MiB): a Redo with the same words needs no encoder. New
  words read the encoder's files again and leave the transformer and its fused LoRAs where they are. LoRAs apply to
  the transformer only (a LoRA weight the transformer does not have fails the job), so fusing is unchanged.
* **The choice** (`host_memory.image_retention`, `still.offload_retention`, read by `driver.host_choice` right before
  an offloaded load, for edits, Generate and Fit alike): **full** (the text encoder in host RAM, as before) when the
  computer's RAM is at least the app's whole budget (`RAM_RECOMMENDED_GIB`, 52.1 GiB, the video worker's rule in ADR
  0028) and the full need is available (23.9 GiB plus the LoRAs' term); otherwise **lean**, which needs 16.6 GiB (the
  floor plus 10.6: the largest measured fall, 9.87, plus 0.7) plus the LoRAs' term. Below it the load is refused with
  the existing plain words, naming the lean need. Unreadable memory keeps the full way, unchecked, as before. The total
  RAM decides too because a PC below the app's budget needs the RAM for the video worker's next start (klein is
  released then) and lean costs little. No measurement argued for another limit.
* **No request changed**: the child reads the memory and decides, so `job.json` and the serve protocol are the earlier
  ones byte for byte, full or lean. Its answer and loading event name the choice (`retention`); the app keeps it in the
  still's figures, the diagnostics view, the keyframe draft's record and the starting image's record, and logs it. A
  resident klein keeps the way it loaded until it is released.
* **Making room for an edit beside the video worker** (`runtime_keyframes.py`), cheapest first, each step only when
  the one before does not fit:
  1. klein full beside the worker (nothing changes);
  2. klein lean alone: about 1 s more for new words (measured 5.2-5.8 s alone; 8.6 s beside the worker, where the file
     cache is small), only for this klein; the worker keeps all its parts;
  3. the worker's release of its optional parts (ADR 0028), when klein is short of its lean need by no more than they
     give back (8.49 GiB): about 1 s now, and each later segment until the worker restarts costs 0.5-0.7 s more, 3.5-6 s
     with new words. klein then loads full if its full need fits, or
  4. both: klein lean with the worker's parts released;
  5. the W18 stop: the next segment loads the worker again (73 s instead of about 28).

  Lean goes before the release because it costs less and lasts only for this klein; a release changes every later
  segment. The child picks full or lean at each attempt, so the steps need no order of their own in the app.
  A shortage of the card's memory keeps W51b's rule: refused, the worker keeps serving. When the app's own check finds
  less than 9.0 GiB available, the child is not started; on a small card the refusal, and so the shortfall the release
  is compared with, is now the lean load's (it was the whole load's 9.0 GiB, so a release could be tried in vain).
* **Exclusive jobs** (Generate, Fit) still run with the worker stopped and make the same choice with the RAM there then.
* **A render beside a resident offloaded klein** (`GpuOwner.make_room`). Beside a running worker the room check read
  only the card's memory. A warm render with new words takes up to 2.47 GiB of RAM for a moment (its text-encoder
  pass), and a lean klein may load with little more than the floor to spare, so klein now stays only when the floor plus
  3.2 GiB (`VIDEO_RENDER_GIB`) is available too; otherwise it is released first. The render's record has the host
  figures. A klein loaded whole keeps the earlier check and record.
* **The doctor** is unchanged: its RAM thresholds come from the app's peak, which the whole klein sets on a large card;
  on a smaller card its GPU check already says the image model loads in parts.

### Measured (RTX 5090 under the measurement-only card cap, 61.6 GiB RAM; official files, `IATDN_DISABLE_OVERRIDES=1`)

Lean was forced only by injecting the image child's memory reading from outside the product (a total RAM of 32 GiB, or
less available). The fall in available RAM and the rise in commit are the system's, every 20 ms from before the child's
start.

klein alone by the product's client (`KleinStills` over the real `serve` child) under a 12 GiB cap (runs m1, m2 and
final-m); each arm made four edits on one resident child: a first one, the same words with another seed, new words, and
the first one again:

| | Full (3 arms, one with a LoRA) | Lean (6 arms, two with a LoRA) |
|---|---|---|
| PNG hashes of the four edits (without and with a LoRA fused, 88 weights) | `25c81166`, `535f2b08`, `063595b0`, `25c81166`; with the LoRA `2e668daf`, `8572f40a`, `5f49e063`, `2e668daf` | the same eight |
| Available RAM fell, at most / after an edit | 16.81-16.99 / 16.6-16.98 GiB | 9.50-9.87 / 9.37-9.74 GiB |
| Commit rose, at most / after an edit | 27.1-27.3 / 24.4-25.2 GiB | 17.0-17.5 / 14.9-15.3 GiB |
| First edit, load included | 13.7-15.3 s (with the LoRA 16.7) | 12.7-14.0 s (14.7-16.0) |
| The same words again | 4.4-5.0 s | 3.5-3.8 s |
| New words | 4.3-4.7 s | 5.2-5.8 s |
| Torch peak reserved | 3.02 GiB (3.05) | 3.02 GiB (3.05) |

Two readings are left out because another program moved the memory meanwhile: a seventh lean arm (the same pictures; its
fall was 10.53 GiB, and available RAM was still 0.99 GiB lower after the child had ended), and the last after-edit
reading of the first full arm (14.44 GiB; available RAM was 2.5 GiB higher after the child had ended).

| | Full | Lean |
|---|---|---|
| Generate (`36502ae2`, ADR 0026's) | 17.6 s alone (W54); 27.3 s right after the videos | the same picture, 14.8 s; 22.8 s right after a video run (a cold file cache); RAM fell 9.43-9.45 GiB, commit rose 15.9-17.2 |
| Fit with its outpaint LoRA (`1cc1d091`) | 18.9 s; RAM fell 17.00 GiB, commit rose 26.5 | the same picture, 17.5-18.3 s; 9.49-9.60 GiB, 16.2-17.0 |

Why not phases (run probe1: each way in its own process, outside the product, made the same three edits: a first one,
the same words again and new words; the same pictures in all three):

| | Full | Phases | Streamed (before the 64 MiB reads) |
|---|---|---|---|
| Available RAM fell at most | 17.02 GiB | 11.45 GiB | 10.16 GiB |
| ... with the encoder freed | - | 9.26 GiB (before freeing it 9.26) | nothing to free |
| New words | 4.4 s | 8.3 s (with the transformer's reload) | 6.1 s |

The whole app, ADR 0028's end-to-end case (an opening, an end-picture edit of its last frame beside the worker, a
continuation, a second edit with new words and a second continuation; 768x448, 5 s), from the app's real readings unless
said:

| | 12 GiB cap | 16 GiB cap | 20 GiB cap | 12 GiB cap, the child's reading 4 GiB lower |
|---|---|---|---|---|
| Edit `3657abc5` (ADR 0026's) | lean beside the full worker: no release, no stop; 24.3 s (load 10.6, edit 12.2) | the same, 22.8 s | the same, 23.2 s | 1.77 GiB short of the lean need of that run (16.2): the worker released 8.49 GiB in 0.9 s and was kept, then klein lean, 25.7 s |
| Lowest available RAM | 8.5 GiB | 9.3 GiB | 7.1 GiB (a render beside klein) | 18.2 GiB |
| klein before the next render | released (the card) | released (the card) | kept: 15.0 GiB free on the card, 9.36 GiB RAM available (9.2 needed) | released (the card) |
| Continuation, the worker's time | 28.6 s | 26.0 s | 27.7 s | 33.4 s (a lean worker) |
| Second edit, new words | 24.3 s | 22.5 s | 8.6 s (klein was resident) | |
| Second continuation | 27.9 s | 25.6 s | 27.1 s | |

The 12 GiB run repeated on the final code (final-c12): edits 23.7 and 23.5 s, lean, no release and no stop;
continuations 27.3 and 27.1 s; lowest available RAM 9.6 GiB.

Every video had the recorded streams (opening `fb0dbe56...`, continuation `5b1d0ba2...`, second `0e3c788b...`), the second
edit was `4aa67487` at each cap that made it, and the worker was the same process throughout. Before this, the edit was
6.81 GiB short of the full need and needed the release (ADR 0028), or a stop (ADR 0026). The edit beside the worker is
slower than klein alone (13.7 s) because the file cache the weights are read through is small beside the worker.

**Klein whole on a 16 GiB card (not built).** With only the text encoder streamed and the transformer and the VAE whole
on the card, under the allocator limit of a 16 GiB card beside the idle video worker (14.45 GiB free minus the 1.5 GiB
headroom = 12.95), torch reserved at most 10.88 GiB (9.82 allocated), which with the 0.62 GiB context and the headroom
is about 13.0 GiB free on the card: it fits. The three pictures were the offloaded ones' bytes; host RAM fell by about
1.3 GiB (after the process's start), a picture took 1.6 s with the same words and 3.4 s with new ones. This is a
follow-up question for the project owner, not part of this decision.

### Consequences

* Good: an offloaded klein's host-RAM need falls from 23.9 to 16.6 GiB available, at its peak and between edits, with
  the same pictures.
* Good: on the reference PC an edit on a small card fits beside the full worker with no release and no stop.
* Good: a 32 GB PC with a small card can make pictures when 16.6 GiB is available with the worker stopped. If Windows
  and its other programs take as much as on the reference PC (12.3 GiB, the director 3.6), about 15.8 GiB is left, so
  other programs must be closed first; the refusal says so.
* Good: a render beside a resident offloaded klein no longer risks the host-RAM floor.
* Bad: new words cost about 1 s more in lean, more when the file cache is cold or small (a slow disk was not measured).
* Neutral: a resident klein keeps the way it was loaded, even when memory comes back.
* Neutral: a capped 5090 is not a slower card, and the injected reading is not a smaller PC.

### Confirmation

`tests/unit/test_small_cards.py`:
`test_klein_keeps_its_text_encoder_only_on_a_computer_with_room`,
`test_the_loras_count_in_the_choice_and_unreadable_memory_keeps_the_full_way`,
`test_the_child_loads_offloaded_only_when_the_host_ram_floor_survives_klein_s_weights`,
`test_the_driver_s_render_loads_whole_when_it_fits_else_offloaded` (Generate and Fit),
`test_the_way_klein_was_loaded_offloaded_is_recorded_until_it_is_released` (and the job's keys unchanged),
`test_too_little_ram_to_start_the_child_states_what_this_card_s_load_needs`,
`test_an_edit_makes_room_the_cheapest_way_that_keeps_the_worker` (removed by ADR 0031),
`test_an_offloaded_klein_goes_when_the_render_would_take_the_host_ram_below_the_floor` (removed by ADR 0031),
`test_an_offloaded_klein_runs_layer_by_layer` (the lean pipeline and its kept prompt),
`test_a_streamed_model_reads_each_weight_when_it_runs_and_gives_the_same_output` (nothing held between uses, the tied
weight, the chunks) and `test_a_streamed_model_refuses_files_that_do_not_match_it`; the rows of
`tests/contract/test_ltx_adapter_binding.py::test_positional_safe_open_matches_safetensors`. The GPU runs above
(evidence kept outside the repository; the figures are cited in `host_memory.py`).

## More Information

ADR 0026 (the offloaded load; this record changes its host-RAM need and its residency at the hand-off), ADR 0028 (the
video worker's lean way and its release; this record puts the lean klein before that release), ADR 0027 (the memory
table), ADR 0023 (the GPU hand-off). `docs/architecture.html` "Resident inference services and GPU memory custody"
and "Keyframe directions"; README "Smaller cards" and "Smaller PCs".
