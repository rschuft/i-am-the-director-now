---
status: accepted
date: 2026-11-30
decision-makers: the project owner
---

# The card's memory is read device-wide, and a small card holds one model at a time

## Context and Problem Statement

The image model's child decided how FLUX.2 [klein] loads (whole, offloaded or not at all) and limited its allocator by
`torch.cuda.mem_get_info`. W60 found that beside the idle video worker this reading did not include the worker. W61
confirmed it on the reference PC (RTX 5090, driver 616.64 in WDDM mode, torch 2.13.0+cu132; a process's context made
before or after the other's allocation, three times each, no cap):

| | `mem_get_info` free in process B | NVML and nvidia-smi `memory.free` |
|---|---|---|
| B alone | 30.14 GiB | 29.83 GiB |
| another process holds 4 GiB it wrote to | 30.14 | 25.28 (4.0 and its 0.55 context) |
| B holds 2 GiB of its own too | 28.14 | 23.28 |

The idle video worker, after an opening and after a continuation, with no cap and under caps of 12 and 16 GiB, changed
it by nothing; the worker's stop gave **2.527-2.533 GiB** back on the card (2.530-2.532 in later references at 20 and 24).
So `mem_get_info` sees the process's own memory and misses other processes' CUDA memory here. That WDDM is the reason is
likely, not shown (no other driver mode was tested); whether it counts the desktop is not known. The app's own device
reading (nvidia-smi total minus used) was device-wide but counted the driver's reserve (0.41 GiB) as free.

What rested on it was wrong: ADR 0026's "the idle worker holds about 0 VRAM" (and so its refusals without a stop), ADR
0029's estimate for a whole klein on 16 GB cards, and the 24 GiB case: klein was loaded whole beside the worker, where
the two together are derived to need more than the card (the worker and the desktop held 4.0 GiB, klein's usual edit adds
20.27 and its largest 20.74: 24.27 and 24.74 GiB; derived, never run). W60 also found klein's two peak figures too low
for sizes the app allows. With a correct reading and ADR 0026's rules, a 24 GB card would be refused an edit whenever
other programs use more than about 1.06 GiB, though a 20 GB card gets it offloaded.

The project owner (2026-11-30): "I don't see why on lower memory systems we don't just unload the video while the image
model runs and then unload the image model while the video runs", and on the reload time: "With low memory cards, who
cares how long it takes if it works at all?" How is the card read, and what does each card size get?

## Decision Drivers

* At least 1.5 GiB of the card stays free during image work, by a reading that includes every process.
* On a low-memory card one model at a time; render time is no reason against it.
* No refusal of a picture that could load; no stop of the worker that cannot help.
* The same pictures and videos, bit for bit; no new dependency.
* A model never loads while another model's process may still be there.

## Considered Options

For the reading: **nvidia-smi's `memory.free`** (chosen: every process, without the driver's reserve, no CUDA context,
so the app reads the same figure as its children); total minus `memory.used` (counts the reserve as free);
`mem_get_info` in the child (misses other processes); NVML through its DLL (the same figure as nvidia-smi, and a second
mechanism to maintain); a reading passed from the app to the child (old by the time the child loads).

For a card that cannot hold klein whole beside the worker:

* **One model at a time below a fixed card size, by the one rule of Generate and Fit, and the same rule after a stop on
  a larger card** (chosen).
* Keep ADR 0026's rules ("a larger card never offloads an edit"): a 24 GB card is refused as soon as other programs
  take a little more; a few MiB decided it in the measurements.
* Offload beside the worker whenever that fits: no stop, but the host RAM for both is seldom there, and the owner
  asked for one model at a time.
* A smaller whole-load peak for edits only: moves the limit by 0.2 GiB and leaves the refusals.
* A wait for the memory to come back after a process's exit: not needed (below).

For how klein loads, a third way between whole and offloaded, **not adopted** (W60): its transformer and VAE on the card,
its text encoder read from its files for each new prompt. Measured on the capped 5090 only (official files, 768x448
scenes; the LoRA is W60's synthetic one):

* *The card, the usual edit with one LoRA.* Alone (three 1344x784 edits in a row, two with the same words and one with
  new ones) the card's use, other programs included, reached 13.00 GiB. Of the two caps tested, 14.6 GiB left 1.60 GiB
  and passed, and 14.1 left 1.10, under the 1.5 GiB headroom; nothing between or below them was tested. Beside the idle
  worker it reached 15.54: 17.1 GiB left 1.56 and passed, 16.6 left 1.06, and 16 GiB left 0.46.
* *RAM.* The largest fall in available RAM, every 20 ms from before the child starts until its job is done, over those
  three edits alone and without a cap: 2.17 GiB without a LoRA and 2.65 with one, against 9.44 and 9.83 for the lean
  offload. In another window, the new-words edit of the app's 16 GiB run beside the idle worker, it was 1.93 and 1.92,
  against 8.87 for the lean offload without a LoRA; no lean offload run there had a LoRA to compare.
* *Time, at 16 GiB without a LoRA* (one run each; the app used the lean offload for the edits and the full one for
  Generate and Fit): new words 23.4 to 20.6 s, the same words 3.7 to 1.7, Generate 26.9 to 24.6, Fit 18.8 to 13.6.

Why not: it would save seconds where the owner accepts the wait, and add rules by job size close to the limit of 16 GB
cards. Less RAM would not let a PC make pictures beside its videos that it cannot make now, by this arithmetic, which is
**derived, not run**, and **only covers a PC where the video model has passed its RAM check**. The lightest video load
needs 17.5 + 6 = 23.5 GiB available; the lean offload needs 10.6 + 6 = 16.6 plus the LoRAs' term (twice their files'
size, rounded up to 0.1). When the director (3.6) loads in between, 19.9 is left. But the check before the worker stops
counts back only the weights it keeps locked. In W61's run with the default worker and all its parts, available RAM
fell by 28.12 GiB (46.01 to 17.89) for 26.60 locked, about 1.5 more. If the lean 4-bit worker has the same gap, which
was not measured, about 18.4 counts, so **about 1.8 GiB is left before the LoRAs' term**. Larger LoRAs, or other
programs that take more RAM later, can still lead to a refusal, and the app then says why. A PC with less than
16.6 GiB available can be short of RAM for pictures also without a video model. This way might help there, but its own
RAM need was never set or tested, and the app does not aim at making only pictures on a PC that cannot load the video
model.

## Decision Outcome

**The reading** (`device_memory.read`): nvidia-smi `memory.free` and `memory.total`, windowless, a 15 s ceiling. With
one GPU that is the card. With several, CUDA's device 0 is found by its UUID (the driver's `nvcuda.dll`, no context
made); when it cannot be matched, the card is unreadable. The doctor describes the same card by the same match
(`device_0`, since 2026-12-01; before, nvidia-smi's first one), or says that it could not be told apart. Figures that decide are not rounded. It is used by the image
child (`imagegen/driver.py`, read before its own CUDA context exists, so nothing of its own is counted), the GPU owner's
checks, the worker's test-only cap (`inference/vram_cap.py`, before its context), the training hand-off and the trainer's
check, and background removal. The worker's log line with torch's view is labelled as that and decides nothing.

**Allocator limits.** Torch's limit does not count the process's CUDA context (0.62 GiB, measured). klein's limit is
what was free before its context, minus 1.5 GiB, minus 0.62, also in Generate and Fit without a cap. The worker's limit
(test cap only, no real card gets it) is what was free before its context minus 0.62, with no headroom, as before.

**The figures.** klein whole: 21.0 GiB (20.97 measured, device-wide, the largest of every size the app allows);
offloaded 3.9 (3.85). So klein needs 22.5 GiB free whole and 5.4 offloaded ("about 6 GB"). Both were measured with and
without one synthetic LoRA (rank 128 on every linear weight of the blocks): it changed what torch reserved by -0.51 to
+0.46 GiB though fusing adds no weights, so it stands for that one LoRA, not for others; no margin was added. The
worker's needed memory stays 2.6 GiB (measured at most 2.533); what its stop gives back, a promise, is 2.5 GiB, the
smallest measurement rounded down. Not measured: an idle worker after larger renders, or a lean one.

**The rules** (`imagegen/still.py`, `GpuOwner.make_picture` and `make_room`):

* **One rule for klein alone on the card** (`still.exclusive_mode`: an edit with no worker running, Generate, Fit):
  whole when 22.5 GiB is free, else offloaded (full or lean, ADR 0029) when 5.4 is, else refused in plain words; the
  offloaded load also needs its host RAM.
* **A small card** has less whole memory than klein whole, the worker and the headroom together:
  21.0 + 2.6 + 1.5 = **25.1 GiB** (`still.small_card`; every 24 GB card is small). The card's whole memory decides, so
  other programs cannot change it. There a picture first stops the worker, then follows the one rule; klein never loads
  beside a worker, even where it would fit, and is never preloaded. It stays loaded between pictures (one swap for
  several), and is gone, its process too, before a worker starts, renders or fills.
  "Can never load whole" (below 22.5 GiB, `still.loads_in_parts`) is another question; the status lines say it.
* **A larger card** keeps klein whole beside the worker when 22.5 GiB is free. Short of host RAM only, the worker
  releases its optional parts first (ADR 0028). Otherwise it stops, and the one rule decides (before, an edit that did
  not fit whole then was refused).
* **No pointless stop.** The worker stops only when klein could load then: what is free on the card now plus 2.5 GiB,
  and the RAM available plus what the memory table says this worker holds (nothing before its first render). The way that the
  card's estimate gives is checked against that way's own RAM need (whole 9.0 GiB, offloaded lean 16.6, plus the LoRAs'
  term). Else the picture is refused in plain words and the worker keeps serving. Because only 2.5 GiB is counted of the
  2.53 a stop gives back, a card about 0.03 GiB short of whole by that estimate counts as offloaded: when only the
  offload's RAM is missing there, a picture that would just have fitted whole is refused.
* **After a stop, the child reads again and decides from that**; nothing counts on the expected memory. In ten exits of a
  4 GiB process (five clean, five forced), one of the real worker and one of the real klein, the card's memory was back
  when the stop returned, so there is no wait. That is what was shown: one PC, at 768x448; other PCs may differ, and the
  fresh reading then decides.
* **A training is refused when Train is pressed** (since 2026-12-01; before, only at the hand-off, after the question
  about 42 GB of downloads and after both models were unloaded) on a card whose whole memory is below the trainer's
  28.0 GiB, or that cannot be read. What is free then is not asked: the hand-off frees more and keeps its own check,
  which on such a card no longer says to close other programs. The card is read with no lock held, after the cheaper
  checks, which are made again after it, and all of it again when the download that Train started has ended
  (`training/handoff.py` `card_refusal`, `card_too_small`, the doctor's sentence too). Amended by ADR 0034 (W87,
  2026-12-03): *Train the picture LoRA*, which trains the picture LoRA alone, is refused the same way below the picture
  trainer's own need, 18 GiB; Train, which trains both, below the video trainer's 28.0 GiB.
* **An unreadable card** counts as small. A new picture stops the worker, when the offload's host RAM would fit, and
  loads offloaded with torch limited to 3.28 GiB (what the offload was measured to reserve: 3.9 minus the context). That
  needs no free reading and bounds klein, not the rest of the card. klein goes before video work. A training and
  background removal are refused in plain words (Generate with cut-out actors then uses the original photos, as after
  any failed cut-out). A klein that is already loaded is not loaded again because a later reading fails.

**No model loads while another model's process may still be there.** A child is the venv's launcher and the interpreter
that holds the card, so a launcher's exit is not the end: a process has gone when its job object has no process left
(`childproc.ManagedChild.gone`). The worker's client, the edits' image client and the steps of a starting image's or a
training's job (however a step ends; `childproc.StepProcess`) forget a process only then; until then it is never ready, never used and never sent a request, also when it says it is ready
while a stop ends it. `serving()` and `resident()` say whether a model can be used; `process_left()` whether a process
may be there. Whatever would load or use a model (edits, storyboard pictures, preloads, renders, previews, a worker's
start, restart and switch, Generate, Fit, each step of a training, and the take-over of the whole GPU), also one that is
loaded already, makes one more bounded attempt to end the process and then either goes on or refuses in plain words; no
restart of the app is needed once it has gone (`GpuOwner._jobs_gone` asks for both kinds of jobs). Ending a process
never replaces the error being reported, the app's close stays bounded, and the worker's client ends a tree outside its
lifecycle lock, one attempt at a time. A worker that crashed, timed out, reported a fatal error or failed to start is
marked under that lock first: it is never ready or sent anything again, and a start waits for its end. (Until 2026-12-01
those four were ended inside the lock, which can take about 30 s, and a scene start's cancel waits for that lock under
the runtime's.)

**The first version of this decision (W61) left three gaps**, closed on 2026-12-01 (W63):

* a training's own children: `TrainingRunner._phase` forgot a step's process when the step ended, also when ending it had
  failed or reading its events raised, and rendering resumed beside it;
* a scene start checked before an exclusive job took the GPU was not checked again, so its render could start a worker
  beside the job's process;
* a klein preload past its check was not seen by the take-over, so klein could load beside the job's process.

The last two would have left a model loaded beside a training's process that could not be ended, which no check before a
load would have undone. An exclusive job now holds the GPU lane itself ([ADR 0023](0023-one-owner-of-gpu-work.md), note of
2026-12-01), so no model is loaded when its process is left. All three were reproduced with fakes; none was seen in real
use, and how often they would happen was not measured.

### Measured (RTX 5090, 61.6 GiB RAM, under the measurement-only cap; official files, `IATDN_DISABLE_OVERRIDES=1`)

Every small-card result here is from a capped 5090; no real smaller card was tested. The cap changes what the app sees
and torch may reserve, not the card's speed. "Left" is the cap minus NVML's use, every 20 ms. In every run on a small
card, no worker and no image process were ever alive at once (their creation and exit times; on the uncapped 5090 the
same check finds them together, as it should).

| Run (768x448 unless said) | klein, and the free memory it read | Image work left at least | Times |
|---|---|---|---|
| 12 GiB (twice: before and after the process rule) | offloaded, 10.34 | 6.715 and 6.714 | edit with the swap 25.7 and 26.3 s, the same words again 5.1 and 4.4, the next segment 77.2 and 76.1, Generate 26.8 and 26.6, Fit 18.6 |
| 16 GiB | offloaded, 14.50 | 10.889 | 26.6, 4.5, 76.9, 28.1, 19.3 s |
| 20 GiB | offloaded, 18.53 | 14.900 | 26.4, 4.4, 76.7, 28.6, 19.2 s |
| 24 GiB | whole, 22.54 | 2.266 | 25.2, 1.8, 72.8, 24.2, 14.4 s |
| 12 GiB, the largest edit (a 1536x896 scene) and Generate (1280x704, four actors), one LoRA | offloaded, 10.34 | 6.611 | edit 32.1, Generate 28.1 s |
| the same, 24 GiB | offloaded, 22.34 (other programs had taken more) | 18.611 | 30.3, 28.3 s |
| the same, 24.19 GiB (the cap set so that klein just fits whole) | whole, 22.53 | 1.789 (edit), 1.567 (Generate) | 26.4, 20.0 s |
| 12 GiB, the card made unreadable to the app and klein | offloaded, limit 3.28 | 6.775 | edit 27.5, next segment 75.0 s |
| not capped (32 GB) | whole beside the worker, 27.66 | 7.385 | edit 23.2, next segment 29.6 s |

Every picture and video was the same bit for bit as the earlier code's with the same inputs (W60's records): the opening
`40f16aaf...`, the continuation after the edit `1b2d7fcc...`, the edits `a7d8f13e...` and `9817e607...`, Generate
`74c8827f...` and Fit `1cc1d091...`, at every cap and offloaded or whole. The largest edit and Generate were the same
three times (`10554d56...`, `dff2a6bc...`). The references recorded in ADRs 0026 to 0029 could not be rebuilt, their
inputs being unavailable.

**On a larger card klein stays loaded between pictures, and through a segment when the render fits beside it.** Right
before a render `make_room` keeps it only when the free memory covers the render and the headroom: 8.2 + 1.5 = **9.7
GiB** for as many pixels as 768x448 or fewer, and 16.0 + 1.5 = **17.5 GiB** for more, each with 2.6 more when no worker
serves the render's bundle (**12.3** and **20.1**). Otherwise it is released first, and the next picture loads it again.
In the uncapped run above klein loaded beside the worker for the edit, and 12.08 GiB was free then. The figure was 11.3
at the time, so 12.8 was needed and klein was released before the next segment; with 8.2 it stays (*derived, not run
again*).

*Derived, not run:* the reading before this decision (total minus used) shows 0.41 GiB more than the correct one, so the
two decide differently when the correct one shows at least 9.29 and less than 9.70 GiB: the earlier one would keep
klein, the correct one releases it. In that run other programs used 31.84 - 30.19 - 0.41 (the reserve) = 1.25 GiB
(nvidia-smi's `memory.used`), the worker took 30.19 - 27.66 = 2.53 and idle klein 27.66 - 12.08 = 15.58 (14.96
reserved and the 0.62 context). So free = 31.84 - 0.41 - 2.53 - 15.58 = 13.32 less what other programs use, and the two
differ when those use **about 3.6 to 4.0 GiB**. This takes the same worker, klein and reserve as in that run, and
rounded figures.

**The render's figure, 8.2 GiB (re-measured on 2026-12-04, replacing 11.3).** 11.3 was the hold smoke H1's first render
peak beside klein (27.98 GiB) less the card's use with klein idle before it (16.68). Its samples were not kept, and the
records disagreed on whether that starting figure held the idle worker. The same device-wide measurement was made again
on the RTX 5090, uncapped, with other programs using about 1.3 GiB, on renders made for the predicted-length measurement
anyway. The card's use was read every 250 ms (nvidia-smi, H1's way) and every 20 ms (NVML); both gave the same rises.
There were 34 GPU turns at 768x448: 12 at the predicted length (64-104 frames, the director on) and 22 at 20 s (480
frames, the same prompts sent direct), all openings from a picture, official files, no LoRA, no keyframe guide, neither
klein nor the test cap. Each turn's peak came in the prompt's encoding (in the length prediction, or at the start of a
render when predicting is off), the same at 3 s and at 20 s; the denoising and the decoding stayed below it. Above the
card's use right before the turn:

| The worker at the turn's start | `make_room` counts | Measured, GiB |
|---|---|---|
| idle, it has rendered | the figure | at most 6.63 (median 6.01, 31 turns) |
| none: the turn starts it | the figure + 2.6 | 8.62 (3 turns) |
| serving the bundle, not rendered yet (its 0.44-0.45 GiB context only) | the figure | 8.17-8.18 (the same 3 turns, from the context) |

8.2 covers all three; the 1.5 GiB headroom is unchanged. klein beside the worker was not run: nothing in the worker
sizes its work by what is free on the card (upstream's free-memory-sized decode tiling is for a diffusion VAE, and the
installed VAE is the convolutional one; torch's own free reading leaves other processes out here anyway), so klein does
not change what the worker takes. Not measured: LoRAs, keyframe guides and smaller sizes (longer and larger renders
without klein: below).

**The larger sizes' figure, 16.0 GiB (measured on 2026-12-04, replacing 15.3).** 15.3 was derived, not measured: R1's
1536x896 reservation (12.4) with about 0.9 for the context and the cold margin seen at 768x448 (1.9). It covers every
size above 768x448, so it was measured at the largest, 1536x896, at the longest length, 20 s (480 frames, predicting
off), by the same method as 8.2: two runs of three openings from a picture each, the prompts sent direct, official
files, no LoRA, no keyframe guide, neither klein nor the test cap, other programs using about 1.4 GiB. The peak came in
the second denoising stage (96-137 s into a turn of 196-238 s), not in the encoding as at 768x448. The two samplers
agreed to 0.001 GiB, and the two runs gave the same figures:

| The worker at the turn's start | `make_room` counts | Measured, GiB |
|---|---|---|
| idle, it has rendered | the figure | 15.92 (4 turns, all equal) |
| none: the turn starts it | the figure + 2.6 | 15.98 (2 turns) |
| serving the bundle, not rendered yet (its 0.42-0.44 GiB context only) | the figure | 15.54-15.56 (the same 2 turns) |

The idle worker's own 2.53 GiB is not reused by the next render, so a warm turn rises as much as a cold one. 16.0 covers
all three, and the need beside klein is 17.5 (20.1 when the turn starts a worker); the 1.5 GiB headroom is unchanged.
Not measured: 1024x576 and 1280x704 (the same figure covers them), shorter lengths at 1536x896, LoRAs and keyframe
guides.

**The video renders' memory.** They have no 1.5 GiB headroom, so their check is that the new code leaves at most
0.1 GiB less free than the old (f5e695f) at each phase's peak. The first comparison missed at every cap, by
0.177-0.193 GiB: the other programs on the PC used 0.176-0.192 GiB more when the new runs started. Paired runs then
replaced those references (old, then new, back to back, each from its own clone; a pair counts only when the two
starting points differ by at most 0.05 GiB; the first valid pair decides). All five first pairs (no cap, 12, 16, 20 and
24 GiB) were valid and passed: equal starting points (1.660 GiB) and the same free memory in both phases to 0.001 GiB,
and every run's two videos were the same. At 12 GiB the corrected worker limit was 9.17 GiB there (10.45 before), and 9.88 in
the app's runs, where nothing else of the test ran; this limit exists only under the test cap.

The video model's own use, above what other programs held, was at most **9.16 GiB** (768x448, 5 s, a warm worker; 8.62
for its first render). At 12 GiB other programs' use comes out of the same 12 GiB: a warm continuation left about
1.37 GiB beside 1.47 of other use and 1.18 beside 1.66 (both without the test's own reader), so a 12 GB card has less
room than the cap suggests as soon as more programs use it.

**Longer and larger renders (W64, 2026-12-01).** Measured on the same capped 5090, never on a real smaller card: official
FP8 files, no LoRA, neither klein nor the director loaded, the worker keeping all its parts, one run each with one pair of
prompts. Other programs used 1.657 GiB (NVML's use, the driver's 0.41 reserve included). The samples came about every
31 ms (the plan said 20), so shorter peaks can have been missed, and Windows' shared GPU memory was not sampled. Every
render kept the app's 1800 s limit and completed. Nothing ran out of memory, so what the app does when a render does was
read from its code, not seen.

| Measured (device-wide peaks in GiB; the time is the render call's, information only) | Peak | Left under the cap | Above other use | Time |
|---|---|---|---|---|
| 12 GiB cap, 768x448, an opening: 481 frames rendered, 480 published (20 s) | 10.278 | 1.722 | 8.62 | 96.9 s with the load |
| the same run, a warm continuation: 481 rendered, 456 published (19 s) | 10.817 | 1.183 | 9.16 | 46.8 s |
| 30.3 GiB cap, 1536x896, an opening: 481 rendered, 480 published (20 s) | 17.434 | 12.866 | 15.777 | 232.2 s with the load |

* *At 768x448* both peaks came in the embeddings processor, at the end of the prompt's encoding, not in the denoising or
  the decoding. What they took above other use is what the 5 s renders took, so 20 s did not raise the overall peak.
  The 5 s runs have no figures per phase to compare with.
* *At 1536x896* the peak came in the second denoising stage. Torch's own peak was 12.07 GiB allocated and 15.15 reserved.
  That run was not short of memory, so 17.434 is what it took, not a minimum.
* *Derived, not run:* with the same other use that size and length needs more than 12.07 + 0.62 (the context) + 1.66 =
  **14.35 GiB**. That is necessary, not sufficient: a 12 GB card is below it, and a 16 GB card was not shown to work.
  Neither was run at that size, nor was a continuation there or any size between the two.
* *RAM and commit at 1536x896* are in ADR 0027 (note of 2026-12-01, W64). No threshold or constant changed.

**Open: a render that does not fit a real card.** Only the test cap limits the video worker's allocator. Without it
nobody tested what happens when a render does not fit: a clean out-of-memory error, or the driver going on in shared GPU
memory, with more host RAM in use. The limit stays for tests only for now: the owner prefers a slow result to none on
small cards.

### Consequences

* Good: the decisions and limits count every process, and the 24 GiB case no longer needs more than the card.
* Good: a 24 GB card gets a picture whatever other programs use, whole or offloaded, as a 20 GB card did.
* Good: one rule for klein alone (edits, Generate, Fit), in one place, for a further way to be added to.
* Good: a process that cannot be ended can no longer get another model beside it, and needs no app restart once gone.
* Bad: on a card below 25.1 GiB each swap costs a reload of the video model: the next segment took 73-77 s instead of
  about 30. The owner accepts that cost.
* Bad: a picture of a size larger than measured, or with other LoRAs, may need more than 21.0 or 3.9 GiB.
* Bad: each decision runs nvidia-smi (a short child process).
* Neutral: several GPUs and an unreadable card are covered by tests and the one unreadable run above; no PC with
  several GPUs was tested. The larger-card fallback and the parts' release beside a larger card are unit-tested only.

### Confirmation

`tests/unit/test_card_memory.py` (the reading, the several-GPU match, the boundaries just below, at and above each
limit, the context counted once, the allocator limits, the swaps in both directions, no pointless stop, late or missing
memory, the unreadable card, the preload, the training and background checks; its first four cases failed on f5e695f,
and its case of klein kept beside a warm worker at the measured 12.08 GiB free failed on c13b136, with 11.3);
`tests/unit/test_stuck_processes.py` (a process that cannot be ended, before every load; its first ten cases failed on
the first version of this decision); `tests/unit/test_stuck_training.py` (a training's process, however its step ends,
before every load) and `tests/unit/test_gpu_hold.py` (the two races, for a training, Generate and Fit): the 25 cases
written first, for the three gaps and the runners' deadlock (ADR 0023), failed on f35a9e8;
`tests/unit/test_training_card.py` (Train's card check, its place and its locks; what it refuses was not refused on
3d03ad1);
`tests/unit/test_small_cards.py`, `tests/unit/test_end_hold.py`,
`tests/unit/test_gpu_client_locks.py` (its cases of a slow end failed on 3d03ad1), `tests/unit/test_memory_budget.py`, `tests/unit/test_doctor.py`,
`tests/contract/test_childproc_tree.py`, `tests/contract/test_browser_model_swap.py` (the real page and the real
worker process in fake mode: the video model unloading, the picture, the next segment). The GPU runs above (evidence
kept outside the repository; the figures are cited in the code).

## More Information

This record replaces ADR 0026's residency and refusal rules and ADR 0029's order of making room for an edit, and
corrects their measurements (both have dated notes). ADR 0028's release of the worker's parts now applies to larger
cards only. ADR 0027's memory table and ADR 0023's one owner are unchanged; the owner now also decides how a picture
finds room (`GpuOwner.make_picture`) and checks for processes left behind. ADR 0030's step that released klein before a
fill is gone: no offloaded klein can be beside a worker. ADR 0004 (the image model's exception on the GPU).
`docs/architecture.html` "Resident inference services and GPU memory custody", "Keyframe directions" and "Licence,
fixtures and smaller cards"; README "Smaller cards" and "Smaller PCs".
