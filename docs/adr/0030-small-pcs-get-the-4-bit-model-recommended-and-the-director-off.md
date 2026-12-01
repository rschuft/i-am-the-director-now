---
status: accepted
date: 2026-11-30
decision-makers: the project owner
---

# On a PC with little memory the 4-bit video model is recommended, and on a very small one the director is off until used

## Context and Problem Statement

ADRs 0027 to 0029 state what the app needs of the computer's memory, run the video and image models lean where it is
short, and refuse a load in plain words below that. A PC below even the lean way of the default (FP8) video model was
told so only when a render was refused, and the director (llama.cpp, up to 3.6 GiB) was loaded at every launch, whatever
its switch said. The project owner (2026-11-30), on recommending the 4-bit (NVFP4) model on low-RAM PCs: "yes to 4, for
extremely small machines maybe recommend that they turn the director off and start it off for those machines."

## Decision Drivers

* FP8 stays the default and a 4-bit file stays the user's pick (ADR 0016): advice only, nothing switched automatically.
* "Off" must mean that the director's memory is not taken, or the advice is not true.
* Larger PCs behave exactly as before. A choice the user made always wins; the director can always be turned on.
* No text promises that a small PC will work: the thresholds are derived, and no real low-RAM PC was tested.
* The page asks the code that enforces a rule; it holds no threshold of its own.

## Considered Options

For the director's memory:

* **Started by its first use** (chosen): the launch selects the director and checks its files but starts nothing; what
  needs it starts it through W17's adoption (the start after a download).
* **Off in the page only**: no change to the launch, and no memory saved, so the advice would be false.
* **An unstarted llama.cpp server, started by its first request**: smaller, but an override that fails its startup
  check would no longer fall back to the default director (the fallback is part of the service's start).
* **Unloaded again when the switch goes off**: the switch is a choice of this browser per submission, so the server has
  nothing to act on, and captions need the director whatever the switch says. Not built; the page says that the
  director stays loaded until the app closes.

For where the switch's default comes from: the server (`GET /api/page-rules`, chosen), not a threshold in the page.

## Decision Outcome

Chosen: two derived thresholds in `host_memory.py`, advice, and a director started by its first use.

* **The thresholds** (total RAM as Windows reports it; below, not at, the figure):
  * Both are the same sum over the table (`host_memory._ram_beside_director`): Windows and the PC's other programs
    12.3 + the lean worker's need + the 6.0 floor + the director 3.6. The worker's need and the floor are what the check
    before a load compares (`video_need`), so the advice and that check agree.
  * **4-bit recommendation**: `RAM_LEAN_GIB`, with the lean FP8 need of 24.1: 46.0 GiB. It is also the doctor's limit.
    ADR 0028 had 43.6, from the app's one measured peak; up to 46.0 a load could be refused although nothing had been
    recommended. No image model is in the sum, and the doctor no longer names it there.
  * **Director off**: `RAM_DIRECTOR_GIB`, with the lean NVFP4 need of 17.5: 39.4 GiB. Nothing is counted twice: the
    director's figure is the fall in available RAM from the run's start to just before the worker started, the worker's
    the fall from there. The director's figure includes the app's own process, so turning it off gives back somewhat less than 3.6. A 32 GB PC is below it, a
    48 GB PC is not. Without the director the sum is 35.8; below that even the 4-bit model fits only with other
    programs closed, and the texts say so.
* **The 4-bit recommendation** (`host_memory.four_bit_advice`, `models_in_use.four_bit_recommendation`), under the
  Model file list in Settings > Models > Video: the PC's memory, what each model needs available to load (24 and 30 GB,
  the lean needs of ADR 0028) and the cost: "Videos made with it look different and take longer to make." Its one action
  is the optional download when no 4-bit file is there, else a button that picks one (the official file, which the
  figures were measured with, before any other). Not shown when a 4-bit file is picked, when the memory cannot be
  read, or when the LoRAs that are on would make the 4-bit model need as much as the default: their run-time factors
  (ADR 0016) are added to its need. No figure is given for the slower renders; none was recorded.
* **The refusal** (`HostMemoryError`) already named the 4-bit model when RAM was short. It now compares the lean 4-bit
  need, adds the LoRAs' factors, and names it when commit is short too.
* **The director** (`ServiceDirector`, `SceneRuntime.start_deferred_director`): below the threshold the launch selects
  the director (its files are checked, as always) and keeps `director_deferred`. Every call that needs it goes
  through one method, which starts it on the calling thread, before the request's own time limit, as a launch does (an
  override that fails its check falls back to the default). Needs that come together share that start; a start that
  fails is said plainly and the next need tries again. What needs it: a direction, redo, Retry or opening with words
  and the director on, its split, a directed end-picture description or preview, a suggested movement, a caption of a
  Cast photo and a training's descriptions. What does not: anything sent with the director off, a scene opened from its
  picture alone, a caption drafted before. A Cast photo drafts its caption by itself, so adding one loads the
  director even when its switch is off. Once loaded it stays until the app closes.
* **The switch**: the stored choice ("on" or "off", `localStorage`) always wins; without one the server's default
  applies (`director.default_on`), in the direction bar, the starting image's panel, the storyboards and a redo alike
  (`web/src/directorSwitch.ts`, their one state). Only a click is stored. Until the server has answered, a page without a
  stored choice shows nothing that uses the switch, so it never flips and nothing can be sent with the wrong default; a
  failed answer is asked for again at the next state. When storage is blocked, the default applies and a click holds
  for the page. On such a PC one line beside the main switch says why it is off and that it can be turned on, or, while
  it is on, what it takes; a user's own off shows no line.
* **The doctor**: below 46.0 GiB its fix recommends the 4-bit model with its cost (it does not read the picks, so it
  says "unless you use it already"); below 39.4 it says that the director starts off, why, and what off changes; below
  35.8 that even the 4-bit model then needs other programs closed.
* **The hand-over** (a gap read in W58, reproduced here). `GpuOwner.make_room` releases an offloaded klein before a
  worker *starts*. A worker that runs but has not filled its weights (after a crash restart, say) got no such release,
  so klein's 17.9 GiB counted against its first fill: on the reference PC's reading, 28.1 GiB available was refused
  (30.1 needed) where 46.0 without klein loads full. When the load would be refused, or run lean on a PC large enough
  for full, `GpuOwner.check_video_memory` now releases a resident offloaded klein, reads the memory again and then
  decides; its record says so. Otherwise klein stays.

### Consequences

* Good: a PC too small for the default model is told before a render is refused, with the cost and the action.
* Good: on a very small PC up to 3.6 GiB stays free for the video model until the director is needed.
* Good: larger PCs are unchanged: the director starts at launch, and the switch starts on.
* Bad: on a very small PC the first directed request waits for the director to start, and a director that cannot start
  is found out then, not at launch; the launch record names the director it selected, not one that ran.
* Bad: turning the director off does not unload one that is already loaded: that takes an app restart.
* Neutral: `RAM_RECOMMENDED_GIB` (52.1) keeps its rule from the app's measured peak: the same sum with the full FP8
  need (32.7) is 54.6, but between the two the app only runs lean, and no load is refused for that.
* Neutral: everything here is derived or tested with injected readings; a real PC below 48 GB was not tested.

### Confirmation

`tests/unit/test_low_memory.py` (each threshold at, below and above; the 4-bit one against the load check, both ways;
unreadable memory; a 4-bit file picked; LoRAs; the refusals; the launch starting the director or not; what loads a deferred director, and what does not);
two tests of the hand-over, removed by ADR 0031;
`web/src/directorSwitch.test.ts` (every stored value with both defaults, no storage); and
`tests/contract/test_browser_low_memory.py` (the real page: a large PC, the recommendation up to the download question,
the pick, the switch kept over reloads, a late or failed answer). The director was a stand-in throughout.

## More Information

Note (2026-11-30, ADR 0031): "The hand-over" above is gone. Klein loads offloaded only while no worker runs, and is
released before any worker starts, so the step could never run; its two tests went with it. The thresholds are
unchanged.

ADR 0016 (the 4-bit file is a pick), ADR 0017 (models loaded when needed; this record changes when a small PC's
launch loads the director), ADR 0027 (the table, and the later work it lists), ADR 0028 (the lean video model), ADR 0029
(the lean image model). `docs/architecture.html` "Resident inference services and GPU memory custody"; README "Smaller
PCs".
