# I Am the Director Now

A local video director for Windows. Give it a starting image, then type what happens next. Each
direction becomes a short segment (2-20 s, as long as its action, with sound) that continues exactly
where the last one ended, so the scene grows into one continuous movie while it plays.

A small CPU director (Gemma 4 E2B via llama.cpp) turns your words into a detailed prompt; the official
LTX-2.5 pipeline renders video and audio on the GPU. The director sees the last frame, keeps a description of
the scene (who is in it, how they look, the place and the light) and decides the whole prompt itself: it
brings people in, changes a look or the light, or moves the camera only when your words ask for it. Everything runs on your PC, and the web page is
served on `127.0.0.1` only.

**One person per PC.** The app assumes the PC is used by one person: it accepts no connection from another computer,
but any other program running on this PC (under any account) can reach the local page and use the app as you.

## What you need

The app runs on one Windows PC with one NVIDIA graphics card. It has been verified on one machine only: Windows 11 x64,
an NVIDIA GeForce RTX 5090 (32 GB, driver 616.64), 64 GB of RAM (61.6 GiB as Windows reports it). Everything else below is what the code and the pinned
packages require, or what a measurement showed; where nothing was measured it says *untested*.

**Required**

| | |
|---|---|
| OS | Windows x64 (verified: Windows 11). Setup uses the Windows Python launcher `py`, and `uv.lock` is resolved for Windows x64 only |
| GPU | An NVIDIA card with CUDA. The app's PyTorch build (2.13.0 with CUDA 13.2) carries code for compute capability 7.5 to 12.0 (Turing, RTX 20 series, and newer); CUDA 13 no longer supports older cards. Only the RTX 5090 (12.0) is verified; other generations are *untested* |
| GPU driver | An NVIDIA driver of the R580 branch or newer: the minimum NVIDIA lists for CUDA 13.x applications (CUDA 13.2 release notes, "minor version compatibility"). No CUDA toolkit is needed: the CUDA runtime comes with PyTorch |
| Video memory | 32 GB verified. A measurement capped the 32 GB card's memory for the app (*Smaller cards* below; no real smaller card was tested): video at 768x448 rendered with 12 GiB, and pictures were made with 12 GiB, more slowly. A card with less than 25.1 GiB of memory, so every 24 GB card too, holds one of the two models at a time |
| RAM | 64 GB recommended (measured on 61.6 GiB); 48 GB works, more slowly (*Smaller PCs* below). The video model keeps 26.6 GiB of weights locked in RAM once loaded and takes up to 31.9 GiB while it works (23.5 GiB with the optional 4-bit model file); the director 3.6 GiB. At its peak the app used 33.8 GiB beside Windows, so below 52 GiB of RAM, or with less than 38.7 GiB available at the moment (the 6 GiB it keeps free included), the app runs the video model the lean way: it keeps 18.1 GiB locked and needs 30.1 GiB available (23.5 GiB with the 4-bit file). Below that it says so and does not load the video model: on a 32 GB PC the default video model does not load; below 46 GiB of RAM the app recommends the 4-bit file, and below 39.4 GiB (both derived, not tested on such PCs) the director starts off. Windows also counts the models' video memory against RAM plus the page file (the commit limit): the app commits up to 60.3 GiB at its peak, so the doctor warns when RAM plus the page file is below 82.9 GiB and Windows does not manage the page file's size |
| Disk | About 80 GB for the default download: the models 75.7 GB (the director 4.2 GB, LTX-2.5 71.1 GB, the segment-length model, BiRefNet 0.4 GB, the face detector) and `.venv` 3.6 GB. The optional models add up to 76.8 GB more (the image model 16 GB with its outpaint LoRA, the LoRA training transformer 42 GB, the NVFP4 transformer 18.7 GB). Scenes are kept under 2 GiB. The doctor and *Settings* → *Storage* show the real numbers |
| PowerShell | PowerShell 7 (`pwsh`); the scripts require it |
| Git | On `PATH` (setup checks out the pinned LTX-2 source) |
| Python | 64-bit CPython 3.12 as `py -3.12` (`py install 3.12`; 3.12.10 is verified) |
| Node.js | 24 with npm (24.19.0 is verified), only to build the page during setup |
| FFmpeg | Nothing to install: setup uses an FFmpeg 8.0.1 full build already on this PC, or downloads the pinned one (235 MB) into `.local\tools\ffmpeg` and checks it |
| Internet | For setup and for the model downloads |
| Hugging Face account | For the gated models (LTX-2.5 and the parts made from it): a free account and their license accepted. The app asks for both when it first needs them |
| Browser | Microsoft Edge or another current browser that plays H.264/AAC |

**Not supported**

- **Linux and macOS.** Setup stops: `py -3.12` is the Windows Python launcher, and `uv sync --locked` refuses a
  platform `uv.lock` was not resolved for (it is resolved for Windows x64 only).
- **AMD and Intel graphics cards.** The app's PyTorch build is CUDA-only: the doctor's `gpu` check fails without an
  NVIDIA driver (`nvidia-smi not found`), and the video worker refuses to start without CUDA ("CUDA is not available to
  the GPU worker").

**Smaller cards.** A card with less than 25.1 GiB of memory (what the image model whole, the video model and the 1.5 GiB
kept free need together), so every 24 GB card too, holds one model at a time: for a new picture the video model is
unloaded, and for the next segment the image model is unloaded and the video model loads again. Several pictures in a
row need that only once. The page says when it happens. On a larger card the image model loads whole beside the video
model when 22.5 GiB is free; otherwise the video model makes room for it. There the image model stays loaded between
pictures, but it is unloaded before a segment when the card has less free memory than the app counts for one, and the
next picture loads it again: 12.8 GiB up to 768x448 and 16.8 GiB for larger sizes (15.4 and 19.4 when the video model
the segment needs is not running). In the one 32 GB run that was measured (768x448), 12.08 GiB was free after the
picture, so the image model was unloaded before the next segment. Alone on the card, the image model (FLUX.2
[klein]) needs the same 22.5 GiB to load whole. Otherwise it is loaded in parts: its weights stay in the computer's memory
and each layer goes to the card while it runs, which is slower but makes the same picture (bit for bit, measured) and
needs 5.4 GiB free (the app says about 6 GB). When the computer is short of memory, the part that reads the words stays
on disk too (*Smaller PCs* below).

Every result for a smaller card below comes from an RTX 5090 whose memory the app was told to use less of (a test
setting): **no real smaller card was tested**, and a capped 5090 is not a slower card. Each run was an opening, one
end-picture edit (new words, then the same words again) and a continuation that ends on it (768x448, 5 s each), then one
*Generate* and one *Fit* (outpaint):

| Card memory (capped) | Opening and continuation | End-picture edit | *Generate* / *Fit* |
|---|---|---|---|
| 32 GB (not capped) | rendered; a continuation in 28-30 s | made beside the video model in 23 s | not repeated (24 s / 12 s in an earlier measurement) |
| 24 GiB | rendered, the same video bit for bit | made whole in 25 s, the video model unloaded first; the same words again 1.8 s. The next segment took 73 s | made whole in 24 s / 14 s |
| 20 GiB | rendered, the same video bit for bit | made in parts in 26 s, the video model unloaded first; the same words again 4.4 s. The next segment took 77 s | made in parts in 29 s / 19 s |
| 16 GiB | rendered, the same video bit for bit | made in parts in 27 s, the video model unloaded first; the same words again 4.5 s. The next segment took 77 s | made in parts in 28 s / 19 s |
| 12 GiB | rendered, the same video bit for bit; the video model left little room, see below | made in parts in 26 s, the video model unloaded first; the same words again 4-5 s. The next segment took 76-77 s | made in parts in 27 s / 19 s |

The pictures were the same bit for bit at every size, whole or in parts, and image work always left at least 1.5 GiB of
the capped card free. The largest edit (a 1536x896 scene) and *Generate* (1280x704, four actors), with one LoRA of the
app's own test, were measured at 12 GiB (in parts), at 24 GiB (in parts: other programs used a little more then) and
just where the whole model fits, at 24.2 GiB (1.6 GiB left); other LoRAs may need more. On a 24 GB card other programs
therefore decide whether a picture is made whole or in parts. Before, at 24 GB the app loaded the image model whole
beside the video model. The two together are calculated to need more than 24 GiB; that was never run.

**The video model on a small card.** At 768x448 (5 s) it used at most 9.2 GiB more than other programs did (8.6 GiB for
the first segment after it loads). Everything else that uses the card takes its share of the same memory: at 12 GiB, the
video model alone left 1.2-1.4 GiB free, beside 1.5-1.7 GiB of other use. That is a capped card, not a real one, and the
app keeps no reserve beside the video model.

Longer and larger segments were measured once each, on the same capped 5090 (no LoRA, no image model, beside 1.7 GiB of
other use). At 768x448 under 12 GiB, a 20 s opening left 1.7 GiB and the 19 s segment after it 1.2. That is what the
5 s segments used: the most memory is needed while the model reads the words, so a shorter segment would not have used
less there. At 1536x896 a 20 s opening used 17.4 GiB of the card at its peak, other programs included, with memory to
spare, so it may manage with less. It needs more than 14.4 GiB (calculated, not run): too much for a 12 GB card, and
nothing shows that a 16 GB card is enough. The sizes between these two, longer segments at them and a 1536x896
continuation are *untested*. So is what a real card does when a segment does not fit. It may stop with *The GPU ran out
of memory* (see *Troubleshooting*), or the NVIDIA driver may go on in the computer's memory.

While a picture is made, its status line says when the video model is unloaded for it and when the card is small ("this
card is small, so it takes longer"). If the image model could not load even without the video model (other programs use
the card, or the computer's memory is short), the picture is refused in plain words and the video model stays loaded; a
card with less than about 6 GB of memory is refused outright. When the card's free memory cannot be read, the app treats
the card as small and makes pictures in parts. If a model cannot be unloaded, nothing else loads beside it and the app
says so; it tries again at the next attempt. LoRA training needs 28 GB of free video memory. On a card with less memory
than that, or when the card's memory cannot be read, *Train* says so at once, before it asks to download anything or
unloads a model. On a larger card it checks what is free once the other models are unloaded.

**Smaller PCs (less RAM).** The video model's transformer is used at every step of a render; its other parts (the one
that turns the words into what the model reads, the video encoder, the upscaler and the decoders) only briefly. On a PC
with less than 52 GiB of RAM, or with less than 38.7 GiB available when the video model loads, the app runs it the lean
way: it keeps only the transformer locked in RAM (18.1 GiB instead of 26.6) and reads the other parts from disk when
they are used. Measured on the reference PC (made to look like a 32 GB PC to the app's memory check): the same video,
bit for bit, about 0.5-0.7 s more per segment, and 3.5-6 s more for a segment with new words (the words' part, 5.9 GB,
read again; more with a slow disk or a cold file cache). With 48 GB (47.6 GiB) the default video model loads this way
(it needs 30.1 GiB available); with 32 GB it does not (the 4-bit model file needs 23.5 GiB). The doctor says which
way this PC runs.

Below 46 GiB of RAM (what Windows, the default video model run the lean way and the director need together), *Settings* >
*Models* > *Video* recommends the optional 4-bit model file with a download button,
or a button that picks it once it is there; nothing is picked for you. It needs less memory, but its videos look
different and take longer to make, and the LoRAs that are on add to what it needs (when they would make it need as much
as the default file, it is not recommended). Below 39.4 GiB (what Windows, the 4-bit model and the director need
together) the director's switch starts off, and your words go to the video model as typed, unless you turn it on;
your choice is kept in this browser. There the director is loaded only when something needs it: a direction, opening,
redo or end picture with the director on, a suggested movement, a training's descriptions, or the caption of a Cast
photo (drafted when you add one, also with the switch off). It takes up to 3.6 GiB from then until the app closes:
turning it off does not unload it, restarting the app does. Below about 35.8 GiB even the 4-bit model without the
director fits only with other programs closed. These limits are derived from the reference PC's measurements; no PC
with so little memory was tested, so a 32 GB PC may still not load the video model (the app says so).

When the image model is loaded in parts, its weights are in the computer's memory too: all of them (23.9 GiB available needed,
the 6 GiB the app keeps free included) on a PC with at least 52 GiB of RAM when that much is available. Otherwise it
runs the lean way: the part that reads the words (7.5 GiB) stays on disk and is read when the words are new, so it needs
16.6 GiB available (a little more with your own image LoRAs). Measured: the same pictures, bit for bit; the same words
again take 3.5-3.8 s instead of 4.4-5.0, new words 5.2-5.8 s instead of 4.3-4.7 (more with a slow disk). In parts it
only loads with the video model unloaded, as for *Generate* and *Fit* on every card, so it needs only the image model's
memory: on a 32 GB PC these work when 16.6 GiB is available, otherwise close other programs (the app says how much it
needs). On a larger card the image model loads whole beside the video model, which needs 9 GiB available. Where that is
missing, a video model that keeps all its parts gives them back (8.5 GiB, about 1 s) and continues the lean way until it
next starts; only when that is not enough is it unloaded.

**What setup and the doctor check, and what you check.** Setup (`scripts\bootstrap.ps1`) first names everything that
is missing before it changes or downloads anything: `py -3.12` when `.venv` must be made, Git, and Node.js when the page
must be built. It verifies every download against its pinned SHA-256, runs `pip check`, and runs the doctor when it
changed something. The doctor
(`scripts\doctor.ps1`) checks Python (64-bit 3.12), that `.venv` matches `uv.lock`, the pinned tools, the page build,
the GPU (an NVIDIA driver, the name and memory of the card the app uses; on a smaller card it warns with what the app does there: the
image model loading in parts, the two models taking turns, or refusing to change pictures, and training that cannot run), the RAM (below 52 GiB it
says the video model runs the slower lean way, below 46 GiB that even that may not fit, with the 4-bit model as a way
out, and below 39.4 GiB that the director starts off), RAM plus the page file (it warns below 82.9 GiB unless Windows manages the page file), the disk space for the models still to download, the models and the port. Neither checks the Windows version, the
driver's version or the card's generation: check those yourself against the table above (`nvidia-smi` shows the driver
version).

## Install

Run everything from the clone root in PowerShell 7.

1. **Set up the environment:**

   ```powershell
   pwsh -NoProfile -File scripts\bootstrap.ps1
   ```

   It creates `.venv`, installs the pinned tools and packages, sets up FFmpeg and builds the page.
   FFmpeg: an 8.0.1 full build already on this PC (in `C:\tools\ffmpeg-8.0.1-full_build\bin`, on `PATH`, or
   the folder you pass with `-FFmpegDir <folder>`) is used; otherwise bootstrap downloads the pinned build,
   checks the download and both programs against their SHA-256 pins, and keeps it in `.local\tools\ffmpeg`.
   It is safe to run again; a re-run only checks. Never `pip install` into `.venv`: re-run bootstrap to
   repair it. `scripts\start.ps1` runs this step by itself whenever it is needed (see *Start and stop*).

2. **Download the models** (optional now; the app asks for what is missing):

   ```powershell
   pwsh -NoProfile -File scripts\bootstrap.ps1 -Models
   ```

   This fetches the director (about 4 GB), LTX-2.5 (about 71 GB), the duration head that sets each
   segment's length, BiRefNet (for LoRA training) and the Cast's face detector, and checks every file's
   size and SHA-256. Finished files are never downloaded again. LTX-2.5 is gated on Hugging Face: when
   this PC has no access yet, bootstrap says so and finishes anyway. Any other download that fails is
   reported too, and setup still finishes: the app asks for whatever is missing when it needs it (the
   director as well).

**Hugging Face sign-in and licenses are handled in the app.** You need no account to set up. When the first
scene needs the video model (or anything else needs a gated model: LTX-2.5, the duration head, the dev
transformer), the app asks to download it and shows each gated model's *Open license
page* button. After *Download* it checks the access first: if this PC is not signed in, it shows a field for a
Hugging Face access token (with a link to make one; read access is enough) and signs in with it; if the license
is not accepted yet, it says which one. *Check again* continues once it is fixed; nothing is downloaded before
that. *Settings* → *General* shows whether this PC is signed in, with *Sign in* and *Sign out*. The token is
kept by the Hugging Face library in its own per-user place, never in the clone, the app's data or its logs.

**Optional models.** You need not fetch any of them: whatever needs one asks first, then downloads, verifies and
goes ahead (see *Models the app downloads when something needs them* below). To fetch one ahead of time:

```powershell
.venv\Scripts\python.exe -I -m i_am_the_director_now.models fetch --bundle <name>
```

| `<name>` | What it adds | Size |
|---|---|---|
| `flux2-klein-4b` | Image model: *Generate*, *Fit* → *Outpaint*, *End pictures* (the storyboard's, and editing an *End picture*) | 16 GB |
| `flux2-klein-4b-outpaint` | The outpaint LoRA that makes *Fit* → *Outpaint* reliable | 76 MB |
| `ltx-dev-transformer` | The LTX-2.5 dev transformer actor LoRAs are trained from (gated) | 42 GB |
| `duration-head`, `birefnet`, `face-detector` | Automatic segment lengths (gated), background removal, the Cast's face boxes | 4 MB, 444 MB, 0.2 MB |

### Models the app downloads when something needs them

Every operation that needs a model that is not on disk asks once, with the same question: each model with its
size and the free space of its drive, and what *No* means. *Download* fetches and verifies it (the bar at the top
shows the model, the bytes and the percentage, with *Cancel*; after a failure, the reason and *Retry*), then the
operation goes ahead. *No* means that operation does not happen. One download runs at a time; scenes keep
rendering meanwhile; nothing half-downloaded is ever left in place, and nothing starts by itself after a restart.

| When | Model | Yes | No |
|---|---|---|---|
| A new scene starts (or a direction of a scene that never answered) | the length model (4 MB) | the scene (or the direction) starts after the download, with predicted lengths | this scene renders every segment at the longest length (Settings), and its notes say so; asked again at the next scene |
| *End picture…* → *Edit with the image model*, or a storyboard beat's end picture | FLUX.2 [klein] 4B (16 GB) | press *Edit* (or *Make the end picture*) again once it is there | no picture; *Upload* and *Pick a frame* still set one |
| *Generate*, or *Fit* → *Outpaint* | FLUX.2 [klein] 4B (+ its outpaint LoRA for Fit; BiRefNet for Generate with cut-out actors) | the picture is made after the download | no picture; *Fit* → *Blurred sides* needs no model |
| A Cast photo or a reference picture is added, the starting image's crop is proposed, or a new scene needs faces (its crop placed by face, its reference pictures) | the face detector (0.2 MB) | the waiting pictures get their face boxes, the crop is placed around the faces, the scene starts after the download | draw the boxes by hand; the crop is centred and you place it (asked once per launch) |
| The app restarted with directions waiting in a scene that never answered the length question | the length model (4 MB) | the waiting directions render after the download, with predicted lengths | they render at the longest length (Settings), and their notes say so |
| *Train LoRA* | the dev transformer, the training environment (about 80 MB of Python packages and the LTX-2 trainer, built once) and, for most Photo backgrounds, BiRefNet and the director | the training starts after the download | no training |
| A direction or a new scene with the director on, *Retry*, a Cast photo's caption (or *Draft again*) | the director's model (about 4 GB), when setup did not fetch it | the director starts on it (no restart) and what you asked for goes ahead; waiting captions are drafted | nothing that needs the director happens and the message says so; the director off still sends your words as typed |

## Start and stop

```powershell
pwsh -NoProfile -File scripts\start.ps1          # then open http://127.0.0.1:8765/
pwsh -NoProfile -File scripts\start.ps1 -Open    # ... and open it in the default browser
```

`-Port <n>` picks another port; `-NoOverrides` ignores
your own model files for one run. First `start.ps1` checks, locally and offline, whether the installation is
missing or out of date (a fresh clone, or after `git pull`). When everything is current it changes nothing and
contacts no network. Otherwise it runs setup (`scripts\bootstrap.ps1`, without the models: the app asks for those
when it needs them) and then starts. It changes nothing while the app or another program from the clone runs. If
something else is missing it says what fixes it and does not start.

The console prints `... is ready at http://127.0.0.1:8765/` once the director is ready: about 65 s on
the first start. The video model is not loaded until something needs it, so a first *Fit* or *Generate*
has the GPU and the memory to itself, and after a *Fit*, *Generate* or training the video
model is not loaded again until a segment needs it. The first segment of a run (and the first after a model switch)
loads the video model first: its progress says *loading the video model…* with the time so far, and that
segment takes about 40 s longer than the ones after it.

**Stop** with **Ctrl+C** in the console (it prints `Stopped.`), or close the console window. Everything
already made is kept; after a restart the scene plays again and the next direction continues it.

## Your first scene

1. **Add a starting image.** Choose a photo; the panel shows the part the scene keeps. Choose how it
   begins:
   - **Fill** (default): the photo is cut to the scene's shape around the faces. Drag (or use the arrow
     keys) to choose another part.
   - **Fit**: the whole photo, with the sides filled by **Blurred sides** or **Outpaint** (an image
     model paints them; *Fill again* tries another).
   - **Generate**: no photo; describe the picture and FLUX.2 [klein] makes it, with any actors you pick.
2. **Optionally describe the opening action** ("she sits down at the table"). It starts from your
   image and cannot change the place or the look. Leave it blank and the image itself opens the scene.
   With an action you may also set an **End picture** (the picture the opening ends on; see below).
   Press **Start scene**: the image, the action and the end picture go together.
3. **Direct.** Type what happens next as visible action ("she pours the wine") and press Enter or
   **Direct →**. The scene keeps playing while the next segment renders, and joins it without a gap.
4. **Keep typing.** Directions wait in a **queue** under the bar (up to eight) and render in the order
   you typed them. **Remove** takes one out; **Stop** clears every waiting direction (the segment being
   made still finishes). If a direction fails, the queue waits for you: **Retry** makes it again,
   **Remove** skips it. A direction cut off by a GPU worker crash runs again by itself.
5. **If the opening fails**, **Start again** opens a new scene from the same image, words and settings. If
   you made it from a storyboard, **Start again (3 beats)** continues the storyboard too.

**On the bar**

- **The direction box** takes several lines: Enter sends, Shift+Enter starts a new line.
- **Camera…** adds a camera sentence ("The camera slowly pushes in.") on its own line at the end of the
  box, to edit or keep. Adding an actor to *Cast in this scene* adds "<Name> walks into the scene.", and
  removing one "<Name> leaves the scene."; undo the change before sending and its line goes again, as
  long as you have not edited it. Nothing is sent until you send the direction.
- **Director on/off**: on, the director writes the prompt from your words; off, your words go to LTX as
  typed, their lines joined into one paragraph (a period added where a line has none). It starts on (off on a PC with
  less than 39.4 GiB of RAM, see *Smaller PCs*); your last choice is kept in this browser.
- **End picture…** (optional, under the box): the picture this segment ends on (its keyframe). Set it, then send
  it with your words in one *Direct*: the director sees both the last frame so far and the end picture, and the
  video renders toward it, ending on it. Four ways, in one small menu: **Edit with the image model** (FLUX.2
  [klein] edits the last frame so far, the starting image or this end picture from a short description, such
  as "she stands by the window"; *Redo* tries another seed, *Use* takes it), **Generate with the image
  model** (from words, at the scene's size), **Upload a picture**, and **Pick a frame** of any segment of
  the scene, or of a **Preview with the video model** (renders the typed action once from the real start,
  never published; it takes about as long as a segment). The thumbnail has *Change* and *Remove*; without
  one a direction renders as before. Describe in your words the movement that leads to the end picture
  ("she stands up, steps to the right of the rock and turns to the camera"): the video moves only as
  far as the words ask, and with little movement in them it stays put and the end picture fades in over
  the last second. An end picture picked from a preview of the same words ends naturally.
- **Storyboard** plans several segments ahead in pictures, then makes their video in one go (see [Storyboard](#storyboard) below).
- **New scene** starts over with another image.

**Under the picture**: Pause (or the space bar), Replay, the numbered segments, *Repeat scene* (the
whole scene loops while it grows) or *Repeat segment*, *Export scene* (one MP4, joined as the player
plays it), sound and full screen.

**Below the bar**

- **References**: up to five images of who is in the scene (four people and one background). Name
  them to use the names in directions; photos with the same name are one person. Add actors from the
  Cast here too. A change applies from the next segment.
  - **Adding a picture**: after *Choose image* the row shows the picture (its thumbnail and file name,
    and a note if it was reduced) before you press *Add*; *Choose another* picks a different one and
    *Cancel* empties the row without adding anything.
  - **Pick the person**: the face detector looks at each picture. With one face it is chosen at once;
    with several, the card shows the picture with a marker on each face ("Several people: pick the one
    this is for") and you click the person it is for. Until then the whole picture is used, so it never
    holds up a direction. With no face found, drag on the picture to draw a box around the person. The
    director then sees only that person. You can change the pick or the box later.
  - **Face & hair** (a switch beside each person's role, off by default: on each reference and each
    actor in the scene, and already when you add one or choose the new scene's references and actors):
    the director
    describes only the person's face, hair, age, build and glasses, never the picture's clothes (it looks
    at the whole person, so the age and build stay as they are). Their clothes then come from the scene itself or
    from your words. Use it when a reference's outfit should not come into the scene. With no face found in the
    picture it stays on and the card says so: the director still describes only the face and hair.
- **Scenes**: every scene you made. Earlier scenes can be watched and exported, not continued.
- **History**: each direction as typed, the prompt it rendered with, what happened, and the video model
  and your own model files (overrides, video LoRAs) the scene rendered on. From here you
  can **Redo** a segment (a new take; the latest freely, an earlier one keeping its start and end,
  experimental), switch takes, play from any segment, and **Delete** segments or entries. Every delete
  asks first and says what it frees.

## The Cast and LoRAs

**Cast** (top right) holds the people you reuse across scenes. Cast only people you have the right to
use: yourself, people who agreed, or fictional characters.

- **Add an actor** and **add photos**. The face detector proposes each crop; click the right face when
  there are several, or draw a box. The director drafts a caption for each crop; edit any of them.
- **Train LoRA** (at least 8 captioned photos; 15 or more with varied angles hold the identity
  better): trains an identity LoRA of the actor on this PC in about 19 minutes. Rendering pauses
  meanwhile. When done, the actor's scenes use it, and the Cast shows what it learned.
- **Photo backgrounds** (under Train LoRA; one setting for every actor): *Mask* (the default) teaches the LoRA
  the person and not the places in the photos. *Face and hair only* teaches it just the face and the hair, so the
  clothes in the photos do not come back in scenes. It needs a face found in each photo: a photo without one, or
  with a face too small, is left out (the panel says how many), and with fewer than 8 left Train asks for closer
  photos of the face. *Grey* and *Varied* replace the backgrounds; *Keep* trains the photos as they are.
- **The first training downloads its models, after asking.** When the dev transformer (42 GB) or, with
  any Photo backgrounds setting but *Keep*, BiRefNet is not downloaded yet, Train lists them with their sizes and
  the free space, and asks. *Download* fetches and verifies them (progress and Cancel where the training
  status appears; scenes keep rendering), then the training starts. *Cancel* downloads and trains
  nothing. Without enough free space there is no *Download*: free some (*Settings* → *Storage*) first.
- **Actors' photos for Generate**: *Cut out (the person on plain grey)*, the default, sends each actor's photos
  to *Generate* with the background removed (BiRefNet, asked for once); *Original photos* sends them as they are.
- **Delete actor** asks first, then deletes the actor, their photos and the LoRAs the app trained for them (one a
  render still uses goes as soon as it is let go). *LoRAs without an actor* with *Restore actor* lists only trained
  LoRAs whose actor records are gone (for example after the cast was cleared), never a deleted one; *Delete…* beside
  *Restore actor* asks the same way and deletes such a LoRA for good.
- An actor's LoRA is used only in the segments that actor is in. Its **strength** is set on the actor's card
  (a number field, -10 to 10 with up to 3 decimals, saved on Enter or when you leave it; *Reset* goes back to the
  LoRA's file or 1.00); it stays with the actor
  when the LoRA is retrained, and applies from the next segment. You can also drop your own LoRAs into
  the model folders; see [docs/models.md](docs/models.md). A LoRA you add without a role (a style LoRA, say) is a
  plain video LoRA: every render uses it while its switch is on, and it is no actor's.

## Storyboard

A storyboard lets you plan and check the story cheaply in pictures, then spend video time once, on a plan you
have already seen. It is a row of **beats**, like a comic strip: each beat is what happens (the movement words,
which the video model gets) and its **end picture** (the moment the beat ends on, made by the image model in
seconds once it is loaded).

- **Where**: *Storyboard* on the direction bar plans the current scene; *Storyboard…* in the starting-image
  panel plans a new scene from the image chosen there (it is used as the starting picture at once; while the
  storyboard is open, its beats are the opening's action, so that panel's own prompt and *Start scene* step aside).
- **Write, see, write the next**: the box at the end of the row has the focus and shows the picture the next beat
  starts from. Type what happens and press Enter: the beat is added and its end picture is made. With the director
  on, the director first writes how the beat ends ("Ends on: …", shown on the card) from the picture before it and
  your words, and the image model makes the picture from that; with the director off, your words describe the end
  picture and the card says so. You can type the next beat at once: its picture waits for the one before it.
- **Fix a beat**: *Try again* makes another end picture from the same "Ends on"; the arrows under a picture step
  back through the beat's last five pictures. Click the words to change them (Enter: a new "Ends on" and picture),
  or *Edit* beside "Ends on" to describe the end yourself. *Upload a picture* on the card uses a picture of your own
  (it joins the beat's pictures). *More* holds the other ways to set the end picture (edit with your own description,
  Generate, upload, pick a frame or a video-model preview frame), *Suggest the movement*, *Duplicate*, *Insert a beat
  after* and moving a beat earlier or later.
- **Changing the story**: when an earlier picture changes (or beats are inserted, moved or deleted), a later beat's
  picture made from the old one is marked on its card ("Made from …: remake it, or keep it"); it is never remade by
  itself, so a picture you liked is never thrown away. *Delete* can be undone right away (*Undo*, in the beat's place,
  has the keyboard focus; until the next change).
- **Make the video (n beats)** is its own step: it says what starts and about how long the video model takes per
  10 s of video on this PC, and sends nothing until you confirm. The beats go, in order, into the direction queue
  (a new scene starts with its opening and the other beats wait behind it, with the references and actors chosen in
  the starting-image panel); each beat's video ends on its end picture. *Make the video from here* (under *More*)
  sends one beat and the ones after it. Each beat starts from the real last frame of the segment before it, and the
  director writes its video prompt then, from the movement words. A beat is one segment: it is never split.
- **While it is made** each card says where its beat is ("In the video queue", "Video being made: about 20 s left",
  "Video made"). A beat that waits can still be edited or deleted; a beat being made cannot be changed, and a made
  one is duplicated to change it. When a beat's video fails, its card says what you can do then: *Retry* in the queue
  while directions wait behind it, or in the History when nothing waits; otherwise, make the video again. *Stop* is
  the queue's own button; after it the box for the next beat has the focus again, so you can go on writing.
- Made beats are segments in the History. *Redo segment N* on a made beat's card opens the same redo form as the
  History's (the words, the director switch, *Make a new take*). Redoing an earlier segment makes a new take of that
  segment only: the segments after it are not made again.
- A new starting picture replaces the scene: its segment being made, and the previews and end pictures made for it,
  stop (an end picture the image model is already making finishes and is thrown away). Pictures and previews for the
  new scene go on.
- A storyboard is kept when you close the app, until you clear it (*Clear the storyboard*) or delete its scene.

## Settings

- **General**: the render size for the next new scene (768×448 by default; larger is sharper and
  slower); *Segment length*: the *Longest segment* (2-20 s, 20 s by default) and *Predict length from
  the prompt* (on by default: each segment is as long as its action, up to the longest; off: every segment
  is the longest), both from the next segment (a longer segment takes longer to make; the director is told
  the length so it writes enough action); *Split directions into parts* (one segment per action, off
  by default); and **Show tips** (on by default): short hints under the controls on how to get the best
  results, such as describing the movement that leads to an end picture. Off hides them all; nothing else
  changes.
- **Models**: the **Video** tab shows the video model's choices first: one **Model file** dropdown (each file
  with whose it is, its format and size; *Automatic* first; "Saved · used from the next scene" after a change), a
  **Text encoder** dropdown when there is a choice, the chosen file's own notes, and **LoRAs with this model
  file** (a switch and a strength each; the switches are remembered per model file). Everything else (the other
  parts, paths, formats, rules) waits under **More**. Model files and switches apply from the next scene; a video
  LoRA's strength from the next segment (the video model reloads, so that segment starts later), an image LoRA's
  from the next image job. A `strength` in a LoRA's `manifest.toml` is only the fallback when none is set here.
- **Prompts**: edit the director's prompts; *Restore original* brings back the shipped text. The director
  works in two requests per direction (the prompt, then the scene description when something changed), so
  an edit of the director system prompt keeps its reply form's labels (`Changes:`, `Prompt:`, `People:`,
  `Place:`) and its `## Scene description task` section. A saved edit written for an earlier form is kept
  but not used: the card says so and shows it on request.
- **Storage**: what your work takes on disk, one sub-tab per kind, and its clean-ups (see
  [Storage and cleanup](#storage-and-cleanup)). Settings are configuration and are never listed there.

## Where files live

Nothing here is committed; `.venv\` and `.local\` are Git-ignored.

| Path | Contents |
|---|---|
| `.venv\` | The Python environment |
| `.local\tools\` | uv and llama.cpp |
| `.local\models\downloaded\` | The models the app fetched (never edit by hand) |
| `.local\models\overrides\` | Models and LoRAs you add yourself, and the LoRAs the app trained (`video\ltx-2.5\trained\`) |
| `.local\media\` | Scenes: videos, images, exports |
| `.local\data\state.sqlite3` | Scene history, the Cast's records and your settings |
| `.local\cast\` | The actors' photos and crops |
| `.local\training\` | LoRA training jobs and their results |
| `.local\config\` | Your prompt edits and FFmpeg's location |
| `.local\logs\` | `gpu-worker.log` and `director-llama-server.log` (a new file at each start), `imagegen.log` (the image model) and `training.log` (the trainer), each kept to 4 MiB plus four older files |

## Storage and cleanup

- **Scenes** are kept under a 2 GiB ceiling. The current scene, everything the player holds and the
  render in progress are always kept; older scenes' videos go first, oldest first, and their history
  stays. Cleanup never touches models, the Cast, training, settings or logs.
- **Settings → Storage** measures your work and what it leaves behind, one sub-tab per kind: *Actors &
  LoRAs*, *Scenes & history*, *Logs*, *Caches & leftovers*. Settings, prompt edits and models are
  configuration, not storage: Storage never lists them. Each clean-up lists what goes and the space it
  frees before you confirm: *Delete all actors*, *Remove retired LoRA versions*, *Delete history*,
  *Delete logs*, *Clear previews and caches*, *Remove finished trainings' leftovers*. An actor's current
  LoRA (outside *Delete all actors*) and anything in use are never removed.
- **Delete history** removes every scene with its directions, renders, end keyframes, exports and every
  uploaded picture, and gives the database's space back (the file shrinks). It waits while anything renders or
  is queued, and it also deletes any database backup an update left. What stays: your settings, and what
  another clean-up removes (the Cast, previews).
- **Delete all actors** also removes what the database still kept about them: their trainings' records and
  the caption drafts of their photos.
- **Delete** in Scenes or History removes those scenes or segments and frees their space at once.

## Update

Close the app (Ctrl+C in its console), then:

```powershell
git pull --ff-only
pwsh -NoProfile -File scripts\start.ps1
```

Updates happen only when you pull. The start finds what the update changed (the packages, the pinned tools, the
page) and runs setup for it before the app starts. A model whose pin the update changed is not fetched then: the app
asks for its new version when something needs it, as for a model that is not downloaded. A database change is applied
at the next start, after a backup next to the database (`state.sqlite3.v<N>-<time>.bak`). The app deletes that backup
by itself as soon as the changed database has started and passed its checks (it keeps it only when that start fails).
So go back to an older version only before you start the new one: an older version cannot open a database a newer one
changed.

## Troubleshooting

Run the doctor first. It changes nothing and prints one line per check with the fix:

```powershell
pwsh -NoProfile -File scripts\doctor.ps1          # -Deep also re-hashes the model files
```

| You see | Do this |
|---|---|
| `[bootstrap] Setup needs these first` | Install what it names, open a new console, then start again |
| `[start] Setup is needed first, but a program from this clone is running` | Close the app (Ctrl+C in its console) or the program it names, then start again |
| `[start] Setup did not finish` | Fix the problem setup printed above it, then start again |
| `WARN  models.ltx: ... not downloaded yet` | Nothing to do: start a scene and the app asks to download it, with the Hugging Face sign-in and the license in the app |
| `FAIL  port: 127.0.0.1:8765 is in use` | `scripts\start.ps1 -Port <another port>` |
| `WARN  port: the app ... is already running` | It is already open at that URL |
| `FAIL  venv-sync` or `FAIL  pip-check` | `.venv` was changed by hand: `scripts\bootstrap.ps1` restores it |
| `FAIL  web` | `scripts\bootstrap.ps1` |
| `FAIL  ffmpeg` | `scripts\bootstrap.ps1` (it downloads the pinned FFmpeg when none is on this PC), or `-FFmpegDir <folder>` for one you have |
| `WARN  models.director: ... not downloaded yet` | Nothing to do: the first direction, new scene or caption asks to download it |
| `WARN  models.training` | Only LoRA training needs it: the Cast downloads it the first time you train, after asking |
| `WARN  models.duration-head`, `models.face-detector`, `models.image` | Nothing to do: the app downloads each, after asking, the first time something needs it (or fetch it now with the command shown) |
| The first segment takes longer than the next ones; its progress says *loading the video model…* | Expected: the video model loads when the first segment needs it (and after a model switch), not at launch, so *Fit* and *Generate* get the GPU first. The segments after it reuse the loaded model |
| *The video worker stopped unexpectedly* | It restarts by itself and your direction runs again. If it repeats, run the doctor and check free RAM; details are in `.local\logs\gpu-worker.log` |
| *The GPU ran out of memory* | That is the graphics card's memory. Close other programs that use the GPU and try again. A lower *Longest segment*, or a smaller *Render size* for a new scene (both in *Settings* > *General*), may also help, but neither is certain (*Smaller cards* above says what was measured). *Start again* on a failed opening keeps its size: choose the image again for another one. The next two entries are about the computer's memory instead |
| *The computer has N GB of memory available; loading the video model needs N GB* | Close other programs and try again; the 4-bit model file (*Settings* > *Models* > *Video*) needs less, and the text names it when it would load now |
| *Windows can give the app N GB more memory (RAM plus page file)* | Close other programs, or let Windows manage the page file size (*Advanced system settings* > *Performance* > *Virtual memory*); when the 4-bit model file would load now, the text (*Windows can give N GB more…*) names it too |
| `WARN  commit` | RAM plus the page file is below what the app can commit at its peak: let Windows manage the page file size, or set it to the size the doctor names |
| `FAIL  database: The scene database ... is from an earlier build of the app` | The database was made before this build's schema: stop the app and move `state.sqlite3` out of `.local\data` (or delete it); the next start makes a new, empty one. The app never removes it for you |
| `FAIL  database: schema version N is newer` | You went back to an older version after the new one had started: update again (`git pull`, then `scripts\start.ps1`). No backup is kept once an update started cleanly; the doctor names one only when a failed start kept it |
| Bootstrap fails with `Filename too long` | Enable Windows long paths, or clone into a shorter folder such as `C:\src` |

## Known limitations

- Faces and identity drift over a longer scene; the Cast's LoRAs slow it, they do not stop it. Reference
  pictures only describe the scene for the director: nothing holds a face to them (identity hold was removed,
  2026-11-29).
- A join is continuous but not always invisible: fine detail can change slightly across it.
- A segment's length is predicted from its action; slow or travelling actions can be cut short.
- Redoing an earlier segment can show a small step where the kept last second begins.
- Each new prompt re-reads the text encoder (22.2 GiB) from disk or the file cache: 14.7-17.4 s of each render.
- On a PC with less RAM the video model runs the lean way (*Smaller PCs*): about 0.5-0.7 s more per segment and
  3.5-6 s more for new words; once it went lean to make room for the image model (a larger card only), it stays lean
  until it restarts.
- On a card below 25.1 GiB each change between pictures and video unloads one model and loads the other (*Smaller
  cards*).
- The small director can misdescribe what it sees or miss part of a direction; its scene description carries
  on until a direction changes it.
- Asking someone to leave does not always take them out: in the two GPU checks of "one of them leaves" the
  prompt named who leaves, and everyone stayed in frame. The director's description and prompt agreed on who
  left in 6 of 9 measured steps.
- The director's second request (the scene description) adds about 2-10 s to a direction that changes the
  scene (median 4.2 s measured).
- *Camera… → Handheld* was not confirmed: its shake is not visible on the contact sheets of its GPU check.
- The Cast's reference sheet maker, identity hold (through *Ingredients* and through the Licon MSR reference
  adapter) and *Hold opening look* were removed (2026-11-29) to keep the app straightforward. A Licon MSR file left
  in a LoRA folder is refused there, never loaded.

Measurements are recorded in the commit messages of the changes they accepted.

## For developers

- **Tests** (need `scripts\bootstrap.ps1 -Dev`; no models or GPU):

  ```powershell
  .venv\Scripts\python.exe -I -m pytest -q
  .venv\Scripts\python.exe -I -m pytest -q -n auto    # parallel, opt-in; leaves out the `serial` tests
  .venv\Scripts\python.exe -I -m pytest -q -m serial  # then those alone
  npm --prefix web test
  ```

  FFmpeg comes from `IATDN_TEST_FFMPEG_DIR`, else bootstrap's record, never `PATH` (without either, the
  FFmpeg tests are skipped and the run's header says why). A run always tests
  the checkout it runs in; give a second clone its own `.venv` (nothing is downloaded) with
  `<this checkout>\.venv\Scripts\python.exe -I tests\checkout_venv.py`, run from that clone. The
  real-hardware markers `windows_gpu` and `director_live` are opt-in; run them one at a time.
- **Pins**: `uv.lock` (Python), `components.lock.toml` (uv, llama.cpp, LTX source, FFmpeg, the render
  recipe), `models.lock.json` (model files and SHA-256), `web/package-lock.json`. Do not re-pin by hand;
  `bootstrap.ps1 -Lock` re-resolves `uv.lock` for maintainers.
- **Documents**: [architecture](docs/architecture.html) (requirements and contracts),
  [decision records](docs/adr/README.md) (settled decisions and their reasons),
  [structural map](ARCHITECTURE.md), [dependency pins](docs/dependency-pins.json),
  [models and LoRAs](docs/models.md), [HTTP API](docs/http-api.md), [third-party licenses](THIRD_PARTY.md),
  [rules for coding agents](AGENTS.md).
- **Status**: version 0.1.0. NVFP4 transformer files are supported, kept 4-bit (see [models](docs/models.md));
  further performance tuning is not planned.

## License

- The app's code is MIT-licensed: see [LICENSE](LICENSE).
- The models the app downloads are not part of it and keep their own licenses, listed in
  [THIRD_PARTY.md](THIRD_PARTY.md) (with the tools and packages setup installs).
- Videos rendered with LTX-2.5, and the LoRAs the app trains on it, fall under the
  [LTX-2 Community License Agreement](https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2_x) (the LTX-2.x
  agreement), which you accept on Hugging Face before the app can download the model.
