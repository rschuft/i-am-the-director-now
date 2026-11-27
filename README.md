# I Am the Director Now

A local, continuously steerable video director for Windows. An uploaded image is
the opening scene; an optional seed prompt describes the action it opens with
(it cannot move the scene to a different place or change its look; the pinned
model always starts from the image as uploaded). Short follow-up directions
add segments of 2-10 seconds (each as long as its action) that continue exactly
where the last one ended; a direction with several actions becomes several
segments, played in order. A scene
grows into one continuous movie, one prompt at a time. A small CPU visual
director (Gemma 4 E2B QAT, via llama.cpp) interprets scene intent, while the
official LTX-2.5 pipeline renders synchronized video and audio on the GPU.
Everything runs on your machine; the web server listens on `127.0.0.1` only.

> **Version 0.1.0: the first working release (S00-S13 complete).** Install with
> `scripts\bootstrap.ps1`, start with `scripts\start.ps1`, open the page, upload an
> image and type what happens next. Update with
> `scripts\update.ps1`, check with `scripts\doctor.ps1`. See [What to expect](#what-to-expect),
> [Known limitations](#known-limitations) and [Status](#status).

## Requirements

| | |
|---|---|
| OS | Windows 11 x64, PowerShell 7 (`pwsh`), Git on `PATH`, internet access for setup |
| GPU | NVIDIA RTX 5090-class with 32 GB VRAM and a current driver (CUDA 13.2 ships in the PyTorch wheels; no CUDA toolkit needed) |
| RAM | ~64 GB (LTX keeps about 27 GiB of weights page-locked in host memory and streams the text encoder from disk on every render) |
| Python | 64-bit CPython 3.12 reachable as `py -3.12`, e.g. via the Python install manager (`py install 3.12`); 3.12.10 is the verified version |
| FFmpeg | 8.0.1 full build (gyan.dev) with `ffmpeg.exe` and `ffprobe.exe`, including the `libx264` and `aac` encoders |
| Node.js | 24 with npm, only to build the `web\` browser UI (bootstrap builds it; Node is not used at run time) |
| Browser | Microsoft Edge (part of Windows 11) or another current browser with H.264/AAC playback |
| Disk | ~80 GB free in the clone's drive (model files ~75 GB, `.venv` ~3.5 GB) |

## Install

All commands run from the clone root in PowerShell 7. Check the result at any
time with `scripts\doctor.ps1` (see *Doctor*).

### 1. Bootstrap the environment

```powershell
pwsh -NoProfile -File scripts\bootstrap.ps1 -Dev
```

Bootstrap is idempotent; a re-run only re-verifies hashes and the environment.
It:

1. creates `.venv` from `py -3.12` (recreating it if it is not 64-bit CPython 3.12);
2. downloads the pinned `uv` into `.local\tools\uv` and verifies its SHA-256;
3. syncs `.venv` exactly from the committed `uv.lock` (`uv sync --locked`) and runs `pip check`;
4. checks out the pinned LTX-2 source, read-only, under `.local\upstream\LTX-2`;
5. downloads the pinned CPU llama.cpp build into `.local\tools\llama` and verifies its hashes;
6. locates FFmpeg and records it in `.local\config\ffmpeg.json`;
7. builds the browser UI into `web\dist` (`npm ci` and `npm run build`, npm cache under
   `.local\cache\npm`) when it is missing or its sources, `package-lock.json` or the Node
   version changed; otherwise it only checks the stamp in `.local\cache\web-build.json`.

Switches:

| Switch | Effect |
|---|---|
| `-Dev` | Also install the dev group (pytest, pytest-xdist, httpx, playwright). Without it, a sync removes them, so pass `-Dev` on every run if you want to run tests (`update.ps1` keeps the dev group when it is installed). |
| `-Models` | Download (only missing or corrupt files) and hash-verify the model bundles; see step 3. |
| `-FFmpegDir <folder>` | Folder that holds `ffmpeg.exe` and `ffprobe.exe`. Overrides the default from `components.lock.toml` (`[ffmpeg].default_dir`) and is remembered for later runs. |
| `-Lock` | Maintainers only: re-resolve `uv.lock` from `pyproject.toml` before syncing. |

FFmpeg must report version 8.0.1 and provide `libx264` and `aac`; a binary
whose hash differs from `components.lock.toml` is accepted with a warning.

Do not `pip install`, `uv pip install` or `hf update` into `.venv`: it is synced
exactly from `uv.lock`. If it drifts or breaks, re-run `scripts\bootstrap.ps1`
to repair it.

### 2. One-time Hugging Face access (LTX-2.5 weights are gated)

1. Sign in at https://huggingface.co and accept the license on
   https://huggingface.co/Lightricks/LTX-2.5.
2. Log this machine in with the CLI from the clone environment:

   ```powershell
   .venv\Scripts\hf.exe auth login
   ```

The token is kept by the Hugging Face library in its standard per-user location,
never in the clone. The Gemma director bundle is not gated.

### 3. Download the models

```powershell
pwsh -NoProfile -File scripts\bootstrap.ps1 -Dev -Models
```

This fetches the CPU director bundle (`unsloth/gemma-4-E2B-it-GGUF`, ~4 GB) and
the LTX-2.5 bundle (`Lightricks/LTX-2.5`, ~71 GB) at the revisions in
`models.lock.json`, verifies every file's size and SHA-256, and writes
`.local\models\bundles.json`. It also fetches the Cast's face detector (YuNet from the OpenCV
Zoo, 232 KB, MIT) into `.local\models\downloaded\face-detector\`, checked against its pinned
SHA-256, and the official LTX-2.5 duration head (3.8 MB, `Lightricks/LTX-2.5`
`model_patches/ltx-2.5-duration-head-bf16.safetensors`, the same gated repository and licence as LTX-2.5)
into `.local\models\downloaded\duration-head\`, which sets each segment's length. Both are optional:
without the duration head every segment is 10 s long (`doctor.ps1` warns). It also fetches BiRefNet
(`ZhengPeng7/BiRefNet`, 424 MB, MIT) into `.local\models\downloaded\birefnet\`, optional too: without it LoRA
trainings keep the photos' backgrounds (a masked training, the default, trains unmasked and says so). The bundles are independent: if the gated LTX
download is refused, bootstrap prints one actionable message and exits with code
3 while the director bundle still completes. Fix access and re-run; finished
files are not downloaded again.

The same step without bootstrap:

```powershell
.venv\Scripts\python.exe -I -m i_am_the_director_now.models fetch [--bundle director|ltx|duration-head|birefnet|face-detector]
```

## Start

```powershell
pwsh -NoProfile -File scripts\start.ps1            # http://127.0.0.1:8765/
pwsh -NoProfile -File scripts\start.ps1 -Open      # ... and open it in the default browser
pwsh -NoProfile -File scripts\start.ps1 -Port 9000
```

`start.ps1` runs the app with the clone's `.venv` in isolated mode, never installs,
updates or downloads anything, and binds to `127.0.0.1` only. Before launching it
checks that `.venv`, the browser build (`web\dist`) and the verified model bundles
are there and that the port is free; each problem is one line naming the script
that fixes it (see *Troubleshooting*), and nothing starts.

At startup the CPU director starts at once and the console prints

```
INFO:     I Am the Director Now 0.1.0 is ready at http://127.0.0.1:8765/ (started in 3.4 s; Ctrl+C stops it)
```

after a few seconds. The page works from then on. In the background the GPU worker
starts and then **warms itself up**: it loads the video model's weights into RAM and
builds every part a first render needs, without rendering anything (about 40 s; the
status bar says *Warming up the video model…* meanwhile). The first render after that
runs at normal speed (measured: about 9 s instead of about 41 s at 768×448). You never
have to wait for it: a scene or direction sent while it warms up goes first (the
warm-up stops within a second and the render finishes the loading itself). The same
happens after the video model switches for an Ingredients scene. `-NoWarmup` leaves
the GPU worker to the first scene instead.

Stop the app with **Ctrl+C** in its console: the server shuts down, the GPU worker
and the director stop, and the console prints `Stopped.` (within about 8 s). Closing
the console window also ends the app, the director and the GPU worker at once.
Whatever was committed is kept (see *Scene memory and restarts*).

| Switch | Effect |
|---|---|
| `-Port <n>` | Loopback TCP port (default 8765) |
| `-Open` | Open the default browser at the app's URL once it is ready |
| `-NoWarmup` | Do not start the GPU worker at startup; the first scene starts it |
| `-NoOverrides` | Ignore every model replacement in `.local\models\overrides\` for this run (see [Replacing models](#replacing-models)) |

### Using the player

Open **http://127.0.0.1:8765/** in Microsoft Edge (or the port you passed). The page is
one large widescreen player with the direction box underneath:

1. **Add a starting image.** Choose a photo and press *Start scene*. Leave the optional
   prompt blank and the image itself opens the scene. With a prompt ("describe what
   happens from this image"), the scene opens with that action starting from this exact
   image; the prompt cannot move the scene to another place or change its look.
   A photo of another shape than the scene (a tall portrait, say) is cut to the scene's
   shape: after *Choose image* the panel shows the part the scene keeps, bright, with the
   rest dimmed. The app places it around the faces it finds (with room above the head; when
   they do not all fit, the largest face wins), else in the middle; drag it up and down (or
   sideways for a wide photo), or use the arrow keys, to choose another part. Nothing is
   zoomed or padded. (2026-11-24, at the Owner's request.)

   **Three ways to begin** (2026-11-24, at the Owner's request). The panel's first row picks how
   the scene's first frame is made:

   - **Fill** (the default): the photo is cut to the scene's shape, as above.
   - **Fit**: the whole photo is kept: it is scaled to fit inside the scene (a tall photo in a
     wide scene leaves empty sides), centred; its own pixels stay exactly as they are. A choice
     next to *Fit* (post-S13 F2; your last choice is remembered and wins) says how the empty sides
     are filled. Until you choose, Fit opens on **Outpaint** when FLUX.2 [klein] and its outpaint
     LoRA are installed (post-S13 F4), else on **Blurred sides**:
     - **Blurred sides**: the sides are a blurred copy of
       the same photo, zoomed to cover the scene and slightly darkened (to 0.8 of its brightness)
       so the photo reads as the subject. No image model and no GPU: the picture is there at
       once, and rendering is never paused.
     - **Outpaint**: an image model paints the empty sides to continue the scene; *Fill again*
       paints it again with a new seed. With FLUX.2 [klein] and its outpaint LoRA installed
       (`models fetch --bundle flux2-klein-4b` and `--bundle flux2-klein-4b-outpaint`), the photo goes
       on a green canvas, klein with that LoRA paints the green (about 14 s), the whole picture is
       matched to your photo's colours, and the photo's own pixels are put back with a narrow blended
       band (post-S13 F3b: no edge in 6 of 6 test pictures). This is Fit's default (post-S13 F4), with
       the note "If the sides look wrong, try Blurred sides." Without that LoRA it is labelled
       **Outpaint (experimental)** and uses your image-model pick in *Settings* → *Models*, else
       Qwen-Image-Edit, then FLUX.2 [klein], on the earlier path, whose tests showed the edge (see
       *Measured* below); then blurred sides is the default and the panel says it is the reliable
       option.

     The panel shows the result before *Start scene*, and *Fill* goes back to the cut. A photo
     that already has the scene's shape needs nothing filled.
   - **Generate**: no photo at all: describe the starting image in words and press *Generate*;
     FLUX.2 [klein] makes it (at about one megapixel, scaled down to the scene's size). Actors
     you pick in the panel's **Cast** row go to the model as reference pictures (each actor's best
     face picture, cut out on plain grey when the reference-sheet setting says so), so the picture
     shows those people; they also become the scene's references as before. *Generate again*
     makes another with a new seed; change the words and press *Generate* for a new picture. Only
     FLUX.2 [klein] makes pictures from words (Qwen-Image-Edit only edits): without it the option
     is greyed out with the reason.

   Fit's outpaint and Generate use the GPU like a reference sheet: rendering pauses while the picture is
   made (the progress line shows each step; *Cancel* stops it) and resumes after. The words the
   model gets are editable files, `config/guidance/tasks/start-fit.md` and `start-generate.md`
   (override them in `.local\config\guidance\tasks\`). The scene keeps how it began: the mode,
   Fit's mode (blurred or outpaint), the model, the seed, the prompt, Fit's photo box and the
   timings (the scene list's `start`).

   **Measured** (`dev/start_s1/RESULTS.md`, 2026-11-24): *Generate from words* passed its test (the
   description followed in 4 of 4 pictures, about 13 s each with the model's load). **Generate with an
   actor** passed its second test (S1b): with the reworded prompt file ("Exactly one person in this
   picture is Wren, the person shown in image 1", the reference picture stated to be identity only) the
   actor appeared once and the identity measure passed in 4 of 4 pictures (S1's first wording put the
   actor in every picture two or three times). **Fit** did not pass: the photo's own pixels were kept
   exactly every time, but the edge between the photo and the painted sides showed in 4 of 4 pictures
   with either model (FLUX.2 [klein] mostly left the grey sides as they were; Qwen-Image-Edit painted
   them, plausibly in 1 of 4, about 64 s a picture), and again in 4 of 4 when the model repainted only
   the sides through an inpainting pipeline (S1b: grey or blurred sides with klein, more copies of the
   person with Qwen-Image-Edit), and no later variant passed (F1, F1b). The Owner decided (2026-11-25):
   Fit defaults to blurred sides, and the outpaint stays offered on its first path, marked
   experimental in the panel with these results. **F3** (2026-11-25) tried a model trained for exactly
   this: fal's green-border outpainting LoRA for FLUX.2 [klein] (`flux-2-klein-4B-outpaint-lora`,
   installed in `.local\models\downloaded\image\flux2-klein-4b\lora\outpaint\`). It painted every side
   plausibly, in about 14 s a picture, but the photo's edge still showed in 3 of 6 pictures (a column
   of a slightly different sky tone: the LoRA re-tones the photo, and the photo's own pixels are put
   back), with one pass and with passes of at most 25 % alike, so it did not pass (the first path showed
   the edge in 6 of 6 in the same test). **F3b** matched the LoRA's picture to the photo's colours
   before putting the photo back (one gain and offset per colour, fitted on the photo's area): no edge in
   6 of 6, so this is now Fit's outpaint when the LoRA is installed, still marked experimental (a small
   test), and blurred sides stayed the default. The Owner then used it and decided (2026-11-25,
   post-S13 F4): "Outpaint worked great for me and should be the default." So with the LoRA
   installed Fit now opens on **Outpaint**, without the experimental mark; without it nothing changed
   (the earlier path is still experimental and blurred sides stays the default). A choice you made
   in the panel is kept either way. That LoRA is never used anywhere else: *Settings* →
   *Models* lists it as Fit's outpaint LoRA, without switches.
2. The image appears at once as a still labelled **Starting image** while the status
   line says *Initializing* (then what the opening does, such as *Rendering the opening*). The GPU worker loads at startup (about 25 s, see *Start*);
   a scene started before it is ready waits for it.
3. With a prompt, the opening segment renders and plays as soon as it is ready. With an
   image alone, the still stays up until your first direction's segment is ready.
4. Type what happens next ("set the table") and press Enter or *Direct →*. You can type
   a direction while the scene is still initializing; it waits as *queued*. While the
   next segment renders, the scene keeps playing. When the new segment is ready it joins
   the scene: it plays right after the segment before it, without a gap.
5. **Several actions in one direction** ("she stands, walks to the window, then waves"): with
   *Split directions into parts* on in *Settings* → *General* (off by default), the director splits them
   into **parts**, one segment each, up to four. A strip under the direction box shows the
   parts as they queue, render and play, each with its length. A new direction replaces the
   parts that have not started rendering. A prompt sent with the director off is always one
   segment.
6. **Each segment is as long as its action**, 2 to 10 seconds: the LTX-2.5 duration head
   predicts the length from the segment's prompt (a quick nod is short, crossing a room is
   longer). Without the duration head, or when its prediction fails, a segment is 10 s long
   and the history says why. The progress line and the history show each segment's length.

**Repeat scene / Repeat segment.** The toggle under the picture says what happens at the end.
*Repeat scene* (the default) goes back to the first segment and plays the whole scene again,
so you watch the movie as it grows. *Repeat segment* keeps repeating the segment that is
playing; a new segment plays when the current pass ends and then becomes the one that
repeats. The page remembers your choice. Every join between segments is seamless; the jump
back to the start of the scene is a cut.

**Pause, Replay, play from here.** *Pause* under the picture (or the **space bar**, unless you
are typing or on a button) stops the picture where it is; press it again to go on. *Replay*
plays the scene from its first segment, and the numbered segment buttons play it from any
segment; the repeat mode carries on from there. *History* has a *Play from here* link on
every segment too.

**Scenes.** *Scenes* (collapsed under the box) lists every scene you started, newest first.
*Watch* opens an earlier scene in the same player, **view only**: you can watch it, pause
it, play it from any segment and export it, but not continue it (new directions always go
to the current scene; *Back to the current scene* returns). If the media cleanup (below)
removed some of an earlier scene's segments, the list and the scene say how many and which.
*History* shows the scene on screen, or *All scenes* grouped by scene.

**Delete scenes, segments and history.** Everything you made can be deleted from within the app, and every
delete asks first: a dialog lists what goes (scenes, segments, other takes, history entries, export files) and the
disk space it frees, and only *Delete* deletes (*Cancel* or Esc change nothing; it cannot be undone).

- *Scenes* → *Delete…* on any scene. The current scene can be deleted only while nothing of it is queued or
  rendering (the dialog says why not); deleting it ends it and the app returns to *Add a starting image*. After a
  restart no earlier scene comes back as the current one: earlier scenes stay view only.
- *History* → *Delete segment…* on a segment's playing take deletes **that segment and every later one** of its
  scene (the next segment continues from its last frame, so a middle segment cannot go alone). The scene then
  continues from the segment before, exactly as if the deleted ones had never been made: the next direction starts
  from its last frame with the director context it had then. *Delete segment…* on the opening deletes the scene.
- *History* → *Delete…* on an entry that holds no video (a failed, refused or replaced direction), and *Delete take…*
  (or *Delete* in a segment's take list) on a take that does not play. The take that plays cannot go alone: delete
  its segment instead.
- *Settings* → *Storage* → *Delete all scenes…* clears every scene, its history and exports in one go. It keeps the
  cast (actors, photos, trained LoRAs, reference sheets), your settings and prompts, and the models.

The deleted videos and images are removed from disk at once and free their space. A file that is in use at that
moment (playing in a player, being exported, or read by a render that is running) is no longer shown or served and
is removed as soon as it is let go. A delete is all-or-nothing: if the app stops in the middle, the next start
finishes removing the files. Deletes only ever remove files in `.local\media\` (its scene media, end-frame stills,
reference-sheet cache and export files); the cast, training and model folders and the configuration are never touched.

**Redo a segment.** In *History*, every segment of the current scene has *Redo segment N* on the take that
plays. The **latest** segment is made again freely: edit its direction (and its Preserve styling toggle, as for a
new direction) and *Make a new take*; the new take starts exactly where the old one started and takes its place.
An **earlier** segment keeps its start and its end: only its middle is made again, and its last second (25
frames) is kept frame for frame, so the next segment still joins it exactly as before; the new action must end
where the old one ended. This kind of redo is labelled **experimental**: the change into the kept last second
can show as a small step in sharpness or contrast (measured, see *Known limitations*). Every take is kept: the
segment's take list shows *Take 1*, *Take 2*, ... and *Use this take* switches back (an earlier segment only to a take that ends on the same frame). The player,
the segment buttons and *Export scene* use the takes that play. Redo is offered for the current scene only; an
earlier scene shows its takes but stays view only. A redo waits for nothing: the latest segment cannot be redone
while a segment renders (a queued direction is replaced by the redo), an earlier one while a direction is queued
or rendering; the button says why. A redo that fails leaves the segment as it was.

**Export scene.** *Export scene* in the player bar joins the scene on screen into one MP4,
exactly as the player shows it: every frame of every segment, the same seamless joins, the
report says how many frames (it is checked: the file holds exactly the frames the player
plays). The video is copied, not re-encoded, when the segments allow it. Missing segments
are left out and named. The file is temporary (*Download* it; it is then removed, and an
undownloaded one is removed at the next start) and must stay under 2 GiB.

The status line shows what the scene does: while it starts, *Directing the opening*,
*Rendering the opening* or *Preparing the starting image* (*Initializing* only while
nothing runs yet, such as the GPU worker still loading); then *Rendering next segment* or
*Ready*, plus errors. While a direction is worked on, **one progress bar** next to it fills
as the direction moves through its phases: the director writing the prompt (CPU), the
action render (starting; *encoding the prompt*, which the GPU worker does while the
duration head picks the segment's length; conditioning, diffusion, decoding, encoding),
finishing and publishing. A held render also names its end-frame steps (*writing the end
state*, *making the end still*). Each phase has a fixed share of the bar, declared from a
live measurement of an opening and a direction on the target PC (C2f, 2026-11-24): the
director 25 %, the prompt's encoding 20 %, diffusion 38 %, the rest small. The fill moves
only when a phase is reported or a denoising step finishes, never with the clock: inside
diffusion it moves step by step (shown as "diffusion 5/11"), and a phase without a count
shows its share as a striped span. A direction split into parts fills one bar across its parts ("part 2/3"
in the label), and the bar never goes backward. (It replaced the earlier bar of one segment
per step, which never seemed to get past its first segment: the Owner's request of
2026-11-24.) "+1 waiting" means another direction waits behind it. The bar clears to *Ready* when the scene publishes, fails or is
replaced. The current scene's size (for example 768×448 · 24 FPS) is shown on the right.
*History* (collapsed under the box) lists your directions verbatim, the prompt each one
was rendered with, and its status.

**Director switch.** The *Director on/off* switch right next to *Direct →* (and next to
*Start scene*) applies to each submission as it is set when you press the button; the page
remembers your last choice. On (the default), the CPU director turns your words into the
detailed LTX prompt. Off, your text goes to LTX **exactly as typed**: no rewrite, and the
scene's fixed description of its people is not added in front. The pictures still continue
from the last frames of the scene (the same motion and scene-reference conditioning),
and a seed prompt sent this way still starts from your image. *History* marks such
directions *direct*.

**Reference images.** A scene can have up to five **reference images** that show who is in it
(up to four people, the *subjects*, and one *background*). Each can have a name, such as "Anna":
**optional**, it is the name you use for that person in your directions; left blank, the app calls
them "Person 1", "Person 2", ... (and the background "Background"), and you can keep saying "she"
or "he". **The same name means the same person**: give two or more photos of someone the same name
(capital letters do not matter) and they are one person with several photos ("2 photos of Anna");
five images can then show four people. With identity hold through the reference sheet, a person's
photos are panels next to each other under the one name; through the reference adapter, consecutive
images with the same name; with identity hold off, the scene's description has one entry for that
person written from all of the photos (2026-11-24, at the Owner's request).
Add them with the starting image (*Add reference image* in the starting-image panel)
or at any time later in **References**, the one-line summary under the direction box: open
it to add, rename, change the role, replace, remove or reorder them (the arrows; the number
on each thumbnail is its slot). A change applies from the next segment you direct. Without
any references the starting image is reference 1 and everything works as before.
The open panel has two parts (2026-11-25, the Owner's decision): **Cast in this scene**, the actors from the
*Cast* (each with its photo, how many angles it brings and its LoRA, shown read-only: it comes with the actor), with
the *Actor from the cast* picker; and **Reference images**, your loose photos (no LoRA choice). Both are one set: one
slot order (the arrows move an entry within its part; the numbers stay the slots) and one limit, five references
and four people, cast and photos together (the line *3 of 5 references · 2 of 4 people* counts both). When the
picker or *Add* cannot add, it says why instead of greying out, for example *This scene already has 4 people.
Unnamed photos each count as a person; photos with the same name are one person. Remove or rename one to add an
actor.*
The director describes each one once (cached by the image) and the scene's fixed description
becomes "Anna: ...; Ben: ...", with the background describing the setting. Whether the
references also **condition the render** is the *Identity hold* switch in *Settings* → *Identity and look* (below); the
panel's status line says which: *Identity hold is on ...*, *... is off ...*, or *... is unavailable*
with the reason (no reference adapter installed).
Asking for a new look in a direction never changes a reference; replace the reference
yourself to change how someone looks. References are stored like the starting image (no
metadata, at most 2048 pixels on the long side, never cropped; 32 MiB / 50 MP per upload; a bigger image is
reduced in the page first, see *Big images*),
kept for the scene's life and checked again at every start: a missing or altered image is
marked in the panel and left out of new segments.
An identity LoRA enters a scene **only with its cast actor** (2026-11-25, the Owner's decision; see *Binding an
identity LoRA to a person*): with the director on, the actor's LoRA trigger word is then added to that person's
description in every new segment's prompt. An actor's LoRA is used **only in the segments that actor is in**
(2026-11-25, post-S13 L1): a scene or segment without the actor renders without it, and adding or removing the actor
in a running scene changes it from the next segment (the video model reloads once before it, shown as *switching
model*); a scene with two such actors uses both LoRAs. A LoRA you placed yourself and gave to **no** actor is used in
every render, as before (post-S13 L1b); a **trained** LoRA (one the app trained for an actor) never is: without its
actor - deleted, the LoRA taken away, or listed under *LoRAs without an actor* - it is used nowhere (post-S13 L1c). A
reference photo never picks a LoRA; a scene saved earlier with a LoRA on a photo keeps its trigger in the prompt (the
photo does not bring its LoRA in), shows it as *LoRA <name>* with an × to remove it, and cannot bind it again.

**Settings.** *Settings* (top right) opens a window whose sections sit on five tabs (2026-11-24, at the Owner's
request): **General** (render size, split directions into parts), **Identity and look** (identity hold, hold
opening look), **Models** (models in use, the pickers and the LoRA switches), **Prompts** (the editable prompts)
and **Storage** (delete all scenes). Use the arrow keys (and Home / End) on the tabs; the window opens on the tab
you used last (remembered by this browser), and a link such as the actor card's *Settings → Identity and look →
Identity hold* (or `http://127.0.0.1:8765/#settings/identity`) opens Settings on that tab. In a narrow window the
tabs wrap onto a second line. The **Models** tab has a sub-tab per model group (Video, Language, Image, Helper models:
whatever groups the app reports), with the same keys, remembered the same way, and links such as
`#settings/models/image`. The sections:

- **Render size** for the **next new scene**: 576×320 (a 12 s segment renders in about
  18 s), 768×448 (the default, about 27 s), 1024×576 (about 42 s), 1280×704 (about 64 s) or
  1536×896 (about 110 s), measured on this PC with the GPU worker warm (Settings shows these
  scaled to a 10 s part; a shorter part renders faster). Video memory stays far
  below the card's 32 GB at every size (at most about 12.5 GB reserved at 1536×896) and the
  computer's RAM use does not grow with the size. A running scene keeps its size (every segment
  of one scene has the same size); the new size starts with the next image you add. Larger is
  sharper (skin, hair and fabric detail), not more stable: faces drift at the large sizes as
  much as at 768×448, so the default stays 768×448 (see *Known limitations*).
- **Split directions into parts** (on/off, **off by default**): the director splits a direction
  with several actions into up to four parts, one segment each (see *Using the player*). Off:
  every direction is one segment (its length still follows its action). It is off by default
  because the director sometimes also splits a single long action in two (measured, D6).
- **Identity hold** (on/off, **off by default**): with an identity-hold model installed (the Licon MSR
  reference adapter, or the experimental IC-LoRA Ingredients reference sheet, see *Your own LoRAs*), every new segment
  is also conditioned on the references. With both installed, Settings lets you choose which; with
  Licon MSR (a `reference-adapter` LoRA, see *Your own LoRAs*), every new segment is conditioned on the
  scene's reference images through the adapter: exactly your usable set (subjects first, the
  background last), or, without references, the starting image as reference 1; the LTX prompt then
  starts with "Image 1: Anna. Image 2: the setting, Kitchen." (or "Image 1:" before the scene's
  description), and the scene-reference guide is not used. It applies from the next segment and is
  remembered. The adapter's weights are loaded only while it is on, so switching reloads the video
  model before the next segment (that segment takes about 40-60 s longer; the scene keeps playing).
  Without either model the switch is disabled and says why. It is off by default because it did not
  pass the identity test (`docs\build-provenance.md`, I5 and I5b): it keeps the opening face closer
  for a few segments, but faces still drift, darken and age.
  **Ingredients scenes use the official video model.** A scene that starts with Identity hold on through
  Ingredients renders on Lightricks' official LTX transformer, even when you installed your own transformer
  in `.local\models\overrides\video\ltx-2.5\transformer\` (Ingredients works only on the official one; with a replaced
  transformer the sheet's face panel was pasted into the picture). Your other replacements, such as a text
  encoder, stay in use; every other scene keeps your models exactly as before. The model is chosen when the
  scene starts and never changes inside it: choosing Ingredients during a scene applies from the **next
  scene** (Settings says so), and an Ingredients scene keeps it until it ends, its redos and takes included.
  **The swap happens early:** as soon as you choose Ingredients for the next scene (or open the
  starting-image panel while it is chosen) and nothing renders, the video model is swapped (about 10 s) and
  warms itself up (about 40 s) in the background (*Switching the video model for the next scene…*), so the
  next scene's first segment renders at normal speed (measured: about 12 s instead of about 53 s). If you
  direct the current scene instead, that segment swaps back first (**Action · switching model…**, about 10 s
  plus the model's loading in that render); closing the starting-image panel without starting a scene swaps
  back too. When the swap could not happen early, the first segment of a scene on the other model shows
  **Action · switching model…** and its render loads the model (about 80 s; measured on this PC at 768×448). If the official
  transformer is missing or does not verify, the scene starts on the default models with Ingredients off and
  says why under the
  direction bar. The history names each scene's model (`name@hash`) on its first entry.
- **Hold opening look** (on/off, **off by default**): every new segment's overall brightness and
  colour are pulled back toward the scene's opening look (the starting image), by one small, bounded,
  global correction per segment that fades in from the segment's first frame, so it adds no step at a
  join and needs no reload. A direction that asks for a lighting or colour change ("the lights dim",
  "sunset", "turn on a red lamp") with the director on is not held back: the look it ends on is held
  from then on. With the director off your words are not interpreted, so a lighting change you type is
  held back (a hint under the direction bar says so; switch the hold off for it). It applies from the
  next segment and is remembered. It is off by default because it did not pass its test
  (`docs\build-provenance.md`, T1): it kept the whole picture's brightness and colour at the opening
  look, but faces still darkened, on one scene much more than without it (it cannot tell a scene that
  really changed, such as a bright window coming into view, from drift).
- **Preserve styling** (experimental, **off by default**; on the direction bar, not in Settings): the scene's
  *Scene: preserve styling* switch (also in the starting-image panel for a new scene, as *Preserve styling*) and
  each direction's own *Preserve styling* toggle beside the director switch, which starts from the scene's switch.
  It ends each segment on a frame matched to the scene's look, so lighting, faces and clothes don't drift; turn it
  off for a direction that should change them. Before such a direction renders, the director writes how the scene
  looks when the action is done, the image model edits the starting image into that end picture (keeping its
  light, face and framing), and the render is guided toward it, so the light, the face and the framing stay put
  over many segments. A direction you render with it off lets its change through: later directions with it on
  start their end picture from where it ended. It needs FLUX.2 [klein] 4B in `.local\models\downloaded\image\` or
  `.local\models\overrides\image\` (see *Make reference sheet*); it shares the GPU with the video model only while it fits, and is unloaded when
  the scene ends or the switch goes off. When styling cannot be preserved (a direct prompt, the director fell back,
  identity hold is on, no klein, not enough memory, the edit failed) the direction renders as usual and the
  history says why (*styling preserved* / *not preserved*). About 3-4 s per direction once klein is loaded
  (measured), about 20 s more the first time (`docs\build-provenance.md`, H1). Turning the scene's switch on (or
  *Preserve styling* in the starting-image panel) loads klein right away when the GPU is idle (*Loading the image
  model to preserve styling…*), so the first such direction does not wait for it. klein now loads piece by piece
  and needs about 9 GiB of free RAM to start (it needed 15), so it fits beside the video model with room to spare
  (`docs\build-provenance.md`, W1). Internally (API, database, documents) the feature is still called the
  end-frame *hold*.
- **Prompting guidance** (no switch): the director's request for Preserve styling's end picture can be followed by short
  guides for the task and for the image model the app found (`config\guidance\tasks\`, `config\guidance\models\`;
  sources cited in each file). They are measured before they are used: these guides did not improve the end
  pictures (`dev\guidance_pe\RESULTS.md`), so the request is unchanged. To try your own, put a file with the same
  name in `.local\config\guidance\tasks\` or `.local\config\guidance\models\` (for example
  `models\flux2-klein.md`); it is used from the next direction with Preserve styling on, an empty file switches that guide off, and
  the app never changes these files.
- **Prompts**: the director system prompt and the director's appearance-description request.
  Edit and *Save*; an edit applies from
  the next direction on, never to a render that is running. *Restore original* brings back
  the shipped text. An empty or over-long text, control characters or chat-template tokens
  are refused. The video is scaled up smoothly to
the width of the window; double-click it (or use *Full screen*) for full screen. If the
browser blocks sound until you interact, the player starts muted; *Sound on* unmutes it.

To start over with another image, press *Add image* next to the direction box; the new
image begins a new scene. Reloading the page, or restarting the app, brings back the
whole scene: it plays from its first segment, and the next direction continues from the last one.

### The Cast: actors you define once

The **Cast** button (top right, next to *Settings*) opens the cast: the people of your scenes, each defined
once and reused in any scene. Cast only people you have the right to use: yourself, people who agreed to it,
or fictional characters. The app detects and proposes; you only correct.

1. **Add an actor**: type a name ("Anna") and press *Add actor*. The app gives the actor a **trigger**, one rare
   word made from the name (for example `annakzq`): the word an identity LoRA of this actor is trained on and
   that prompts use. It stays the same when you rename the actor; you can change it (4-24 lowercase letters and
   digits, unique).
2. **Add photos** (several at once; a photo may show several people) with the *+ Add photos* tile at the start of
   the photo grid: new photos appear right after it (newest first), so there is nothing to scroll to. For each photo
   the face detector (YuNet) runs at once:
   - **one person**: the box (head and shoulders) and the crop are chosen for you; nothing to click;
   - **several people**: each face is marked; click the one who is this actor;
   - **no face found** (or the detector is not installed): drag a box around the person.
   Drag a box to move it, drag its corner to resize it; *Full body* switches to the full-body proposal (from the
   face and adult body proportions; always **448×768**), and the size button switches a head-and-shoulders crop
   between the trainer's two crop sizes, **768×448** and **448×768**. A crop always holds the person's face. A box
   under 448 px on its short side is enlarged, and the photo says so.
3. **Captions**: each crop gets a caption drafted by the director (in the background, one crop at a time; the
   window shows "Drafting captions: 2 of 5 done"). It describes only what the crop shows; the trainer puts the
   trigger in front (`annakzq A woman with ...`, the chip before the text). Edit any caption; an edited caption is
   never overwritten (*Draft again* asks for a new one). Each photo also has a **view** (face close-up,
   three-quarter, profile, full body), detected from the box and the face, which you can change.
4. **LoRA**: *None*, *Training later* (an identity LoRA will be trained for this actor) or *Bound* to one of the
   identity LoRAs this launch loaded (see *LoRAs* below).
5. **Train LoRA** (on this PC; nothing leaves it): once at least **8** photos are cropped and captioned (15 or more,
   with different angles, expressions and framings, hold the identity better), press *Train LoRA*. The app trains an
   identity LoRA of the actor with Lightricks' LTX trainer, then binds it to the actor; scenes with the actor use it
   from the next segment. The panel shows what it does (encoding the photos, loading the model, *Training · step 300
   of 1500 · Learning normally · about 12 min left*), and *Cancel* stops it. Instead of the raw loss, the progress
   line shows how the training is going (the Owner's decision of 2026-11-25): *Early stage training* (the first 100
   steps or tenth of the run, too early to judge), *Learning normally* (the smoothed loss is steady or falling), or,
   in red, *Something's wrong, consider stopping* (the smoothed loss climbed to 1.5 times its early level and stayed
   there, or a loss was NaN, infinite or huge); hover the hint for one plain sentence. The hint is careful: the
   normal step-to-step bounce never reads as wrong (the exact rule: `docs\architecture.html`, "Progress hint"). The
   loss curve of the finished training stays in *What the training learned*. While it trains, **rendering is
   paused**: the
   graphics card is the trainer's (the video model and the end-picture model are unloaded first, and the training
   starts only when the memory it needs is free; nothing is loaded or warmed up on the GPU until it ends), a new
   scene or direction is refused with that note, and the GPU worker starts again (and warms up) when it ends
   (successful, cancelled or failed). When it is done, **What the training learned** shows a short clip of the same
   prompt and seed without and with the new LoRA, the loss curve, and a sample clip every 500 steps (rendered by
   the trainer on the dev model; they add about 1.5 minutes, 86 s measured, to the training); they are kept with
   the LoRA and removed with it. It takes about 19 minutes on the target PC (measured in `docs\build-provenance.md`,
   "Actor LoRA training (post-S13 L1b)" and "Training loads again, hands the GPU over, shows its result (post-S13
   C2a)"). *Train again* makes a new version; the earlier
   one is retired. Since 2026-11-25 (the Owner's decision) a new LoRA is named after its actor, plus a short unique
   suffix (`wren-3f9a`); LoRAs trained before keep their names, and renaming an actor later does not rename its LoRA.
   Each training also saves the LoRA's **reference image** next to it (see *The LoRA's reference image* below). At most two identity LoRAs load at once; a third actor's LoRA is trained and bound but not loaded
   (the panel says so). The first training also prepares the trainer's own Python environment (about 15 s, needs the
   network once) and checks the training model (about 40 s); it needs the LTX-2.5 **dev** transformer
   (`ltx-2.5-22b-dev-transformer-bf16.safetensors`, 42 GB, the gated Lightricks/LTX-2.5 repository at the app's
   revision) in `.local\models\downloaded\video\ltx-2.5\training\diffusion_models\` (the doctor checks it). Trained LoRAs are derivatives
   of LTX-2.x and fall under its Community License.
   **Photo backgrounds** (next to *Train LoRA*): *Keep the photos' backgrounds*, *Plain grey studio
   background*, *Varied plain backgrounds* or *Mask (learn the person only)* (the default). The middle two cut the person out of
   each photo (BiRefNet, fetched by `bootstrap.ps1 -Models`, 424 MB, MIT) and train on the cut-outs, so the LoRA does
   not learn the places the photos were taken; the captions then name the plain background instead of the old one.
   *Mask* keeps the photos and captions as they are but has the training count only the person: BiRefNet finds the
   person, and the trainer's loss ignores the rest of each photo (a photo in which almost no person is found, under
   5 % of it, trains unmasked; the panel says which). Either adds about 6 seconds; the panel shows the photos as they
   are trained (for *Mask*: each photo with the ignored part dimmed and tinted violet), while it trains and
   afterwards. Without the model the backgrounds are kept (unmasked) and the panel says why. *Mask* is the default
   (2026-11-24, on the Owner's instruction "Expect masking to be the default unless it doesn't work"): it applies to
   trainings started without a stored choice; a setting you chose stays as you chose it, and LoRAs already trained
   are not touched. Measured (`dev\train_c2c\RESULTS.md`, `dev\train_c2d\RESULTS.md`): no setting leaked a training
   background into a scene and *Mask* kept identity; *Mask* did not pass its predeclared rule (the trainer's own test
   sample still showed a trace of the photos' place, wooded hills through a window where *Keep* showed mountains; too
   few test scenes had a face the identity check can read), and its benefit for scenes is not measured; see the
   "Supervisor decision" in `dev\train_c2d\RESULTS.md`.
6. **Make reference sheet** (on this PC; nothing leaves it): renders a reference sheet of the actor from their
   photos with an image-edit model you install: a face close-up and front, three-quarter, side and back
   full-body views, each on a plain light-grey studio background, laid out with black gutters (the card style
   Lightricks' Ingredients IC-LoRA reads). The image-edit models are not part of the default download: the app's own
   are fetched on request (`python -m i_am_the_director_now.models fetch --bundle qwen-image-edit-2511`, likewise
   `flux2-klein-4b`, `qwen-image-edit-2511-multiple-angles`, `qwen-image-edit-2511-lightning`,
   `flux2-klein-4b-outpaint`) into
   `.local\models\downloaded\image\<name>\`, a model's LoRAs inside it in `lora\<name>\`; one you install yourself goes
   in `.local\models\overrides\image\<name>\` (a diffusers folder such as `Qwen/Qwen-Image-Edit-2511`, or
   `black-forest-labs/FLUX.2-klein-4B`, much faster but less consistent) and its LoRAs in
   `.local\models\overrides\image\<name>\lora\<lora name>\` (see *Model folders*), e.g. fal's
   `Qwen-Image-Edit-2511-Multiple-Angles-LoRA` in `image\qwen-image-edit-2511\lora\multiple-angles\` (the default when
   installed: it keeps the actor's clothes the same across the views). With lightx2v's
   `Qwen-Image-Edit-2511-Lightning` LoRAs installed too (e.g. `image\qwen-image-edit-2511\lora\lightning\`, which may
   hold both files), Qwen sheets use the 8-step one automatically (the 4-step one if only it is there): about 12 s a view
   instead of about 2 min. Its family is detected from the folder, and
   the panel and the doctor (`models.image`) say what was found. Without one the panel says how to fetch the app's
   own (a system download) and where one of yours goes. The
   views appear as they finish (about 2 min for the five with Qwen-Image-Edit and Lightning-8, about 10 min
   without it, about 25 s with FLUX.2 [klein] 4B on an RTX 5090); **rendering is paused** meanwhile, as for training, and *Cancel* stops it. Each view has **Redo**
   (a new seed) and **Use**; **Use all** uses every view at once. **Every photo counts:** for each view the app takes
   the photo whose face suits that view best (a profile photo for the side view; a large, sharp face over a small or
   blurred one) and the best full-body photo for the clothes and build, and scales each so the face is always the same
   size (one size for the face picture, another for the full-length one). Under each view you see the photos it was
   made from; **low detail source** means a small face had to be enlarged more than twice. **Photos…** lets you pick
   other photos for that view (face, and outfit or none) and redo just that view. **Photos for the views** (next to
   the button): *Cut out (the person on plain grey)*, the default, or *Original photos*. Cut out, the app cuts the
   person out of each chosen photo first (the same BiRefNet as the training's photo backgrounds, about 6 seconds) and
   sends the image model the same photos at the same face size with nothing of the place they were taken; each view
   says "from the photos cut out on grey". Without BiRefNet the original photos are used and the panel says why.
   Measured (`dev\sheets_c2f\RESULTS.md`): cut-out sheets kept identity (mean S 0.603 vs 0.550), outfit, build, age
   and skin tone as well or better, and no view showed the photos' scenery; but they keep the photos' outdoor light
   (hard sun and shadows rather than a studio look), the face close-up comes out close to the portrait photo itself,
   and sun-lit flyaway hairs can show as light strands on the grey. **Outfit** (optional, next to the button): leave it
   blank to keep the clothes in the photos, or type an outfit such as `black running jacket and grey leggings` to
   dress every view in it (the face, hair, skin tone, age and build are kept); the sheet and each view say which
   outfit they were made in, and **Redo** keeps the view's outfit. With an outfit the views are made from the face
   photo alone (the full-body photo would bring its own clothes back, e.g. hiking boots), so they are faster too.
   Be specific (colour, sleeves, length): anything you leave unnamed can differ between the views. Measured
   (`dev\sheets_c2g\RESULTS.md`): the requested outfit appeared in every view of every test sheet with nothing of the
   old clothes left; a plain "red summer dress" changed its sleeves and length between views; the face matches the
   photos a little less than a blank sheet's; and the **face close-up comes out wider** (head to waist) than without an
   outfit, which two wordings and a two-step edit (a blank close-up, then only its neckline) did not fix. In video,
   Ingredients kept the new outfit while the actor's trained LoRA tinted it toward the photos' colour in 2 of 3
   clips. The prompt's words are files you can change:
   `config\guidance\tasks\sheet-views.md` (used for every view; its comment explains the `[outfit]` / `[pose]` /
   `[new-outfit]` / `[close-up]` lines and the `{face}` / `{outfit}` / `{new_outfit}` names) and
   `sheet-views.<view>.md` (what each view shows). To use your own, put a file with the same name in
   `.local\config\guidance\tasks\`; it is read at the next sheet job, and an unusable one is reported with the view and
   not used. A copy of `sheet-views.md` made before the Outfit box has no `{new_outfit}` line: a sheet with an outfit
   then stops and says so (copy the shipped `[new-outfit]` lines into yours, or remove it). When every view is used the sheet is accepted, and
   *References → Add actor* sends it as
   the actor's reference sheet when Identity hold runs through Ingredients (still experimental and off by default).
   The views and the sheet are kept with the actor's photos.

**The LoRA's reference image** (2026-11-25, the Owner's decision). A scene and *Generate* need a picture of the actor
with its face box; a LoRA alone is not enough. So every LoRA can carry one reference image, kept next to it: a training
saves one of the photos it trained on (the clearest face: a face close-up before a three-quarter, profile or full-body
crop, then a crop that was not enlarged, then the face detector's best score), with its box and crop, and a small
`actor.json` describing the actor (name, trigger word, when and on what it was trained, the image's face box). A LoRA
without one (trained before, or one of your own LoRA folders) is pointed out on the actor: *This LoRA has no reference
image: add one so <name> can join scenes*. Add a reference photo there (its face box is chosen as usual) or press *Use as
LoRA reference* on one of the actor's photos. An actor whose LoRA has a reference image joins scenes and *Generate* even
without a cropped photo of their own; when they have their own cropped photos, those come first. The reference image is
never added to a training set by itself (when it was one of the actor's photos, that photo is). Photos made by a LoRA in
an earlier version (marked *Made by LoRA ...*) stay ordinary photos that are never trained on.

**LoRAs without an actor.** The Cast reads the trained LoRAs on this PC each time it opens: a LoRA no actor is bound to
(for example after the cast was cleared) is listed under *LoRAs without an actor* with its name and reference image;
*Restore actor* recreates its actor (name, trigger word, the reference image as its photo with its face box, the LoRA
bound). A LoRA without its `actor.json` is listed by its name and restored without a photo. Nothing comes back by
itself: deleting an actor removes its trained LoRAs at the next start, and until then they are not listed.

**Using an actor in a scene.** In the scene's *References* panel, under *Cast in this scene*, choose the actor under
*Actor from the cast* and press *Add actor* (or, for a new scene, pick actors under *Cast* in the starting-image
panel). If the scene already has five references or four people, the picker says so and what to remove or rename
instead of offering the actor. The actor fills a
subject slot: its best crop (a face close-up first) is the reference image, its name the label, its crops by view
kind go to the reference sheet when Identity hold runs through it, and its LoRA is bound (trigger and all) when
this launch loaded it. Like any reference change it applies from the next segment. Photos and crops stay in
`.local\cast\` (never cleaned up by the media storage limit); deleting an actor deletes its folder.

### What to expect

Measured on the target PC (RTX 5090, 64 GB RAM) at the default 768×448
(details in `docs\build-provenance.md`, "Seamless segments (post-S13 E)"):

| | Typical |
|---|---|
| App ready after `start.ps1` / GPU worker warmed up | about 3-5 s / about 25 s |
| Your image on screen after *Start scene* | under 0.1 s |
| An image with a seed prompt, until the opening segment plays | about 90 s for the first scene after a start (the first render also loads the video model into RAM) |
| A direction, from Enter until its segment is ready | about 35 s (director, then a render of about 27 s) |
| The first direction after a restart or after a GPU worker failure | about 90 s (the GPU worker starts and loads the model again) |

- **Every segment is 2-10 seconds** (48-240 frames at 24 FPS; segments made before this
  version are 12 s), as long as its action, with sound. A new segment continues
  from the last second of the one before it: that second is rendered again as the start of
  the clip and then cut, so the first picture of the new segment is the one right after the
  last picture of the previous segment.
- **Segments join without a gap.** The player puts the whole scene on one timeline, so the next
  segment simply continues the picture and the sound. The scene keeps playing while the next
  segment renders. One direction renders at a time; a newer direction typed meanwhile replaces
  one that has not started yet.
- **A seed prompt describes action that starts from your image.** It cannot move the
  scene to another place, change the look or add a new setting: the pinned model always
  starts from the image as uploaded. Describe what the people in the picture do.
- Write directions as visible action ("she sets the table", "he nods slowly"). The CPU
  director turns them into a detailed prompt grounded in the current frame; *History*
  shows what was rendered.
- If something fails (for example the GPU worker crashes), the scene keeps playing, the
  status line names the failure in one line, and the next direction starts a fresh GPU
  worker automatically.

### HTTP API

The page uses the loopback HTTP API (S07):

| Route | Purpose |
|---|---|
| `POST /api/seed` | Multipart `image` plus an optional `seed_prompt` (and `direct=true` to send it to LTX as typed). Image only = the image is the first scene (literal anchor); with a seed prompt, an opening action renders from it first. Starts a new scene at the size chosen in Settings; returns `epoch` and `revision`. An optional `frame` JSON part `{"x", "y", "w", "h"}` (the image's pixels, the scene's shape) says where to cut the image; without it the cut is placed around the faces. |
| `GET /api/page-rules` | The rules the page checks before it sends, from the code that enforces them: `references` (`max_references`, `max_subjects`, `label_chars`) and `cast` (`trigger_pattern`, `buckets`, `min_box_side`, `upscale_side`); the page starts with the same values until they load |
| `GET /api/uploads/limits` | The size the page reduces each kind of image to before sending it (`start.cover`, `reference.long_side`, `cast.long_side`) and the server's per-image limits (`bytes`, `pixels`); see *Big images*. |
| `POST /api/seed/frame` | Multipart `image`: where it would be cut for the next scene (`box`, `axis`, `faces`, `reason`: `faces` or `center`, and `note`). Nothing is kept. |
| `/api/references` | The current scene's reference images: `GET`; `POST` multipart `image`, `label` (optional: blank is named "Person N" / "Background"; the same label is the same person), `role` (`subject` or `background`) adds one; `PATCH /api/references/{id}` JSON `{"label", "role"}`; `PUT /api/references/{id}/image` multipart `image` replaces the image; `DELETE /api/references/{id}`; `PUT /api/references/order` JSON `{"order": [ids]}`. `POST /api/seed` also takes up to five `reference` images with a `references` JSON part `[{"label": "Anna", "role": "subject"}]`. A change applies from the next segment. |
| `/api/cast` | The cast: `GET` (actors, photos, boxes, crops, captions, caption progress); `POST /api/cast/actors` `{"name"}`; `PATCH /api/cast/actors/{id}` `{"name", "trigger", "lora", "lora_training"}`; `DELETE` it; `POST /api/cast/actors/{id}/photos` multipart `image`; `PUT /api/cast/photos/{id}/box` `{"face": n}` or `{"box": {x, y, w, h}}`, plus `framing` (`head`/`body`) and `orientation` (`landscape`/`portrait`); `PATCH /api/cast/photos/{id}` `{"caption", "view"}`; `POST .../caption` drafts again; `DELETE` a photo. `GET /cast/{actor}/{file}` serves a photo or crop. `POST /api/references/actor` `{"actor"}` fills a subject of the current scene; `POST /api/seed` takes a `cast` part (a JSON list of actor ids). `POST /api/cast/actors/{id}/train` trains the actor's identity LoRA (202; 409 with the reason when it cannot start); `POST /api/cast/training/cancel` cancels it; `GET /api/cast` carries `training` (the running job, each actor's last job) and each actor's `training_set`; `GET /api/state` carries `renders_paused` while a LoRA trains. `PUT /api/cast/actors/{id}/lora-reference` `{"photo_id"}` makes a cropped photo the reference image of the actor's LoRA (each actor carries `lora_reference`, `scene_image`, `can_join`); `GET /api/cast` carries `orphan_loras` and `POST /api/cast/loras/{id}/restore` recreates the actor of one. Reference sheets: `POST /api/cast/actors/{id}/sheet` makes every view (optionally `{"outfit": text}`: dressed in that outfit; 202; 409 with the reason, e.g. no image model), `POST .../sheet/views/{kind}/redo` renders one view again (optionally `{"face": photo id, "outfit": photo id or null}`: from the photos picked), `POST .../sheet/views/{kind}/use` uses it (`POST .../sheet/use-all`: every view), `POST /api/cast/sheets/cancel` cancels; `GET /api/cast` carries `sheets` (the job, the image model) and each actor's `sheet` (views with the photos each was made from, card). |
| `POST /api/scene` | JSON `{"instruction": "...", "direct": false}`: the next direction (kept verbatim, at most 2000 characters; `"direct": true` = director off, sent as typed). Returns its `revision`. Sent before the scene's opening is committed, it waits. |
| `POST /api/scene/redo` | JSON `{"slot": <the segment's first revision>, "instruction": "...", "direct": false, "hold": null}`: a new take of that segment of the current scene (the latest: a free new take; an earlier one: start and end kept). `202` with `revision` and `mode` (`latest` or `body`); `404` for no such segment; `409` with the reason when it cannot be made now. `GET /api/state` lists each segment's `takes`. |
| `PUT /api/scene/takes/{slot}` | JSON `{"revision": n}`: play that take of the segment (`409` when it cannot switch now, or for an earlier segment's take that ends elsewhere). |
| `GET /api/state` | The scene's segments in order, the current action and anchor media URLs, preview, rendering status, recent directions, preferences, the startup recovery report, the read-only model selection (`diagnostics.models`) and media storage (`diagnostics.media`). |
| `GET /api/events` | Server-sent events of every state change, resumable with `Last-Event-ID` (or `?after=<seq>` from the state). |
| `PATCH /api/preferences` | The render size for the next new scene: `{"width": 768, "height": 448, "fps": 24}` (576x320, 768x448, 1024x576, 1280x704 or 1536x896 at 24 FPS). Saved and restored at the next launch; a running scene keeps its size. |
| `GET /api/settings` | The editable prompts (text, shipped default, edited or not) and the size choices with their measured action time. |
| `PUT /api/settings/prompts/{id}` | JSON `{"text": "..."}`: save an edit of `director_system` or `appearance_request` (applies from the next direction). |
| `POST /api/settings/prompts/{id}/restore` | Back to the shipped text. |
| `PUT /api/settings/identity-hold` | JSON `{"enabled": true}` (optionally `"mechanism": "ingredients"` or `"msr"`): switch Identity hold and/or choose its mechanism (applies from the next segment; Ingredients, and leaving a scene that uses it, from the next scene; saved). `409` with the reason when no usable mechanism is loaded. `GET /api/settings` and the `references` part of `GET /api/state` show its state (`identity_hold`). |
| `PUT /api/next-scene` | JSON `{"preparing": true, "hold": false}`: the page opened (`true`) or closed the starting-image panel and its Preserve styling choice (`hold`); while it is open the idle GPU worker switches early to the next scene's model (and klein loads early for a held new scene). `GET /api/state` shows `gpu`: what the GPU does ahead (`indicator`: `warming_up`, `switching`, `loading_image_model` or none) and the worker's warm-up. |
| `PUT /api/scene/hold` | JSON `{"enabled": true}`: the current scene's Preserve styling switch (the end-frame hold; experimental; saved with the scene; `409` without a scene). `POST /api/scene` takes `"hold": true/false` (the direction's toggle; absent: the switch decides) and `POST /api/seed` a `hold` field (the new scene's switch). `GET /api/state` shows `hold` and, per revision, what its render did (`hold`: held, or not held and why). |
| `PUT /api/settings/tone-hold` | JSON `{"enabled": true}`: switch Hold opening look (applies from the next segment; saved; no reload). `GET /api/settings` and `GET /api/state` show its state (`tone_hold`). |
| `POST /api/playback` | Lease heartbeat/release for the media the player holds (kept across restarts until they expire). |
| `GET /api/deletion` | `?kind=scene&epoch=N`, `kind=segment&epoch=N&slot=S` (the segment's first revision), `kind=entry&revision=R` (a history entry or take) or `kind=all`: what that delete would remove, without changing anything (counts, `files`, `bytes`, `in_use`, `exports`, `ends_scene`, and `blocked` with the reason when it cannot be done now). `404` for no such scene, segment or entry; `409` when it cannot be deleted. |
| `DELETE /api/scenes/{epoch}`, `/api/scenes/{epoch}/segments/{slot}`, `/api/history/{revision}`, `/api/scenes` | JSON `{"confirm": true}` (required): delete a scene; a segment and every later one of its scene; a history entry without video or a take that does not play; every scene (keeps the cast, LoRAs, sheets, settings and models). Returns what went (`freed`, and `deferred`: files in use, removed when let go; `ended_scene` when the current scene ended). `404` / `409` with the reason, as above; `422` without the confirmation. |
| `GET /media/{id}/{file}` | Published media and the normalized upload, with HTTP range requests; `action.fmp4` is a segment's action remuxed for the player's gapless timeline. |
| `GET /api/scene-context`, `GET /api/director/context`, `GET /api/director/status` | Read-only diagnostics. |

Security: only `Host: 127.0.0.1:<port>` or `localhost:<port>` is answered, and a
cross-origin or cross-site request is refused. Every POST/PATCH needs the
per-launch token cookie that loading `/` sets (HttpOnly, SameSite=Strict); a
script or another tool first loads `/` with a cookie jar. Submissions accept an
`Idempotency-Key` header, so a retried request does not create a second revision.

## Update

```powershell
pwsh -NoProfile -File scripts\update.ps1
```

Updates are explicit: the app never updates itself, and an update never runs at
startup. `update.ps1`:

1. refuses while the app (or any other program from this clone) is running, and
   while the clone has local changes; nothing is changed then;
2. runs `git pull --ff-only` on the current branch (never a merge or a rewrite);
3. prints the new commits and the areas they touch (Python packages, pinned
   tools, model pins, browser UI, database schema, ...);
4. runs `bootstrap.ps1`, which re-syncs `.venv` exactly from the new `uv.lock`,
   re-verifies the pinned tools and rebuilds `web\dist` when its sources changed.
   It adds `-Models` only when `models.lock.json` changed, and keeps the dev group
   if it is installed (or pass `-Dev`);
5. records the step in `.local\logs\update.log` and prints the rollback command.

A change to the scene database layout is applied by the app at its next start,
after it saves a backup next to the database (`state.sqlite3.v<N>-<time>.bak`).

**Rolling back** (printed by the update with the exact commit):

```powershell
git reset --keep <previous commit>
pwsh -NoProfile -File scripts\bootstrap.ps1
```

If the newer version already migrated the database, the older version refuses
it; copy the `.bak` it saved back over `.local\data\state.sqlite3` (with the
app stopped).

## Doctor

```powershell
pwsh -NoProfile -File scripts\doctor.ps1          # add -Deep to re-hash the ~75 GB of model files
```

The doctor changes nothing. It prints one line per check, `OK`, `WARN` or `FAIL`,
with the fix for anything that is not OK, and exits with code 1 if anything
FAILs. It checks Windows and PowerShell, Git, the base CPython 3.12, `.venv`
against `uv.lock` (`uv sync --check`) and `pip check`, the pinned `uv` and
llama.cpp file hashes, FFmpeg's version, encoders and hash, whether `web\dist`
matches its sources (it asks for Node.js only when a rebuild is needed), the
NVIDIA GPU and driver (`nvidia-smi`), free disk on the clone's drive (counting
models still to download), RAM, both model bundles (sizes against the verified
manifest; `-Deep` re-hashes them), whether you are logged in to Hugging Face
(yes/no from `hf auth whoami`; the token is never read or shown), model
overrides, the scene database's schema version, the media folder against its
2 GiB ceiling, and whether the port is free (`-Port <n>`). Example:

```
OK    gpu: NVIDIA GeForce RTX 5090, driver 616.64, 32607 MiB
FAIL  models.ltx: LTX-2.5 bundle: not installed  -> fix: accept the license at https://huggingface.co/Lightricks/LTX-2.5, run .venv\Scripts\hf.exe auth login, then pwsh -NoProfile -File scripts\bootstrap.ps1 -Models (about 71 GB)
```

## Troubleshooting

| You see | Do this |
|---|---|
| `[start] Not installed yet (no .venv)` | `pwsh -NoProfile -File scripts\bootstrap.ps1 -Models` |
| `[start] The browser UI is not built` | Install Node.js 24, then `pwsh -NoProfile -File scripts\bootstrap.ps1` |
| `FAIL  models.ltx: ... not installed` (from `start.ps1` or the doctor) | Accept the LTX-2.5 license, `.venv\Scripts\hf.exe auth login`, then `bootstrap.ps1 -Models` (see *Install*) |
| `FAIL  port: 127.0.0.1:8765 is in use by another program` | `start.ps1 -Port <another port>` |
| `WARN  port: the app ... is already running` | It is already open at that URL; or stop it with Ctrl+C in its console |
| `FAIL  venv-sync` or `FAIL  pip-check` | `.venv` was changed by hand (`pip install`, `hf update`): `pwsh -NoProfile -File scripts\bootstrap.ps1` restores it from `uv.lock` (add `-Dev` for tests) |
| `FAIL  web: web\dist is older than the web sources` | `pwsh -NoProfile -File scripts\bootstrap.ps1` |
| `FAIL  ffmpeg` | Install FFmpeg 8.0.1 (gyan.dev full build) and run `bootstrap.ps1 -FFmpegDir <folder with ffmpeg.exe>` |
| `FAIL  gpu: nvidia-smi not found` | Install the current NVIDIA driver |
| `GPU worker warm-up failed (the first scene retries)` | The first scene tries again; the reason is in `.local\logs\gpu-worker.log` |
| `The last direction failed: WorkerCrashed: GPU worker failed ...` | Type the direction again: the next direction starts a new GPU worker (about 75-80 s). The full error is in *History* (hover it) and in `/api/state`; if it repeats, run the doctor and check free RAM |
| `FAIL  database: schema version N is newer` | You went back to an older version: update again, or restore the `.bak` that version saved |
| Bootstrap fails with `Filename too long` | Setup writes files up to ~220 characters below the clone. Enable Windows long paths (as administrator: `New-ItemProperty -Path HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem -Name LongPathsEnabled -Value 1 -PropertyType DWORD -Force`) or clone into a shorter folder such as `C:\src`; bootstrap already turns on Git's long-path support for its own Git calls |
| `[update] Local changes in the clone` | Commit, stash or revert them; the update changed nothing |
| `[update] The app or another program from this clone is running` | Stop the app (Ctrl+C) and rerun |
| Anything else | `pwsh -NoProfile -File scripts\doctor.ps1`; logs are in `.local\logs\` (`gpu-worker.log`, `director-llama-server.log`, `update.log`) |

## Running tests

```powershell
.venv\Scripts\python.exe -I -m pytest -q
npm --prefix web test
```

The default run uses mocks, in-memory data and short real FFmpeg/process
contracts; it needs the `-Dev` bootstrap but no models or GPU. The FFmpeg
contracts use the folder named by `IATDN_TEST_FFMPEG_DIR`, else the FFmpeg
bootstrap recorded, else `ffmpeg` and `ffprobe` on `PATH`; without any of
them they fail and name the places they looked. It includes a
browser contract (`tests\contract\test_browser_player.py`, about 15 s) that
drives the built `web\dist` in the system Microsoft Edge, headless, against the
real app with fake rendering; it skips without Edge or a built `web\dist`. No
browser is downloaded. `npm --prefix web test` runs the frontend unit tests
(vitest; set `npm_config_cache` to `.local\cache\npm` to keep npm's cache in
the clone).

Running on several processes is opt-in (pytest-xdist, in the dev group). A
parallel run leaves out the tests marked `serial` (the browser join timings
and the machine-wide FFmpeg process check) and says how many; run them
alone afterwards:

```powershell
.venv\Scripts\python.exe -I -m pytest -q -n auto
.venv\Scripts\python.exe -I -m pytest -q -m serial
```

A run always tests the checkout it runs in: it stops before collecting if
the test process, or the `python -I -m i_am_the_director_now...` children it
starts (the GPU worker, the image and training drivers), would import another
checkout's `src`. A second clone gets its own `.venv` over this checkout's
installed packages with one command, run from that clone (nothing is
downloaded; the installed `.venv` is only read):

```powershell
<this checkout>\.venv\Scripts\python.exe -I tests\checkout_venv.py
```

Two opt-in markers exercise real hardware and models; they are deselected by
default:

```powershell
# Real RTX 5090 / CUDA contracts; with the models downloaded this starts the GPU worker and renders
.venv\Scripts\python.exe -I -m pytest -m windows_gpu tests\windows_gpu

# Real CPU llama-server with the Gemma director bundle
.venv\Scripts\python.exe -I -m pytest -m director_live tests\contract\test_director_live.py

# Reference images and identity LoRA binding with the real director (scratch folders, a synthetic LoRA manifest)
.venv\Scripts\python.exe -I -m pytest -m director_live tests\contract\test_references_live.py tests\contract\test_lora_binding_live.py

# Cast captions drafted by the real director (scratch folders; the pinned YuNet when fetched)
.venv\Scripts\python.exe -I -m pytest -m director_live tests\contract\test_cast_live.py

# Model replacements across real launches (hard links; runs only while .local\models\overrides is empty)
.venv\Scripts\python.exe -I -m pytest -m director_live tests\contract\test_model_overrides_live.py

# A real scene end to end in headless Edge on scratch folders (about 8 minutes): gapless joins, both repeat modes, a restart
.venv\Scripts\python.exe -I -m pytest -m windows_gpu tests\windows_gpu\test_seamless_app.py

# start.ps1 in a hidden pseudo console: Ctrl+C after the GPU warm-up (GPU), and closing the console (CPU only)
.venv\Scripts\python.exe -I -m pytest -m windows_gpu tests\windows_gpu\test_console_lifecycle.py
.venv\Scripts\python.exe -I -m pytest -m director_live tests\windows_gpu\test_console_lifecycle.py

```

Run the real GPU tests one at a time in the foreground; `tests\windows_gpu\memwatch.py`
wraps one run with a memory log and a low-memory guard (see its docstring).

## Where things live

Nothing below is committed; `.venv\` and `.local\` are Git-ignored.

| Path | Contents |
|---|---|
| `.venv\` | CPython 3.12 environment synced from `uv.lock` |
| `.local\tools\` | Pinned `uv` and llama.cpp binaries |
| `.local\upstream\LTX-2\` | Read-only pinned LTX-2 source checkout |
| `.local\models\downloaded\<bundle>\` | Verified model files (`face-detector\` holds the Cast's YuNet model) |
| `.local\models\bundles.json` | Read-only list of the bundles verified on this machine |
| `.local\models\downloaded\video\ltx-2.5\<part>\` | The app's video model, one folder per part (`transformer`, `text_encoder`, `video_vae`, `audio_vae`, `spatial_upscaler`), its LoRAs (Ingredients, MSR) in `lora\<name>\` |
| `.local\models\downloaded\language\gemma-4-E2B\` | The app's language model (the director) and its vision projector, original file names |
| `.local\models\overrides\video\<model>\` | Your video model parts and LoRAs; overlays the app's model of the same name part by part (see *The model folders*); `trained\<actor>-<n>\` holds the actors' LoRAs the app trained on that model |
| `.local\models\overrides\language\<model>\` | Your director model (and projector); overlays the app's model of the same name part by part |
| `.local\models\downloaded\image\<model>\` | The app's image-edit models (Cast reference sheets, starting images, *Preserve styling*), their LoRAs in `lora\<name>\` |
| `.local\models\overrides\image\<model>\` | Image-edit models and LoRAs you install; overlays the app's model of the same name part by part (see *The model folders*) |
| `.local\config\ffmpeg.json` | FFmpeg location and hashes recorded by bootstrap |
| `.local\config\director.system.md`, `appearance.request.md` | Your edits of the built-in prompts (Settings); a missing file means the shipped original. An `idle.prompt.md` left by an earlier version is no longer read |
| `.local\config\guidance\` | Your own prompting guides for the director (same names as `config\guidance\tasks\` / `models\`); a missing file means the shipped guide where one is in use, an empty file switches it off. Also your own reference-sheet prompts (`tasks\sheet-views.md`, `tasks\sheet-views.<view>.md`; an empty template is not used) |
| `.local\cache\` | uv, Hugging Face and other download caches; `model-hashes.json` caches replacement-model SHA-256; `web-build.json` stamps the `web\dist` build |
| `.local\media\` | Generated media, capped at 2 GiB (see *Storage*): `staging\`, `published\`, `uploads\`, `trash\` |
| `.local\data\state.sqlite3` | Scene memory (SQLite): scenes, directions, scene context, preferences, model selection per launch, the cast (actors, photos, captions) and the LoRA detections |
| `.local\cast\<actor>\` | The cast's photos and crops (PNG, no metadata); outside the media storage limit |
| `.local\training\` | Actor LoRA training: `jobs\<job>\` (the copied crops, `dataset.json`, `config.json`, progress events), `results\<actor>-<n>\` (what each training learned: its samples and loss, removed with its LoRA). The trained LoRAs themselves live in the video model they were trained on: `.local\models\overrides\video\ltx-2.5\trained\<actor>-<n>\` (earlier versions in `trained\retired\`) |
| `.local\tools\training-venv\` | The trainer's own Python environment, built on the first training (the app's `.venv` is unchanged) |
| `.local\models\downloaded\video\ltx-2.5\training\` | The LTX-2.5 dev transformer (`diffusion_models\`), used only to train actor LoRAs; contained in the app's video model it trains for, never one of its render parts (before post-S13 T1 `.local\models\training-dev\`, no longer read) |
| `.local\logs\` | Logs: `gpu-worker.log`, `director-llama-server.log` (a new file at each start; the previous runs are kept as `.log.1` ... `.log.4`, at most 4 MiB each), `update.log`, `training.log` (the trainer's output) |

## Scene memory and restarts

The scene survives a restart. `.local\data\state.sqlite3` keeps small metadata
only - the starting image's mode and seed prompt, every direction as you typed
it with its resolved prompt and outcome, the latest committed scene (its bundle
and anchor frame), the short scene context the director reads, and your
preferences. Media stay files under `.local\media\`; no image bytes and no model
cache are stored in the database.

When the app starts again the whole scene is playable at once, from its first segment,
and the next direction continues from the end of its last segment, with the same scene context the
director would have had without the restart. A scene that was still rendering
when the app stopped is not replayed: it is marked interrupted in the history,
and its request is never counted as something that happened.

**Big images** (2026-11-25, the Owner's requests: "If I use a huge image, the system should just downscale it to
avoid errors like: the image exceeds 33554432 bytes" and "Shrink it to the size the video or training can use
then."). The page reduces an image to the largest size the app uses from it before sending it, and says so under the
picker (*Reduced from 8000×6000 to 1536×1152 to the size the app uses.*); an image already within that size and the
upload limits is sent exactly as it is. The sizes come from `GET /api/uploads/limits`: a starting image is scaled
to cover 1536×896, the largest render size (Fill cuts a window of the scene's size from the image scaled to cover it;
Fit and its image model need less), a reference image to 2048 pixels on its long side and a Cast photo to 4096
(what the server keeps of each; at 4096 a face only 7 % of a wide photo's height still gives a 768×448 training crop
without enlarging). The phone's EXIF orientation is applied; an image with transparency stays PNG, any other is sent
as a high-quality JPEG; a result still over 32 MiB is shrunk further. The server's own limits (32 MiB and 50 MP per
image) are unchanged. Every image picker (starting image, references, Cast photos, a LoRA's reference photo) offers
PNG, JPEG, WebP, BMP and GIF: the server takes the first three (`formats` in `GET /api/uploads/limits`), and a BMP or
GIF, or any other image the browser can open, is converted first whatever its size (PNG with transparency, else JPEG;
the note says *Converted from BMP to JPEG.*). A file the browser cannot open in another format (a TIFF dropped in
anyway) is not sent; the page says which formats work.

To start a new scene, upload a starting image: that begins a new scene and the
previous one is no longer continued. To forget scenes, delete them in the app (*Scenes*, *History*,
or *Settings* → *Storage* → *Delete all scenes*): that also frees their files and keeps your preferences. Deleting `state.sqlite3` and its
`-wal`/`-shm` files (with the app stopped) forgets all scenes and preferences; media already in `.local\media\`
are left alone. Before a future version changes the database layout it saves a
copy next to it (`state.sqlite3.v<N>-<time>.bak`).

## Storage

Generated media in `.local\media\` is kept under an internal ceiling of **2 GiB**. The
app cleans up after each new scene, when a new starting image is uploaded, every minute
and at startup. It never decides by age alone; it looks at what is in use.

Always kept:

- **every segment of the current scene**, with every take of it (*Redo*), however much it adds up to, so that
  *Repeat scene* never loses its beginning and *Use this take* can always switch back. A current scene above the ceiling stays complete; the status
  line and the log say so;
- the current starting image;
- whatever the player is holding: the player renews a short lease (30 s) on the clips it
  is showing or has preloaded, and those leases survive an app restart until they expire;
- the inputs and the half-written output of the scene that is rendering now.

Removed right away: leftovers of renders that were superseded, failed or interrupted,
media from earlier runs that no scene record refers to, and what you deleted (*Delete scenes,
segments and history* above; what is in use goes as soon as it is let go). Removed only when the ceiling is
reached: earlier scenes and earlier starting images, oldest first. Their directions stay in
the history (what you typed and the prompt used), without the video. A clip that is open
at that moment (for example while it is being sent to the browser) is skipped and removed
on a later pass.

Cleanup only ever touches `.local\media\`. Models (`.local\models\`, including your
replacements), the database, configuration and logs are never removed. Logs do not grow
without bound: each child-process log starts a new file at every app start and rotates at
4 MiB, keeping at most four older files (the previous runs, so a crash report survives a restart).

## Replacing models

### The model folders

The Owner's requests of 2026-11-24: *"It would be good if in settings you could see which model paths were used to
know if overrides worked."* - *"if more than one override is present, allow the user to pick and default to the
first found if no selection has been made."* - *"If no override is found (file disappears) fall back to the first one
found or fall all the way back to the default non-override."* - *"the image editing models have lora folders
present... that may need a reorganization where lora might need lora\model_name\lora_name to support the specificity
of lora."* - *"The redo of the layout and the lora directory structure should make it easier to provide default or
override lora for either the image generation or the video."* And on 2026-11-25 (post-S13 L6): *"If the system loads
it, it doesn't go in the overrides directory. If I load it outside of system configuration/download it goes in
overrides, otherwise the two get into contention. ... Overrides should act like an overlay/replacement when
available."* - *"I'm just wondering if lora belong as subfolders of the models, if I could still override those it
would keep everything for a given model contained"*. And (post-S13 L7): *"Everything for a model is contained in its
folder"*; video *"should be handled the same way so we could offer more than one contained video model"*; the director
is a role, not a model name.

Two trees of the same shape, told apart by **who put it there**, not by what it is; in each, every model is
contained in its own folder under its kind (`video`, `language`, `image`):

```text
.local\models\
    downloaded\     the system: what the app (and its maintainers, recorded in models.lock.json) fetched; never
                    changed by hand
        video\ltx-2.5\                 the video model (LTX-2.5 distilled)
            transformer\  text_encoder\  video_vae\  audio_vae\  spatial_upscaler\
            lora\<lora name>\          its LoRAs (Ingredients, MSR)
            training\                  the pinned dev transformer the Cast trains actor LoRAs from (training only,
                                       never rendered with)
        language\gemma-4-E2B\          the director's language model and its vision projector (original names)
        image\<model>\                 an image-edit model (Qwen-Image-Edit-2511, FLUX.2 [klein] 4B)
            lora\<lora name>\          that model's LoRAs (camera angles, Lightning, ...)
    overrides\      what you install by hand
        video\<model>\                 your video model, or your parts of the system's model of that name
            transformer\ ...           (any of the five part folders)
            lora\<lora name>\          your LoRAs for that model
            trained\<lora name>\       the actors' LoRAs the app trained on that model (Cast), each with its
                                       actor.json and reference image
            video-model.toml           optional: base = "ltx-2.5" (missing parts come from it), family = "ltx"
        language\<model>\              your director model (GGUF) and projector (mmproj), any file names
        image\<model>\                 your image-edit model, or your parts of the system's model of that name
            lora\<lora name>\          your LoRAs for that model
```

**More than one video model.** A second folder `video\<other>\` (in either tree) is a complete model, or names its
base in `video-model.toml` (`base = "ltx-2.5"`) and takes every part it lacks, and the base's LoRAs, from it. *Settings*
-> *Models* has a **video model** picker (with no pick the first found: yours first; a pick that is gone or refused
falls back to the first usable one, then to the system model as downloaded); it applies at the next scene start, like
every video pick. A model of another family (Wan, HunyuanVideo, ... from its `video-model.toml` `family` or its
transformer's tensor names) is listed **family not supported yet** and never loaded.

**The director is a role.** `language\<model>\` holds a Gemma 4 E2B-compatible GGUF and its vision projector under
their own file names; the app tells them apart by their GGUF headers (the projector's architecture is `clip`; when a
header cannot tell, of two files the smaller is the projector; anything else is *ambiguous*, listed, not used). Your
`overrides\language\gemma-4-E2B\` replaces the system model's files part by part (a folder with only the model GGUF
keeps the system projector). A **language model** picker lists every one, yours first; it applies at the next launch.

**Overrides are an overlay.** `overrides\<kind>\<model>\` lays over `downloaded\<kind>\<model>\` part by part. For a
video model each part folder you put there replaces the system's (several files in one part folder are candidates;
with none usable the system's file is used), each `lora\<name>\` replaces the system LoRA of that name. For an image model
`overrides\image\<model>\` lays over `downloaded\image\<model>\` part by part: each
component folder you put there (`transformer\`, `text_encoder\`, `vae\`, `scheduler\`, `tokenizer\`, ...),
`model_index.json` and each `lora\<name>\` replaces the system's of the same name, and everything you did not put
there comes from the system copy. So a folder holding only `lora\my-style\` adds your LoRA to the app's model, and a
folder holding only `transformer\` swaps in your fine-tuned transformer. A model of a name the system does not have
must be complete (it is listed as *incomplete* otherwise, and not used). Your entries come first: with no pick, the
first found is an override. *Settings* → *Models* shows each entry's source (*override* or *system*) and path, and
for a model each of its parts.

**The model folder names the base.** The app still detects each LoRA's model family from its file and checks it
against its model: a Qwen LoRA in the klein model's `lora\` (or an LTX LoRA there) is not used, and Settings and the
doctor say where it belongs.

**Old layouts keep working.** The video model's files in `.local\models\downloaded\ltx\`, the director's in
`downloaded\director\`, the slot folders `overrides\transformer\`, `text_encoder\`, `video_vae\`, `audio_vae\`,
`spatial_upscaler\` (parts of `ltx-2.5`) and `overrides\director\` (the override of `gemma-4-E2B`; a pair per
subfolder: a language model of that name), video LoRAs in `.local\models\lora\ltx-2.5\` and
`.local\models\overrides\lora\`, image models in the top-level `.local\models\image\`, LoRAs in
`.local\models\lora\<image base>\<name>\` or `.local\models\overrides\lora\<image base>\<name>\` and a LoRA folder
directly in an `image\` folder are used as before and flagged **move to <new path>** in *Settings* → *Models* and by
the doctor; move the folder (a rename on the same drive) and the flag goes. Moving files never changes a model's bundle
id: the id is made from each file's role, name, size and SHA-256, not from the folder it is in. The actors' trained
LoRAs live in `overrides\video\<model>\trained\` (before post-S13 L7 in `.local\training\loras\`, which is no longer
written; a LoRA is offered only for a video model of the family it was trained on).

**Settings* → *Models** lists every model the app uses: the video model's parts, its LoRAs, the director, the
image-edit models and their LoRAs, the duration head, BiRefNet and the face detector. For each: the file or folder
(relative to the clone), its source (*override*, *system (downloaded)*, *default (downloaded)*, *LoRA*, *trained*), whether
the running GPU worker (or director) has it **loaded**, what is **planned** when that differs (a pick waiting for the
next scene), and every refusal or fallback reason. The same is served at `GET /api/settings/models`. Since
2026-11-25 (the Owner's request: "the models section is huge and needs to be broken down a bit") it shows one group at a
time (a sub-tab each; a group with something shown in red that needs attention, such as a refusal, a fallen-back
pick, a missing model or video picks that could not be selected, is marked with **!**; a pending switch is only noted in
the group's status line). Each row shows the name, the source, the state, whether it is loaded
and its dropdown; paths, parts, notes and "move to" wait behind the row's **Details**, while a refusal, a fallen-back
pick or a missing model stays visible. A model's LoRAs are listed under it, one line each with their switches. Each
model is one row (the Owner's report of 2026-11-25: "Language model and director model both list and seem to show the
same model override"), marked with what uses it (*used by the director*, *used by scenes*, *used by reference sheets,
Generate and hold stills*); the files of the model in use are listed once, as its parts under its row, each with its
source, loaded state and its own dropdown (a video slot), while the director's dropdown and notes sit on its language
model's row. An image model that makes both the reference sheets and the end-frame hold's stills is one row too. The
rules for choosing and the old-layout / not-used lists are collapsed under **How models are chosen** (a short line
above says when there is something in them).

**Picking among several.** When a slot holds more than one candidate - several checkpoints in one override slot,
several director pairs (each in its own `director\<name>\` folder), several image-edit models, several LoRAs of one
role (Ingredients, MSR, camera angles, fast sampling) - its row has a dropdown. With no pick the **first found** is
used: case-insensitive name order (image-edit models and their LoRAs: yours before the system's, then by the sheet
recipe's family order, Qwen-Image-Edit then FLUX.2 [klein]; a fast-sampling LoRA by its step count, 8 then 4). Picks are saved with the preferences. A video
pick applies at the **next scene start** (the scene's model switch; a scene never switches models midway), an
image pick at the **next reference sheet**, the director pick at the **next launch**.

**The fallback chain**, per slot: your pick -> the first usable one found in that slot -> the shipped default (no
override). It is never silent: the reason is shown in Models in use and recorded with every render
(`provenance.models` in the segment's part manifest: the picks and each fallback note).

**LoRAs on and off.** Every LoRA has a switch in Models in use. What the app picks by role is on by default
(Ingredients and MSR by their role; the image LoRA of each role the sheet recipe uses). A LoRA of no known role (for
example a style LoRA) that **you** installed (`overrides\<kind>\<model>\lora\`, or the old `lora\ltx-2.5\`) is **on by
default** - an override is used when it is there - and can be switched off; one in the system's folder is off until you
switch it on. Unsupported formats (LoKr, LoHa, DoRA, ...) stay refused. A video LoRA has one switch; video LoRAs are
fused when the GPU worker loads, so a switch applies at the next scene start. A video LoRA that is neither Ingredients
nor MSR is an actor (`identity`) LoRA - a style LoRA too, since its file cannot say otherwise. Given to an actor in the
*Cast* it is fused only into the segments that actor is in (post-S13 L1); given to no actor (a style LoRA, say) it is
fused into every render, as before (post-S13 L1b), as long as its switch is on. A trained LoRA (in a `trained\` folder,
or whose header or `actor.json` names its actor) is never fused into every render: only its actor's segments use it
(post-S13 L1c).

**Image LoRAs per use (post-S13 L8).** An image LoRA has a switch for each use - **Reference sheets**, **Generate**,
**Fit** and **Hold stills** (the end-frame hold's end pictures) - shown as one row of switches under the LoRA; a use its
model cannot serve is shown disabled with the reason (a Qwen-Image-Edit LoRA for Generate or Hold stills: those use
FLUX.2 [klein] only). With no switch set:

| LoRA | Reference sheets | Generate | Fit | Hold stills |
| --- | --- | --- | --- | --- |
| yours (override), no known role | on | on | **off** | on |
| system, no known role | off | off | off | off |
| camera-angle | on | - | off | - |
| fast-sampling (Lightning) | on | - | on | - |

Fit keeps the photo's look, so a LoRA that changes the look is off for Fit unless you switch it on. A LoRA that is on
for a use is fused into that use's jobs at its `image-model.toml` strength (1.0 without one); FLUX.2 [klein] takes
LoRAs too (post-S13 L6; a LoRA in the original FLUX.2 naming, as ai-toolkit writes it, is mapped by diffusers' own
converter). **The steps follow the fast-sampling LoRA applied**: Lightning 8-step -> 8 steps, 4-step -> 4 (true CFG
1.0, Lightning's scheduler); none -> the model's own full-step settings from its model card (Qwen-Image-Edit-2511: 40
steps, true CFG 4.0, negative prompt " ", the model folder's scheduler; FLUX.2 [klein]: 4 steps, guidance 1.0). The
hold stills' resident klein is fused when it loads; when the LoRAs on for Hold stills change it is loaded again with
the new set (never a stale fusion). Each job's record lists the LoRAs it applied (with the use), the steps and CFG, and
every LoRA of the model it skipped, with why. A switch set before L8 (one switch for every use) still counts for every
use but Fit until you set a use's switch; that switch then takes its place. Fit keeps its default (post-S13 F2) until
you set Fit's own switch.

### Override parts

You can replace the CPU director model or single LTX components by dropping files into the part folders of
`.local\models\overrides\video\ltx-2.5\` (or of another video model of yours) and into
`.local\models\overrides\language\gemma-4-E2B\`. The part folder's name is the file's role. Override files are read
when the app starts (and again when you pick another candidate, for the next scene); a running scene never swaps
models. The downloaded files in `.local\models\downloaded\` are never changed. (The S11 slot folders
`.local\models\overrides\<slot>\` below are the old layout: still read, flagged "move to".)

| Part folder | Put | Must match |
|---|---|---|
| `language\<model>\` (old: `director\`) | a GGUF + its `mmproj` GGUF, any file names, told apart by header (+ optional `manifest.toml`) | A Gemma 4 E2B-compatible multimodal GGUF (fine-tune or other quantization) and its matching vision projector |
| `transformer\` | one or more `.safetensors` (+ optional `manifest.toml`) | The LTX-2.5 22B distilled transformer, in one of the weight formats below |
| `text_encoder\` | one or more `.safetensors` (+ optional `manifest.toml`) | The LTX-2.5 Gemma text encoder with projection, in one of the weight formats below |
| `video_vae\` | one or more `.safetensors` (+ optional `manifest.toml`) | The LTX-2.5 video VAE |
| `audio_vae\` | one or more `.safetensors` (+ optional `manifest.toml`) | The LTX-2.5 audio VAE |
| `spatial_upscaler\` | one or more `.safetensors` (+ optional `manifest.toml`) | The LTX-2.5 x2 latent spatial upscaler |

Each file of a slot is a candidate (see *Picking among several* above); one `manifest.toml` in the slot applies to
whichever is used.

**Your replacements are the default.** Every slot, the video transformer included, is used as soon as it
holds a valid file (the Owner's decision of 2026-11-23; it reverses the same day's switch to the official
transformer by default). To run once on the downloaded official files without moving yours, set
`IATDN_DISABLE_OVERRIDES=1` (or start with `scripts\start.ps1 -NoOverrides`); the tests and measurements do that.
It ignores the override slots and, since post-S13 L6, everything else you installed in the overlay: the image-edit
models and LoRAs under `overrides\image\` (and in the old places); the system's `downloaded\image\` stays in use.
Since post-S13 L7 it ignores the whole overlay: every video and language model part under `overrides\`, the LoRAs
under `overrides\` (`overrides-lora` names them alone) and the actors' trained LoRAs (`trained` names them alone; they
are then not even listed). The system's LoRAs (`downloaded\video\ltx-2.5\lora\`: Ingredients, MSR) and the old
`lora\ltx-2.5\` stay in use. To leave out every video LoRA but the trained ones, name them:
`IATDN_DISABLE_OVERRIDES=lora` (or switch them off in Settings); `image` names the image overlay alone.

At startup each non-empty slot is checked without loading any weights:

- **LTX slots**: the checkpoint must be complete (its header's data extent equals
  the file size) and, once decoded, have exactly the tensor names, shapes and
  dtypes of the downloaded component. The `transformer\` and `text_encoder\`
  slots read the weight formats below directly (nothing is converted on disk);
  the VAE and upscaler slots take the downloaded component's own dtypes only. A
  file meant for another slot (for example the audio VAE in `video_vae\`), a
  GGUF, a format not in the table, a truncated or still-downloading file or a
  sub-folder is rejected (with several candidates, the next one is tried).
- **Director**: both files must be complete GGUF; `model.gguf` must have the
  default's architecture (`gemma4`: layers, widths, attention heads), tokenizer,
  vocabulary size and a chat template; `mmproj.gguf` must be the same kind of
  vision projector, projecting to the model's width. Then the director must pass
  its real image test (it is shown a red square and must answer "red"). If that
  fails, the director starts on the downloaded default instead, and video is
  unaffected.
- `manifest.toml` is optional provenance and is validated when present (an
  unknown key, another family or another recipe rejects the slot). For the
  director: `family = "gemma4-e2b"`, `base_model`, `model_format = "gguf"`,
  `modalities = ["text", "image"]`, `projector_source`, `quantization`. For LTX
  slots: `base_model`, `recipe_id = "distilled-2.5-two-stage"`, `source`, `notes`.
  A manifest never makes a structurally different file acceptable.

Weight formats read by the `transformer\` and `text_encoder\` slots (detected
from the file header; the slot report names the format):

| Format (as reported) | What the file stores |
|---|---|
| `native BF16/...` | The downloaded component's own dtypes (read as stored) |
| `F16 cast to BF16`, `F32 cast to BF16` | Another float dtype |
| `plain F8_E4M3`, `plain F8_E5M2` | Unscaled FP8 tensors |
| `prequant scaled fp8` | FP8 `X.weight` with a scalar `X.weight_scale` (Lightricks' prequantized convention; `input_scale` is ignored) |
| `comfy float8_e4m3fn`, `comfy float8_e5m2` | ComfyUI FP8 layers (`comfy_quant` + scalar `weight_scale`) |
| `comfy scaled_fp8` | ComfyUI's older `scaled_fp8` marker + `scale_weight` |
| `comfy int8_tensorwise convrot g256` (or without `convrot`) | ComfyUI INT8 layers (`comfy_quant` + `weight_scale`), e.g. the "INT8 ConvRot" community files |
| `comfy asym_w4a8_int8 g16 convrot g256` | ComfyUI 4-bit layers (`comfy_quant` + `weight_codebook` / `weight_s_rel` / `weight_s_channel`), e.g. the "mixed w4a8 + int8" community transformers |

Every format is decoded tensor by tensor, while the model loads, into the
downloaded component's dtypes; the render recipe (FP8 transformer, streamed text
encoder) then runs unchanged. An INT8 text encoder is streamed from disk as INT8
and decoded on the GPU, so each new prompt reads about 14 GB instead of 25 GB. A
file whose format is not in the table is rejected with the format named, for
example `uses an unsupported weight format: ...: ComfyUI quantization format
'nvfp4' is not supported`; other ComfyUI formats (NVFP4, MXFP8, W4A4, W3A8/W5A8/W6A8),
per-row FP8 scales and GGUF weights are not read in this release. Layer configs that
ComfyUI keeps in the file header (`_quantization_metadata`) are read when they say
the same as the configs stored with the layers. A text encoder without its own
Gemma configuration (no `gemma_config` in the file header, e.g. a ComfyUI-layout
text encoder) is built from the downloaded encoder's configuration and tokenizer
with the override's weights, provided its weights match the downloaded encoder's
exactly; Settings → Models then says "weights: override; config and
tokenizer: default (override has none)".

A rejected slot keeps the downloaded default for that role; the other slots are
unaffected. Every launch gets bundle ids computed from the files actually used
(role, source, relative path, size and SHA-256 - plus, for a file decoded while it
loads, its format and the decoder version - and the LTX source commit, render
recipe and weight policy, or the llama.cpp build for the director). A replacement
file is hashed once and cached by path, size and modification time, so later
restarts are quick. Each scene records the bundle ids it was made with.

Where to see what happened: **Settings* → *Models** (above), and `GET /api/state` → `diagnostics.models`
(selected files, every slot with `selected`/`rejected`/`disabled`/`off` and the reason, its candidates, pick and
fallback notes, the director fallback, and the previous launch as `last_known_good`) and
`GET /api/director/status` → `models`. The same report is stored per launch in
`state.sqlite3` (`model_launches`).

### LoRAs

A LoRA changes the video transformer a little (for example to keep one person's
face). Video LoRAs are fused when the GPU worker loads (an actor LoRA only into the segments its actor is in, see
*Binding an identity LoRA to a person*); each has an on/off switch (and Ingredients and MSR a
picker when there are several) in *Settings* → *Models*, applied at the next scene start. A video model's LoRAs are
inside it: drop the `.safetensors` file **directly** into `.local\models\overrides\video\ltx-2.5\lora\` (its name
without `.safetensors` is its id), or into **its own folder** there:

```text
.local\models\overrides\video\ltx-2.5\lora\
    anna-ltx25.safetensors
    me\
        my-face.safetensors
        manifest.toml          (optional)
```

The system's own (Ingredients, MSR) are in `.local\models\downloaded\video\ltx-2.5\lora\`. (The old places,
`.local\models\lora\ltx-2.5\` and `.local\models\overrides\lora\`, are still read, flagged "move to".)

**No manifest needed.** The app reads what it needs from the file's header: the **kind** (an MSR reference
adapter by its `reference_slot_embedding` tensors, an IC-LoRA reference sheet such as Ingredients by its
`reference_downscale_factor` metadata, otherwise an identity LoRA), the **base model** (header metadata such as
`modelspec.architecture`, kohya's `ss_base_model_version` or `model_version`) and the **trigger** (`modelspec.
trigger_phrase`, the most frequent tag of kohya's `ss_tag_frequency`, or kohya's `<repeats>_<trigger>` dataset
folder); the strength is 1.0. What was detected, and from where, is shown in `diagnostics.models` and kept in
the app's database; the app never writes into your override folders. A file whose kind cannot be told is refused
with a message naming it and what is missing. A `manifest.toml` in the folder still **overrides** any of these
values:

```toml
base_model = "LTX-2.5 distilled"   # what the LoRA was trained for (reported, not checked)
strength = 0.8                       # -2 .. 2; the total multiplier (0 = loaded, but changes nothing)
kind = "identity"                    # "identity", "reference-adapter" or "reference-sheet"
trigger = "ohwx man"                 # the word it was trained with (see "Binding" below)
source = "https://..."               # provenance
notes = "..."                        # free text
```

- **How many:** at most 4 load: two `identity` LoRAs, one `reference-adapter` and one `reference-sheet`.
  Folders and files are taken in name order (yours, then the old places, then the system's; a name already taken
  by a higher folder is *replaced*); one more than that
  is refused with the reason and the app starts without it. For the reference adapter and the reference sheet your
  pick in Settings goes first.
- **Formats:** the usual LTX LoRA files: `<module>.lora_A.weight` /
  `lora_B.weight` or `lora_down.weight` / `lora_up.weight` pairs, with or without
  the `diffusion_model.` prefix, with or without `alpha` (folded in as alpha / rank).
  Refused by name: LoKr, LoHa, DoRA, full-weight or difference patches, kohya
  `lora_unet_...` names, and any text-encoder or VAE tensors (only the transformer
  takes LoRAs). A `reference-adapter` may carry extra tensors; an `identity` LoRA may not.
  The one reference adapter this build can use is **Licon MSR V2**
  (`LiconStudio/LTX-2.5-Multiple-Subject-Reference`, file `LTX-2.5-Licon-MSR-V2.safetensors`,
  Apache-2.0), a system download: `.venv\Scripts\python.exe -I -m i_am_the_director_now.models fetch --bundle
  licon-msr-v2` puts it in `.local\models\downloaded\video\ltx-2.5\lora\licon-msr-v2\`. Its slot embedding drives
  *Identity hold*. Like an `identity` LoRA (fused only into its actor's segments) it is fused only where it is used:
  **only while Identity hold is on**: with the switch off the renders are exactly those without the
  folder (the same GPU bundle id).
  A `reference-sheet` LoRA (kind `reference-sheet`, factor pairs only, `reference_downscale_factor` 1) is
  **Lightricks' LTX-2.5 IC-LoRA Ingredients** (`Lightricks/LTX-2.5-22b-IC-LoRA-Ingredients`, gated, LTX-2.x
  Community License; file `ltx-2.5-22b-ic-lora-ingredients-0.9.safetensors` in
  `.local\models\downloaded\video\ltx-2.5\lora\ic-lora-ingredients\` with `manifest.toml`: `kind = "reference-sheet"`,
  `strength = 1.0`), also a system download (`... models fetch --bundle ic-lora-ingredients`, after accepting its
  license on Hugging Face and `hf auth login`). It is Identity hold's **experimental** second mechanism: the scene's references (or the
  starting image) are composed into one reference sheet (per person a face close-up and the whole photo, the
  background, on black, no text) that conditions every new segment, and the prompt gets the model's two parts
  ("Reference sheet: ... Generated video: ..."). Like the adapter it is fused only while it is the mechanism in
  use with the switch on. Measured with one photo per person it **copied the sheet's layout into the video**
  instead of using it as a reference (`docs\build-provenance.md`, I7), so it is off by default and never chosen
  automatically when the adapter is installed; it waits for multi-view cast sheets. Its bundle is built on the
  **official** transformer, whatever is in `overrides\video\ltx-2.5\transformer\` (I8, see *Identity hold*).
- **Checks at startup (from the file header, no weights read):** every pair is
  complete, **every** target is a weight of the LTX-2.5 transformer (nothing is
  silently dropped), and the factor shapes fit those weights. `base_model` is
  shown as you wrote it: LTX-2.3 and LTX-2.5 LoRAs have the same shapes, so the
  app cannot tell them apart; a LoRA trained on another base can load and look wrong.
- **What happens:** when the video model is first loaded into RAM, each LoRA is
  added into the weights once (with dithered rounding, so small changes are not lost
  in the 8-bit weights); after that it costs nothing: the same RAM, the same render
  time. It works with the downloaded transformer and with a replaced one (for example
  the INT8 files). Your LoRA files are only read, never changed.
- **Where to see it:** `diagnostics.models` lists each LoRA (`gpu.loras`: path,
  size, SHA-256, strength, format, fuse rule) and each folder under `slots` as
  `lora/<name>` with `selected` or `rejected` and the reason. Adding, removing or
  changing a LoRA (or its strength) gives the GPU bundle a new id; an empty `lora\`
  folder keeps the id of a launch without LoRAs.
- **Turning them off** without moving files: the LoRA's switch in *Settings* → *Models* (from the next
  scene), or all of them for one launch with `IATDN_DISABLE_OVERRIDES=lora`.

#### Binding an identity LoRA to a person

A loaded `identity` LoRA can be **bound** to one person of the scene, so that its trigger
word reaches that person's part of the prompt. Example: a LoRA trained on "Anna" with the
trigger `ohwx woman`:

```text
.local\models\overrides\video\ltx-2.5\lora\anna\
    anna-ltx25.safetensors
    manifest.toml
```

```toml
base_model = "LTX-2.5 distilled"
strength = 0.8
kind = "identity"
trigger = "ohwx woman"
```

1. Put the folder in place and (re)start the app; `diagnostics.models` shows it as `selected`.
2. In the *Cast*, make the actor Anna (a photo with its box chosen) and pick `anna` in her **LoRA** list (an actor
   whose LoRA was trained in the app has it already).
3. In the scene's *References* panel, under *Cast in this scene*, add Anna with *Add actor*: her row shows
   *LoRA anna · trigger "ohwx woman"*. It applies from the next segment you direct, like any reference change.
   A reference photo also named `Anna` is one more photo of her and carries her LoRA; the trigger goes in once per
   mention. Since 2026-11-25 (the Owner's decision) a LoRA comes into a scene only with its cast actor: a loose
   reference photo has no LoRA list, and the API refuses a new binding on one (`PUT /api/references/{id}/lora`
   answers 409) while removing an earlier one stays possible.

**What the trigger does.** With the **director on**, the trigger is inserted, exactly as written
in the manifest, after every place where the prompt names the person by her label: the scene's
description "Anna: ..." becomes "Anna (ohwx woman): ...", and an action the director writes as
"Anna smiles" becomes "Anna (ohwx woman) smiles" (the label must match as you typed it, as a
whole word). If the prompt names her nowhere (for example after an appearance change rewrote the
description), "Anna (ohwx woman)." goes in front of it. With the **director off**, your text is
sent exactly as you typed it and nothing is added; a hint under the direction box lists the bound
triggers so you can type them yourself.

**Which renders use a LoRA (post-S13 L1, L1b).** LoRAs are loaded at startup (at most two actor LoRAs; a LoRA whose
switch is off is not loaded), but an actor's LoRA is fused **only into the segments whose cast includes that actor** -
the actor's slot is in the scene's references and the LoRA is given to the actor: a segment without the actor renders
without it, and a scene with two such actors uses both. A loaded LoRA you placed and gave to **no** actor is fused
into **every** render, as before L1; giving it to an actor in the *Cast* limits it to that actor's segments from the
next render, and taking it away makes it apply everywhere again. A trained LoRA without an actor (deleted, taken away,
or under *LoRAs without an actor*) is used **nowhere**: *Settings* -> *Models* says "not used: given to no actor (give it
to an actor in the Cast, or restore its actor)"; a scene that still shows a deleted actor's slot no longer fuses it. The bundle each segment rendered with is in its record (`gpu_bundle_id`). Adding or removing an
actor (or giving the actor another LoRA) inside a running scene applies from the next segment: before it the GPU
worker reloads once with the new set (the progress line says *switching model*); the scene's model (the transformer,
Ingredients or not) never changes inside a scene. *Settings* -> *Models* lists each actor LoRA as *used by the
segments <actor> is in* (or *used by every render* when no actor has it) and says when the running worker has it
fused. A LoRA bound to a plain photo by an earlier build only adds its trigger. To render without a LoRA everywhere, remove its folder (or
`IATDN_DISABLE_OVERRIDES=lora`) and restart.

- One LoRA per person and one person per LoRA (the Cast gives each LoRA to one actor); a
  background is never bound.
- A LoRA without a `trigger` can still be bound: it then only labels the person (nothing is inserted).
- If a bound LoRA is no longer loaded after a restart (folder removed, refused or disabled), the
  panel shows it as *not loaded*, the scene keeps rendering without it and its trigger is not
  added; each segment's record says why. Remove the actor (or, for an earlier photo binding, its ×) to clear it.
- Each segment records its bindings and what was inserted (`references` of the revision in
  `/api/state`: `slots[].lora` and `triggers`).

**Running without your replacements (files stay in place):** set
`IATDN_DISABLE_OVERRIDES` before starting. `1`, `true` or `all` ignores the whole overlay (every part under
`overrides\`, its LoRAs, the trained LoRAs, the image overlay); a comma-separated list of names ignores just those (for
example `director`, `transformer,text_encoder`, `image`, `trained` or `overrides-lora`); unset, empty, `0` or `false` is the
normal behaviour. An ignored slot is reported `disabled` with the reason
"disabled by IATDN_DISABLE_OVERRIDES" (in `diagnostics.models` and in
`scripts\doctor.ps1`); its files are not read, and the bundle id is exactly the
one of an empty slot. A value naming no slot stops the start with the list of
valid slots. `scripts\start.ps1 -NoOverrides` ignores all of them for one run.

```powershell
$env:IATDN_DISABLE_OVERRIDES = 'director'; pwsh -NoProfile -File scripts\start.ps1
Remove-Item Env:IATDN_DISABLE_OVERRIDES   # back to normal in this console
```

**Rolling back:** stop the app, delete the slot folder (or the whole
`overrides\` folder), start again. To save disk space you can create a hard link
instead of a copy (`New-Item -ItemType HardLink -Path <slot>\model.gguf -Target <file>`,
same drive); deleting the link leaves the original file alone.

## The director prompt and the other prompts

`config\director.system.default.md` is the shipped instruction policy for the CPU
director. Edit it in *Settings* (or edit `.local\config\director.system.md` by hand): the
file holds only YOUR edit, and without it the shipped default is used, so an update's new
default takes effect by itself. (Before this version the app copied the default there on
first use; at the next start a copy that is identical to the default is removed, and a
copy you changed is kept.) Each edit applies to the next director request, not to one
already running. An invalid edit (empty, oversized, control characters or chat-template
tokens) is rejected and the last good revision stays in use. *Restore original* (or
deleting the file) brings back the default. The appearance-description request
(`appearance.request.md`) works the same way.
Every direction records the fingerprint (SHA-256) of each prompt it used.

The model switches and the prompts are independent: `IATDN_DISABLE_OVERRIDES` (see
*Replacing models*) still only chooses which model files load at start, and your prompt
edits apply to whichever director model runs. The *Director* switch decides per direction
whether any director runs at all; with it off, no director prompt is used.

Every scene starts with one fixed description of its people and setting: the
director writes it once from the scene's opening image, and every video prompt of
the scene begins with it word for word, followed by the action for your direction.
The director describes the people again only when your direction changes their
appearance, clothing or setting (for example "she puts on a coat"). The policy's
"Appearance description mode" and "Write only the action" sections control this; a
copy edited before this change lacks them, so use *Restore original* to take the new default.

## Project documents

| File | Purpose |
|---|---|
| `docs\architecture.html` | Canonical requirements, contracts and rationale |
| `docs\work-packages.json` | Slice order (S00-S15), dependencies and acceptance |
| `docs\dependency-pins.json` | Researched hardware baseline and direct version pins |
| `docs\implementation-readiness.md` | Reviewed implementation decisions and constraints |
| `docs\build-provenance.md` | What was observed on the target Windows machine |
| `components.lock.toml` | Pins and hashes for non-Python components (uv, llama.cpp, LTX source, FFmpeg) and the render recipe |
| `uv.lock` | Exact Python packages and hashes |
| `models.lock.json` | Model revisions, file sizes and SHA-256 |
| `THIRD_PARTY.md` | Third-party components and their licenses |
| `AGENTS.md` | Rules for coding agents working in this repository |

## Known limitations

Measured on the target PC; none of them blocks the release. Details and numbers are in
`docs\build-provenance.md`.

- **Redoing an earlier segment (experimental) can show its splice.** The kept last second is the old take's own
  frames, exactly, so the next segment still joins it without any change; but the new middle meets those frames with a
  small step in sharpness and contrast (in one of the two measured scenes it was the largest frame-to-frame change of
  the segment; pose and framing continue). Such a redo also takes about a third longer than a new direction. Redoing
  the latest segment has no such seam.
- **The camera is steadier, not locked.** Every direction continues from the frames that
  played just before it (the end of the previous segment), not from one still, so the framing and
  the motion carry across the cut: in the stability test the black-and-white close-up
  stays a close-up (before: the first direction cut to a wider colour shot) and the
  half-body table shot held its framing in the first direction (before: it zoomed in a
  little more with every direction, to a face close-up after five). An action can still
  move the camera: in the same test one later direction ("she smiles") pushed in from the
  half-body shot to a close-up of the face, and the following ones kept that close-up. The
  scene description the director writes can name a framing ("shown from the chest up")
  that differs from the picture, which invites such a push-in. A direction that asks
  for a camera move ("the camera pulls back to show the room") now gets that move instead
  of a held frame; the video model does not always render it, and the next direction can
  push in again.
- **A segment's length is a prediction (D6).** The duration head chose 2.3-3 s for quick actions and fit 12 of
  14 measured parts, but slow or travelling actions ("very slowly ... across the whole table", "walks to the
  window") came out at about 6 s and were cut off before they finished; the next direction can carry on. Without
  the duration head every segment is 10 s. With *Split directions into parts* on, the director sometimes splits a
  single long action in two (why it is off by default).
- **Short single actions stretched to 12 s can overshoot.** (Before D6, when every segment was 12 s.) A seed prompt such as
  "slowly turns his head" has been seen to keep turning until the face is out of view,
  which leaves a weak first frame (A0) for the next direction (R1). Describe a movement
  that ends in a held pose ("turns toward the window, then holds still").
- **Frame 0 is not pixel-identical to the anchor.** LTX reconstructs the conditioning
  frame at about 27-35 dB PSNR against it, so fine detail can shift slightly at the
  start of an action (S05/R1).
- **Every new prompt re-reads the text encoder from disk** (about 22.7 GiB, 12-15 s of
  each render) because 64 GB of RAM cannot keep it resident next to the other weights.
- **A join is continuous, not invisible in every scene.** Each segment continues the motion of
  the one before it, and its first frames are corrected toward the frame that really played, but the new
  segment is a new render: fine detail and texture can change slightly across a join. The picture
  change at a join measured 1.05-1.33 times the usual change between two frames of the
  surrounding clips (`docs\build-provenance.md`, E).
- **Identity is steadier, not locked.** Every prompt of a scene starts with the same
  description of the people and the setting, so a person's described age, hair, clothing
  and the background no longer change from direction to direction (before: 4-27
  attribute changes in a chain of five directions; now 0-1). The video model can still
  change a face or skin tone a little from clip to clip, mostly in the first direction.
  The description is written once by the small director and can be wrong (it has called
  a young woman "middle-aged", given her glasses she does not wear, or named a shirt that
  a close-up does not show); the wrong detail then stays for the whole scene. Upload the
  image again to start over. Over a longer scene faces still drift: in a ten-direction
  test both people had become visibly different people after three or four directions.
  Every direction now also sees the picture that opened the scene (or the result of the last
  requested change of look) as an extra reference: it keeps the framing and the setting a
  little steadier in the first directions, but it does not stop the faces drifting
  (`docs\build-provenance.md`, D5c). A larger render size does not stop it either: at
  1280×704 and 1536×896 the face matched the uploaded person better in the first one or two
  segments and then drifted as far as at 768×448 (`docs\build-provenance.md`, R1).
- **Reference images do not hold identity.** By default they only feed the scene's
  description (one short description per reference, by the small director, which can
  misdescribe a person or the room just like the scene description above, and sometimes
  still mentions people in a background image). *Identity hold* conditions the render on them
  through the Licon MSR adapter, but in the I5 tests it did not stop faces drifting, darkening or
  ageing over six segments (it kept the opening face closer and held the hood for longer); it is off
  by default. The experimental IC-LoRA Ingredients mechanism, measured with one photo per person
  (I7), reproduced the reference sheet's panel layout (side-by-side panels between black bars) in
  the video; with a card-style sheet it works only on the official transformer, which its scenes
  therefore use (I8: a scene switching to or from it costs a model swap and a cold first render).
  With Identity hold off everything renders exactly as before.
- **Clothing and new people are only partly tracked.** A direction that changes clothing
  ("he puts on a red scarf") or brings someone in ("a second person walks in") is carried
  out, and a requested scarf stayed on in the tests, but the small director updates the
  scene's fixed description only part of the time (for clothing about half the time), so
  later prompts may still describe the old look.
- **No visual fact check.** Nothing inspects the rendered frames: the scene memory keeps
  what you asked for and what was rendered, never what is actually visible ("observed
  facts" stay empty). The small CPU director can also misdescribe what is in the frame
  (in 1 of 20 test prompts it called a woman "the man").
- **Director prompt example (fixed after the release run).** Up to S13 the shipped director
  prompt described one concrete person as an example (the test image's "young woman in the
  light grey hooded jacket"), and the small director copied it into other scenes: 6 of 40
  portrait test prompts gave the bearded man a hooded jacket. The prompt now has no concrete
  person example (0 of 40). If you edited the director prompt, your edit keeps the old
  text; *Restore original* in Settings takes the new default.
- **Headless measurements.** The timings above come from headless Edge; a headed
  browser with other tabs and applications open was not measured.
- **Deleting (X1) has a few edges.** A take whose last frame is the current scene's reference frame (the result of a
  requested change of look) cannot be deleted while it is. Another browser tab that is *watching* an earlier scene
  when it is deleted keeps showing what it already loaded until it is reloaded. A deleted file still held by a tab
  that was closed without letting go is removed when that tab's lease runs out (within about 90 s).

## Future iterations (not in this release)

- Openings in a new setting from an image (an LTX edit LoRA; the Owner is researching it).
- Variable-length segments and several actions in one direction.
- Continuing an earlier scene (earlier scenes are view-only).
- Keeping the text encoder resident on machines with more RAM (removes the per-prompt
  re-read).
- **S14**: a native NVFP4 Windows build of the LTX kernels.
- GGUF weights for the LTX slots (together with S14 or later); today they are rejected.
- **S15**: further performance tuning.

## Status

**S00-S13 are complete; version 0.1.0 is the first working release.** S14 (native NVFP4
Windows build) and S15 (further performance tuning) are deferred enhancements and
were not started.

Landed:

- **S00** Repository bootstrap and clone-local environment
- **S01** Pinned dependencies (`uv.lock`, `components.lock.toml`) and verified model assets
- **S02** CPU visual director, opening resolution and editable prompt
- **S03** Resident LTX GPU worker (protocol v1) with Windows CPU-offload support
- **S04** FFmpeg action packaging, exact last-frame anchor and atomic bundle publish
- **S05** Opening anchors for literal and seeded scenes (first built as animated idle loops; the idle loop was removed in E)
- **S06** Pure scene coordinator, anchored commits and the real director-to-publish runtime
- **S07** Loopback HTTP API: uploads, directions, state, server-sent events and ranged media, with Host/Origin checks and a per-launch request token
- **S08** Widescreen browser player, starting image, direction input, status and history
- **S09** The browser playback engine (rebuilt in E as one gapless scene timeline)
- **S10** Persisted scene memory (SQLite) and restart recovery: the last committed scene and its director context resume after a restart
- **S11** File-drop model replacements, validated at launch, with recorded bundle identity and fallback to the downloaded defaults
- **S12** Media cleanup under a 2 GiB ceiling that never removes the current scene, leased or in-use media; durable playback leases; startup cleanup of interrupted work

- **S13** The Windows release: `update.ps1` and `doctor.ps1`, friendly `start.ps1`
  checks with `-Open`, the startup warm-up of the GPU worker, Ctrl+C / console-close
  shutdown, version 0.1.0, and the real acceptance on the target PC (a literal and a
  seeded session, a prompt edit, a GPU worker crash and a killed app, each recovered).
- **E** Seamless segments: the idle loop is gone; 12 s segments at 768×448 that continue from the last
  action's tail; one gapless playback timeline with Repeat scene / Repeat segment; the whole current
  scene is kept.
- **D6** Segment length and parts: each segment is 2-10 s long, its length predicted by the official LTX-2.5
  duration head from its prompt (10 s when it cannot be); with *Split directions into parts* on (Settings, off
  by default) a direction with several actions is split by the director into up to four parts, one segment
  each, queued and played in order.
