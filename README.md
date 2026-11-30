# I Am the Director Now

A local video director for Windows. Give it a starting image, then type what happens next. Each
direction becomes a short segment (2-20 s, as long as its action, with sound) that continues exactly
where the last one ended, so the scene grows into one continuous movie while it plays.

A small CPU director (Gemma 4 E2B via llama.cpp) turns your words into a detailed prompt; the official
LTX-2.5 pipeline renders video and audio on the GPU. The director sees the last frame, keeps a description of
the scene (who is in it, how they look, the place and the light) and decides the whole prompt itself: it
brings people in, changes a look or the light, or moves the camera only when your words ask for it. Everything runs on your PC, and the web page is
served on `127.0.0.1` only.

## What you need

| | |
|---|---|
| OS | Windows 11 x64, PowerShell 7 (`pwsh`), Git on `PATH`, internet access for setup |
| GPU | NVIDIA RTX 5090-class, 32 GB VRAM, a current driver (no CUDA toolkit needed) |
| RAM | about 64 GB |
| Python | 64-bit CPython 3.12 as `py -3.12` (`py install 3.12`; 3.12.10 is verified) |
| FFmpeg | Nothing to install: setup uses an FFmpeg 8.0.1 full build already on this PC, or downloads the pinned one (235 MB) into `.local\tools\ffmpeg` and checks it |
| Node.js | 24 with npm, only to build the page during setup |
| Browser | Microsoft Edge or another current browser that plays H.264/AAC |
| Disk | about 80 GB for the default download (models about 76 GB, `.venv` about 3.5 GB); about 217 GB with every optional model (measured 2026-11). The doctor and *Settings* → *Storage* show the real numbers. |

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
   repair it.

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
| `licon-msr-v2` | Identity hold (the reference adapter) | 2.2 GB |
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
| *Identity hold* turned on | Licon MSR V2 | it turns on after the download, without restarting the app | it stays off |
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
your own model files for one run. `start.ps1` never installs or downloads anything: if something is
missing it says which script fixes it and does not start.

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
5. **If the opening fails**, **Start again** opens a new scene from the same image, words and settings.

**On the bar**

- **The direction box** takes several lines: Enter sends, Shift+Enter starts a new line.
- **Camera…** adds a camera sentence ("The camera slowly pushes in.") on its own line at the end of the
  box, to edit or keep. Adding an actor to *Cast in this scene* adds "<Name> walks into the scene.", and
  removing one "<Name> leaves the scene."; undo the change before sending and its line goes again, as
  long as you have not edited it. Nothing is sent until you send the direction.
- **Director on/off**: on, the director writes the prompt from your words; off, your words go to LTX as
  typed, their lines joined into one paragraph (a period added where a line has none).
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
  - **Identity hold on/off** at the top of the panel, and with the new scene's references: the same
    switch as in Settings → Identity and look (turn it on or off in either; the other shows it). It
    applies from the next segment. Where it cannot be used now, the line under it says why (for example
    no reference adapter yet), as Settings does.
  - **Adding a picture**: after *Choose image* the row shows the picture (its thumbnail and file name,
    and a note if it was reduced) before you press *Add*; *Choose another* picks a different one and
    *Cancel* empties the row without adding anything.
  - **Pick the person**: the face detector looks at each picture. With one face it is chosen at once;
    with several, the card shows the picture with a marker on each face ("Several people: pick the one
    this is for") and you click the person it is for. Until then the whole picture is used, so it never
    holds up a direction. With no face found, drag on the picture to draw a box around the person. The
    director and identity hold then see only that person. You can change the pick or the box later.
  - **Face & hair** (a switch beside each person's role, off by default: on each reference and each
    actor in the scene, and already when you add one or choose the new scene's references and actors):
    the director
    describes only the person's face, hair, age, build and glasses, never the picture's clothes (it looks
    at the whole person, so the age and build stay as they are), and identity hold uses only the face and
    hair (through the reference adapter: one sheet of the person's face views on white, the head about half
    the frame high, so the scene keeps its own framing). Their clothes then come from the scene itself or from
    your words. Use it when a reference's outfit should not come into the scene. With no face found in
    the picture it stays on and the card says so: the director still describes only the face and hair,
    but identity hold uses the whole picture (or the box you draw).
  - **Faces of the starting image** (with *Identity hold* on): a scene started without references takes
    each face the face detector finds in its starting image (up to four) as a reference of its own, named
    Person 1, Person 2, ... from left to right, with Face & hair on and marked "From the starting image".
    Remove one or change its box like any reference; once removed, it does not come back in that scene.
    With no face found, no face detector or identity hold off, the whole starting image is used, as before.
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
which the video model gets) and its **end picture** (the moment the beat ends on, made by the image model in a few
seconds).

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
  itself, so a picture you liked is never thrown away. *Delete* can be undone right away (*Undo*, until the next
  change).
- **Make the video (n beats)** is its own step: it says what starts and about how long the video model takes per
  10 s of video on this PC, and sends nothing until you confirm. The beats go, in order, into the direction queue
  (a new scene starts with its opening and the other beats wait behind it, with the references and actors chosen in
  the starting-image panel); each beat's video ends on its end picture. *Make the video from here* (under *More*)
  sends one beat and the ones after it. Each beat starts from the real last frame of the segment before it, and the
  director writes its video prompt then, from the movement words. A beat is one segment: it is never split.
- **While it is made** each card says where its beat is ("In the video queue", "Video being made: about 20 s left",
  "Video made"). A beat that waits can still be edited or deleted; a beat being made cannot be changed, and a made
  one is duplicated to change it. *Stop* and *Retry* are the queue's own buttons; after *Stop* the box for the next
  beat has the focus again, so you can go on writing.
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
- **Identity and look**: *Identity hold* (condition renders on the reference images; the same switch
  is in the References panels) and *Hold opening look* (keep the opening's brightness and colour). Both
  are experimental and off: neither stopped faces drifting in its measurement.
- **Models**: the **Video** tab shows the video model's choices first: one **Model file** dropdown (each file
  with whose it is, its format and size; *Automatic* first; "Saved · used from the next scene" after a change), a
  **Text encoder** dropdown when there is a choice, the chosen file's own notes, and **LoRAs with this model
  file** (a switch and a strength each; the switches are remembered per model file; the identity hold adapter
  follows Identity hold). Everything else (the other parts, paths, formats, rules) waits under **More**. Model files
  and switches apply from the next scene; a video LoRA's strength from the next segment (the video model reloads,
  so that segment starts later), an image LoRA's from the next image job. A `strength` in a LoRA's
  `manifest.toml` is only the fallback when none is set here.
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
| `.local\logs\` | `gpu-worker.log` and `director-llama-server.log` (a new file at each start), `imagegen.log` (the image model) and `training.log` (the trainer), each kept to 4 MiB plus four older files; `update.log` |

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

```powershell
pwsh -NoProfile -File scripts\update.ps1
```

Updates happen only when you run this. It refuses while the app runs or the clone has local changes,
pulls fast-forward only, re-runs bootstrap (fetching models only when their pins changed) and prints the
command to roll back. A database change is applied at the next start, after a backup next to the
database (`state.sqlite3.v<N>-<time>.bak`). The app deletes that backup by itself as soon as the changed
database has started and passed its checks (it keeps it only when that start fails). So roll back before
you start the new version: an older version cannot open a database a newer one changed.

## Troubleshooting

Run the doctor first. It changes nothing and prints one line per check with the fix:

```powershell
pwsh -NoProfile -File scripts\doctor.ps1          # -Deep also re-hashes the model files
```

| You see | Do this |
|---|---|
| `[start] Not installed yet (no .venv)` | `scripts\bootstrap.ps1 -Models` |
| `[start] The browser UI is not built` | Install Node.js 24, then `scripts\bootstrap.ps1` |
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
| `FAIL  database: schema version N is newer` | You went back to an older version after the new one had started: update again (`scripts\update.ps1`). No backup is kept once an update started cleanly; the doctor names one only when a failed start kept it |
| Bootstrap fails with `Filename too long` | Enable Windows long paths, or clone into a shorter folder such as `C:\src` |
| `[update] Local changes in the clone` | Commit, stash or revert them |

## Known limitations

- Faces and identity drift over a longer scene; identity hold and the Cast's LoRAs slow it, they do not
  stop it.
- A join is continuous but not always invisible: fine detail can change slightly across it.
- A segment's length is predicted from its action; slow or travelling actions can be cut short.
- Redoing an earlier segment can show a small step where the kept last second begins.
- Each new prompt re-reads the text encoder (about 23 GiB) from disk: 12-15 s of each render.
- The small director can misdescribe what it sees or miss part of a direction; its scene description carries
  on until a direction changes it.
- Asking someone to leave does not always take them out: in the two GPU checks of "one of them leaves" the
  prompt named who leaves, and everyone stayed in frame. The director's description and prompt agreed on who
  left in 6 of 9 measured steps.
- The director's second request (the scene description) adds about 2-10 s to a direction that changes the
  scene (median 4.2 s measured).
- *Camera… → Handheld* was not confirmed: its shake is not visible on the contact sheets of its GPU check.
- The Cast's reference sheet maker and identity hold through *Ingredients* were removed (2026-11-29): identity
  hold is the reference adapter (Licon MSR) only. Scenes made with *Ingredients* still open, with their history;
  their new segments render on the default model. At its first start after the update the app deletes the
  Qwen image-edit and *Ingredients* model files it downloaded (only those, at their exact places and sizes), their
  download records and their folders, and says so in *Settings* → *Storage* (a folder holding a file of yours stays,
  named there).
- With identity hold on, a beat with a keyframe ends on the keyframe's pose and expression but not always on its
  exact framing (one GPU check: the last frame was close to the keyframe, reframed slightly).

Measurements: [docs/build-provenance.md](docs/build-provenance.md).

## For developers

- **Tests** (need `scripts\bootstrap.ps1 -Dev`; no models or GPU):

  ```powershell
  .venv\Scripts\python.exe -I -m pytest -q
  .venv\Scripts\python.exe -I -m pytest -q -n auto    # parallel, opt-in; leaves out the `serial` tests
  .venv\Scripts\python.exe -I -m pytest -q -m serial  # then those alone
  npm --prefix web test
  ```

  FFmpeg comes from `IATDN_TEST_FFMPEG_DIR`, else bootstrap's record, else `PATH`. A run always tests
  the checkout it runs in; give a second clone its own `.venv` (nothing is downloaded) with
  `<this checkout>\.venv\Scripts\python.exe -I tests\checkout_venv.py`, run from that clone. The
  real-hardware markers `windows_gpu` and `director_live` are opt-in; run them one at a time.
- **Pins**: `uv.lock` (Python), `components.lock.toml` (uv, llama.cpp, LTX source, FFmpeg, the render
  recipe), `models.lock.json` (model files and SHA-256), `web/package-lock.json`. Do not re-pin by hand;
  `bootstrap.ps1 -Lock` re-resolves `uv.lock` for maintainers.
- **Documents**: [architecture](docs/architecture.html) (requirements and contracts),
  [work packages](docs/work-packages.json) (slices and acceptance),
  [dependency pins](docs/dependency-pins.json), [implementation readiness](docs/implementation-readiness.md),
  [build provenance](docs/build-provenance.md) (what was measured, slice by slice, and the build history),
  [models and LoRAs](docs/models.md), [HTTP API](docs/http-api.md), [third-party licenses](THIRD_PARTY.md),
  [rules for coding agents](AGENTS.md).
- **Status**: version 0.1.0; S00-S13 complete, with the post-release slices listed in the work
  packages. S14 (NVFP4 transformer files, kept 4-bit; see [models](docs/models.md)) is done; S15 (further
  tuning) is deferred.
