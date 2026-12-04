# I Am the Director Now

A local video director for Windows. Give it a starting image, then type what happens next. Each direction becomes a
short segment with sound (2-20 s, as long as its action) that continues where the last one ended, so the scene grows
into one continuous movie while it plays.

A small director model on the CPU (Gemma 4 E2B via llama.cpp) turns your words into a detailed prompt, and the official
LTX-2.5 pipeline renders video and audio on your NVIDIA graphics card. Everything runs on your PC; the page is served
on `127.0.0.1` only.

**One person per PC.** The app accepts no connection from another computer, but any other program running on this PC,
under any account, can reach the local page and use the app as you.

## Highlights

- **Direct in plain words** while the scene plays; directions wait in a queue and are made in order.
- **Continuous scenes**: each segment starts from the real last frame of the one before.
- **End pictures and storyboards**: plan where a segment ends, or a whole sequence, in pictures first.
- **Your cast**: reference pictures, and actor LoRAs trained on your own PC.
- **Local and private**: no cloud service makes your pictures or videos.

[FEATURES.md](FEATURES.md) says what each one does and where its limits are. [USAGE.md](USAGE.md) says how to use the
app.

## What you need

One Windows PC with one NVIDIA graphics card. The app is tested on one machine: Windows 11 x64, an NVIDIA GeForce RTX
5090 (32 GB, driver 616.64) and 64 GB of RAM. Other cards and PCs are *untested*.

| | |
|---|---|
| OS | Windows x64 (tested: Windows 11). Linux and macOS are not supported: setup stops |
| GPU | An NVIDIA card with CUDA, compute capability 7.5 to 12.0 (RTX 20 series and newer). AMD and Intel cards are not supported. Only the RTX 5090 is tested |
| GPU driver | R580 branch or newer (the minimum for CUDA 13.x). No CUDA toolkit is needed |
| Video memory | 32 GB tested. Smaller cards: see [below](#smaller-cards) |
| RAM | 64 GB recommended; 48 GB works, more slowly. Less: see [below](#smaller-pcs) |
| Disk | About 80 GB for the default download (the models 75.7 GB, `.venv` 3.6 GB). Optional models add up to 77 GB. Scenes are kept until you delete them; new segments stop when less than 2.4 GB is free |
| PowerShell | PowerShell 7 (`pwsh`) |
| Git | On `PATH` |
| Python | 64-bit CPython 3.12 as `py -3.12` (`py install 3.12`; 3.12.10 is tested) |
| Node.js | 24 with npm (24.19.0 is tested), only to build the page during setup |
| FFmpeg | Nothing to install: setup uses an FFmpeg 8.0.1 full build already on this PC, or downloads the pinned one (235 MB) |
| Internet | For setup and the model downloads |
| Hugging Face account | Free, for the gated models (LTX-2.5 and the parts made from it). The app asks for the sign-in and the licenses when it first needs them |
| Browser | Microsoft Edge or another current browser that plays H.264/AAC |

Setup and the doctor do not check the Windows version, the driver's version or the card's generation: check those
against this table yourself (`nvidia-smi` shows the driver version).

### Smaller cards

- On a card with less than 25.1 GiB of memory (every 24 GB card too) the video model and the image model take turns:
  for a new picture the video model is unloaded, and the next segment loads it again. The page says when this happens,
  and it costs time.
- When the image model does not fit whole, it is loaded in parts: slower, the same picture. A card with less than
  about 6 GB cannot make pictures.
- LoRA training needs 28 GB of free video memory.
- These cases were checked on the RTX 5090 with the app offered less memory (24, 20, 16 and 12 GiB), not on real
  smaller cards. A card with less memory is not a slower card, and what a real card does when a segment does not fit
  is *untested*. At 768x448 segments of up to 20 s fit in 12 GiB; a 20 s segment at 1536x896 needs more than 14.4 GiB
  (calculated), so a 12 GB card is too small for that size, and 16 GB is not shown to be enough.

### Smaller PCs

- Below 52 GiB of RAM, or with less than 38.7 GiB available when the video model loads, the app runs the video model
  "lean": the same video, a little slower (about 0.5-0.7 s more per segment and 3.5-6 s more for new words).
- Below 46 GiB of RAM, *Settings* > *Models* > *Video* recommends the optional 4-bit model file, which needs less memory
  but looks different and is slower; nothing is picked for you. On a 32 GB PC the default video model does not load.
- Below 39.4 GiB of RAM the director starts off (your words go to the video model as typed) until you turn it on.
  Below about 35.8 GiB even the 4-bit model fits only with other programs closed.
- The image model runs lean on such PCs too. When the computer is short of memory for a picture or for the video model,
  the app says how much it needs.
- These limits are calculated from the measurements on the tested PC; no PC with so little memory was tested.
- Windows also counts the models' video memory against RAM plus the page file: the doctor warns when the two together
  are below 82.9 GiB and Windows does not manage the page file's size.

## Install

Run everything from the clone's folder in PowerShell 7.

1. **Set up the environment:**

   ```powershell
   pwsh -NoProfile -File scripts\bootstrap.ps1
   ```

   It names anything that is missing before it changes anything, then creates `.venv`, installs the pinned tools and
   packages, sets up FFmpeg and builds the page. It checks every download against its pinned SHA-256. FFmpeg: an
   8.0.1 full build in `C:\tools\ffmpeg-8.0.1-full_build\bin`, on `PATH` or in the folder you pass with
   `-FFmpegDir <folder>` is used; otherwise the pinned build is downloaded into `.local\tools\ffmpeg`. It is safe to run
   again. Never `pip install` into `.venv`: run bootstrap again to repair it. `scripts\start.ps1` also runs this step
   by itself whenever it is needed.

2. **Download the models** (optional: the app asks for what is missing when it needs it):

   ```powershell
   pwsh -NoProfile -File scripts\bootstrap.ps1 -Models
   ```

   This fetches the director (about 4 GB), LTX-2.5 (about 71 GB), the length model, BiRefNet and the face detector, and
   checks every file. LTX-2.5 is gated on Hugging Face: without access yet, bootstrap says so and finishes anyway.

3. **Start** the app: see [USAGE.md](USAGE.md#start-and-stop).

**The Hugging Face sign-in and the licenses are handled in the app.** You need no account to set up. When something
first needs a gated model, the app asks to download it, with an *Open license page* button, then asks for an access
token if this PC is not signed in. The token is kept by the Hugging Face library in its own per-user place, never in
the clone, the app's data or its logs.

**Optional models.** Whatever needs one asks first, then downloads and checks it
([when each is asked for](USAGE.md#models-the-app-downloads-when-something-needs-them)). To fetch one ahead of time:

```powershell
.venv\Scripts\python.exe -I -m i_am_the_director_now.models fetch --bundle <name>
```

| `<name>` | What it adds | Size |
|---|---|---|
| `flux2-klein-4b` | The image model: *Generate*, *Fit* → *Outpaint* and end pictures | 16 GB |
| `flux2-klein-4b-outpaint` | The outpaint LoRA that makes *Fit* → *Outpaint* reliable | 76 MB |
| `ltx-dev-transformer` | The LTX-2.5 transformer actor LoRAs are trained from (gated) | 42 GB |
| `duration-head`, `birefnet`, `face-detector` | Automatic segment lengths (gated), background removal, face boxes | 4 MB, 444 MB, 0.2 MB |

## Update

Close the app (Ctrl+C in its console), then:

```powershell
git pull --ff-only
pwsh -NoProfile -File scripts\start.ps1
```

Updates happen only when you pull. The start finds what the update changed (the packages, the pinned tools, the page) and runs setup for it before the
app starts. A model whose pin changed is asked for when something needs it. A database change is made at the next
start, after a backup next to the database (`state.sqlite3.v<N>-<time>.bak`), which the app deletes once that start
has passed its checks. An older version cannot open a database a newer one changed.

## Troubleshooting

Run the doctor first. It changes nothing and prints one line per check, with the fix:

```powershell
pwsh -NoProfile -File scripts\doctor.ps1          # -Deep also re-hashes the model files
```

| You see | Do this |
|---|---|
| `[bootstrap] Setup needs these first` | Install what it names, open a new console, then start again |
| `[start] Setup is needed first, but a program from this clone is running` | Close the app (Ctrl+C in its console) or the program it names, then start again |
| `[start] Setup did not finish` | Fix the problem setup printed above it, then start again |
| `FAIL  port: 127.0.0.1:8765 is in use` | `scripts\start.ps1 -Port <another port>` |
| `WARN  port: the app ... is already running` | It is already open at that address |
| `FAIL  venv-sync`, `FAIL  pip-check`, `FAIL  web` | Run `scripts\bootstrap.ps1` |
| `FAIL  ffmpeg` | Run `scripts\bootstrap.ps1` (it downloads the pinned FFmpeg when none is on this PC), or pass `-FFmpegDir <folder>` for one you have |
| `WARN  models.ltx`, `models.director`, `models.duration-head`, `models.face-detector`, `models.image`: not downloaded yet | Nothing to do: the app asks to download each one the first time something needs it |
| `WARN  models.training` | Only LoRA training needs it: the Cast asks to download it the first time you train |
| `WARN  models.picture-training` | Only the picture LoRA's training needs it: the Cast asks to download it the first time you train |
| `WARN  gpu` | The card is smaller than the tested one: see [Smaller cards](#smaller-cards) |
| `WARN  commit` | RAM plus the page file is below what the app can use at its peak: let Windows manage the page file size, or set it to the size the doctor names |
| `FAIL  database: The scene database ... is from an earlier build of the app` | Stop the app and move `state.sqlite3` out of `.local\data` (or delete it); the next start makes a new, empty one. The app never removes it for you |
| `FAIL  database: schema version N is newer` | This version is older than the database: update again (`git pull`, then `scripts\start.ps1`) |
| Bootstrap fails with `Filename too long` | Enable Windows long paths, or clone into a shorter folder such as `C:\src` |

Problems while using the app are in [USAGE.md](USAGE.md#troubleshooting).

## Known limitations

- Faces and identity drift over a longer scene. An actor's LoRA slows the drift but does not stop it, and reference
  pictures only describe the scene for the director: nothing holds a face to them.
- A join is continuous but not always invisible: fine detail can change slightly across it.
- A segment's length is predicted from its action; slow or travelling actions can be cut short.
- Redoing an earlier segment can show a small step where the kept last second begins.
- Each new prompt reads the text encoder (22.2 GiB) again from disk or the file cache: 17.9-21.0 s of each render on
  the tested PC with the director on (median 20.0 s; 15 renders after the first, timed in the video worker's log from
  loading the text encoder to the prompt's encoding done).
- The small director can misdescribe what it sees or miss part of a direction; its scene description carries on until a
  direction changes it.
- Asking someone to leave does not always take them out of the frame.
- A direction that changes the scene (a newcomer, a new look or light) waits for the director's second request, the
  scene description: 2.8-3.9 s more on the tested PC (median 3.5 s, about half of the director's time for such a
  direction; 30 measured directions, the CPU director on its own). A direction that changes nothing took the director
  1.9-3.6 s in all (10 measured).
- *Camera…* → *Handheld* does not make the camera shake: none of 16 measured shots with its words shook.
- On a smaller card or PC the app is slower ([Smaller cards](#smaller-cards), [Smaller PCs](#smaller-pcs)).

## More

- [USAGE.md](USAGE.md): using the app. [FEATURES.md](FEATURES.md): what it can do.
- [docs/models.md](docs/models.md): the model folders, your own models and LoRAs, and the prompt files.
- [CONTRIBUTING.md](CONTRIBUTING.md): reporting a problem, asking a question, and changing the code.
- Working toward 1.0.0: first a release candidate for the project owner (the [1.0.0 RC 1 milestone](https://github.com/rschuft/i-am-the-director-now/milestone/1)),
  then the first release (the [1.0.0 milestone](https://github.com/rschuft/i-am-the-director-now/milestone/3)).
- [SECURITY.md](SECURITY.md): reporting a security problem privately.
- [ACCESSIBILITY.md](ACCESSIBILITY.md): what works with assistive technology, and how to report a problem.
- [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md): how we treat each other.
- For developers: [ARCHITECTURE.md](ARCHITECTURE.md) (the structural map), [decision records](docs/adr/README.md),
  [requirements](docs/architecture.html), [HTTP API](docs/http-api.md), [dependency pins](docs/dependency-pins.json),
  [third-party licenses](THIRD_PARTY.md) and [rules for coding agents](AGENTS.md).
  - The pins are `uv.lock` (Python), `components.lock.toml` (uv, llama.cpp, the LTX source, FFmpeg, the render
    recipe), `models.lock.json` (model files and SHA-256) and `web/package-lock.json`. Never re-pin by hand;
    `bootstrap.ps1 -Lock` re-resolves `uv.lock` for maintainers.
  - Tests: `pytest -q -n auto` runs in parallel and leaves out the `serial` tests (run them with `-m serial`). FFmpeg
    for the tests comes from `IATDN_TEST_FFMPEG_DIR`, else bootstrap's record, never `PATH`. A second clone gets its own
    `.venv` with `<this checkout>\.venv\Scripts\python.exe -I tests\checkout_venv.py`, run from that clone. The
    `windows_gpu` and `director_live` markers use the real hardware and are opt-in.
- The app and the doctor show the version. NVFP4 transformer files are supported and kept 4-bit (see
  [docs/models.md](docs/models.md)).

## License

- The app's code is MIT-licensed: see [LICENSE](LICENSE).
- The models the app downloads are not part of it and keep their own licenses, listed in
  [THIRD_PARTY.md](THIRD_PARTY.md) (with the tools and packages setup installs).
- Videos rendered with LTX-2.5, and the LoRAs the app trains on it, fall under the
  [LTX-2 Community License Agreement](https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2_x) (the LTX-2.x
  agreement), which you accept on Hugging Face before the app can download the model.
