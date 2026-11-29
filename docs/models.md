# Models, LoRAs and prompt files

Advanced reference for replacing the app's models, adding LoRAs and editing the prompt files. The
[README](../README.md) covers everyday use.

## The model folders

Two trees of the same shape, told apart by **who put it there**, not by what it is; in each, every model is
contained in its own folder under its kind (`video`, `language`, `image`):

```text
.local\models\
    downloaded\     the system: what the app (and its maintainers, recorded in models.lock.json) fetched; never
                    changed by hand
        video\ltx-2.5\                 the video model (LTX-2.5 distilled)
            transformer\  text_encoder\  video_vae\  audio_vae\  spatial_upscaler\
            lora\<lora name>\          its LoRAs (MSR)
            training\                  the pinned dev transformer the Cast trains actor LoRAs from (training only,
                                       never rendered with; downloaded when a training first needs it)
        language\gemma-4-E2B\          the director's language model and its vision projector (original names)
        image\<model>\                 an image-edit model (FLUX.2 [klein] 4B)
            lora\<lora name>\          that model's LoRAs (outpaint, ...)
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

**Downloads an operation asks for.** A model an operation needs is downloaded for it, after asking (one service
for the whole app, `models/downloads.py`). When an actor LoRA training needs the dev transformer, or BiRefNet (every
photo-background setting but *Keep*), and it is missing or does not match its pin, Train asks once, listing each model,
its size and the free space on its drive; *Download* runs the same fetch as `models fetch` (the pinned size and SHA-256
are checked before a file is moved into its place, the lock and `bundles.json` are updated, the Hugging Face sign-in
this PC already has is used), then the training starts; *Cancel* downloads and trains nothing. The same rule holds for
every other system model: the length model (a scene's automatic segment lengths), FLUX.2 [klein] 4B and its outpaint
LoRA (an *End keyframe*'s edit, *Generate*, *Fit* → *Outpaint*), BiRefNet (the training's backgrounds, *Generate*'s
cut-out actors), Licon MSR V2 (*Identity hold*, used without a restart: the models are selected again) and the face
detector (the Cast's and the references' face boxes,
from the OpenCV Zoo). The README lists when each is asked for and what *No* means. One download runs at a time; a
stopped or failed download leaves nothing in a model's place (*Retry* downloads it again), and nothing starts on its
own after a restart. A model you put in the overrides tree (your own image-edit model) counts: then nothing is asked.

**Gated models: the sign-in and the licenses in the app** (W16c). LTX-2.5 (the video model, the duration head,
the dev transformer) is gated on Hugging Face. Setup needs no account: the app starts
without the video model, and the first scene asks to download it. Every question for a gated model shows its *Open
license page* button; after *Download* the app checks the access before anything is downloaded (this PC signed in
with a token Hugging Face accepts, and the license accepted with that account) and says which is missing: a field
for an access token signs in (the Hugging Face library's own login; the token is never in the clone, the app's data
or its logs), and *Check again* continues. *Settings* → *General* signs in and out. A video model downloaded this
way is used at once: the models are selected again and the GPU worker starts on it, without a restart.

**The director and the training environment, asked for too** (W17). The director's model (`gemma-4-E2B`, ungated) is
fetched by setup when it can be; when it is missing the app still starts (the doctor says WARN, "the app asks to
download it"), and the first operation that needs the director asks for it with the same question: a direction or a
redo with the director on, a new scene whose opening is directed, *Retry*, a Cast photo's caption (asked once per
launch; *Draft again* asks each time) and a training that describes what it trains. *Download* fetches and verifies it,
then the director starts on it as at launch (llama.cpp's server on CPU, no restart) and what was asked goes ahead; the
photos waiting for a caption get theirs. *No*: that operation does not happen and its message says so; with the
director off, words still go to LTX as typed. A director that is there but does not verify or start is still a FAIL.
The **training environment** (`.local\tools\training-venv`: the pinned packages of `training/requirements.txt` with
their hashes, and the LTX-2 trainer at the pinned commit) is one more thing Train's question fetches when it is missing
or stale, shown with an estimated size (about 80 MB); *Download* builds it in the download's own process, *Cancel*
builds nothing, and nothing else builds it (a training job only uses it). Its stamp records the requirements by a
digest that does not depend on line endings, so a checkout with `core.autocrlf=true` and one without build the same
environment.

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
LoRAs live in `overrides\video\<model>\trained\` (earlier versions used `.local\training\loras\`, which is no longer
written; a LoRA is offered only for a video model of the family it was trained on).

**Settings* → *Models** lists every model the app uses: the video model's parts, its LoRAs, the director, the
image-edit models and their LoRAs, the duration head, BiRefNet and the face detector. For each: the file or folder
(relative to the clone), its source (*override*, *system (downloaded)*, *default (downloaded)*, *LoRA*, *trained*), whether
the running GPU worker (or director) has it **loaded**, what is **planned** when that differs (a pick waiting for the
next scene), and every refusal or fallback reason. The same is served at `GET /api/settings/models`. It shows one group at a
time (a sub-tab each; a group with something shown in red that needs attention, such as a refusal, a fallen-back
pick, a missing model or video picks that could not be selected, is marked with **!**; a pending switch is only noted in
the group's status line). Each row shows the name, the source, the state, whether it is loaded
and its dropdown; paths, parts, notes and "move to" wait behind the row's **Details**, while a refusal, a fallen-back
pick or a missing model stays visible. A model's LoRAs are listed under it, one line each with their switches. Each
model is one row, marked with what uses it (*used by the director*, *used by scenes*, *used by Generate, Fit and
keyframe edits*); the files of the model in use are listed once, as its parts under its row, each with its
source, loaded state and its own dropdown (a video slot), while the director's dropdown and notes sit on its language
model's row. An image model that makes both the starting images and the keyframe edits (W41; the end-frame hold's stills before) is one row too. The
rules for choosing and the old-layout / not-used lists are collapsed under **How models are chosen** (a short line
above says when there is something in them).

**The Video tab** (W39, 2026-11-29; the Owner: "It was confusing to pick the version of the video model that I wanted
and to turn off the two LoRA that fight with it."). Top to bottom: one line saying when changes apply (model files and
LoRA switches from the next scene, strengths from the next segment); **Video model** (with a picker only when there are
two or more video model folders); one **Model file** dropdown, the transformer: every usable file of the slot, each as
`<name> · your file | official · <format in a few words> · <size>` (an official file by what it is, "LTX-2.5
distilled" or "LTX-2.5 distilled NVFP4"; yours by its file name without `.safetensors`), "Automatic: <the file it
uses>" first; after a change "Saved · used from the next scene" beside it until the next change; a refused file is no
option (its reason is under *More*); the optional NVFP4 download under it while it is not downloaded. A **Text
encoder** dropdown of the same kind only when two or more files are usable. **Notes in this file**, collapsed, only
when the chosen model file's `__metadata__` holds human text: each value as written (the creator's words), never
interpreted; left out are `_quantization_metadata`, `format`, any key naming a quantization config and any value that
is a JSON object or array, and a value longer than 2048 characters is cut with "…". With a 4-bit (NVFP4) model file
and LoRAs on, one line says about how much main memory those LoRAs' factors take while rendering (their factor sizes
as BF16). **LoRAs with this model file**: the plain video LoRAs in name order, each one line (switch, name, a compact
strength, "your file" or "official"); a row never moves or renames when switched; Reset appears only when the
strength set here differs from what Reset brings back; the strength sentence is said once under the list. The
switches are **remembered per model file** (`lora-with:<video model>:<model file>:<LoRA>` in the picks): a switch
changed while a file is chosen applies whenever that file is used; with none stored for it the LoRA's own switch
(`lora-on:ltx-2.5:<LoRA>`, set before W39 or through the API) or its default applies. The identity hold adapter (MSR)
has no switch here: "Identity hold adapter: on or off with Identity hold (Settings > Identity and look)", with its
strength; a stored `lora-on:ltx-2.5:licon-msr-v2 = off` is ignored by the selection (it stays in the database without
effect, so it can never turn identity hold off) and the API refuses a new one. Actor LoRAs keep their rows below the
list. Everything else is under **More** (collapsed): the video model folder and its parts with their sources, each
candidate's format or refusal, Model ids, the GPU worker's sentence, How models are chosen, the old-layout and
not-used lists. Across the tabs no switch says "(default)", a strength's note is said once per tab, and "First
found (...)" is now "Automatic: ...".

**Picking among several.** When a slot holds more than one candidate - several checkpoints in one override slot,
several director pairs (each in its own `director\<name>\` folder), several image-edit models, several LoRAs of one
role (MSR, fast sampling) - its row has a dropdown ("Automatic: <the one used>" first). With no pick the **first
found** is used: your files first, then the system's (since W39 the system's file is offered beside a usable file of
yours too, tried last, so a selection without a pick is what it was), 4-bit NVFP4 files after the others,
case-insensitive name order (image-edit models and their LoRAs: yours before the system's, then by family,
Qwen-Image-Edit, one you installed yourself, then FLUX.2 [klein]; a fast-sampling LoRA by its step count, 8 then 4). Picks are saved with the preferences. A video
pick applies at the **next scene start** (the scene's model switch; a scene never switches models midway), an
image pick at the **next image job**, the director pick at the **next launch**.

**The fallback chain**, per slot: your pick -> the first usable one found in that slot -> the shipped default (no
override). It is never silent: the reason is shown in Models in use and recorded with every render
(`provenance.models` in the segment's part manifest: the picks and each fallback note).

**LoRAs on and off.** Every LoRA has a switch in Models in use (a plain video LoRA's is remembered per model file,
see *The Video tab*; the MSR adapter's is Identity hold). What the app picks by role is on by default
(MSR by its role; an image fast-sampling LoRA for Fit). A LoRA of no known role (for
example a style LoRA) that **you** installed (`overrides\<kind>\<model>\lora\`, or the old `lora\ltx-2.5\`) is **on by
default** - an override is used when it is there - and can be switched off; one in the system's folder is off until you
switch it on. Unsupported formats (LoKr, LoHa, DoRA, ...) stay refused. A video LoRA has one switch; video LoRAs are
fused when the GPU worker loads, so a switch applies at the next scene start. A video LoRA of no declared role
(not MSR, no `kind` in a `manifest.toml`, not trained in the app: a style LoRA, say) is a **plain
video LoRA**: fused into every render while its switch is on, like the model's other LoRAs, and never an actor's (the
*Cast* does not offer it; its strength is set in Settings only). An actor given such a LoRA by an earlier version keeps
that binding as stored, but it applies neither the actor's strength nor the actor's segments to it: the *Cast* says
"now a video LoRA used in every render; set its strength in Settings". An actor (`identity`) LoRA is one the app trained or one whose `manifest.toml` says
`kind = "identity"`: given to an actor in the *Cast* it is fused only into the segments that actor is in; given to no
actor, into every render. A trained LoRA (in a `trained\` folder, or whose header or `actor.json` names its actor) is
never fused into every render: only its actor's segments use it.

**Image LoRAs per use.** An image LoRA has a switch for each use - **Generate**, **Fit** and **Keyframe edits** (an end keyframe edited with the image model, post-S13 W41; the
end-frame hold's end pictures before it, under the same switch) - shown as one row of switches under the LoRA; a use its
model cannot serve is shown disabled with the reason (a Qwen-Image-Edit LoRA for Generate or Keyframe edits: those use
FLUX.2 [klein] only). With no switch set:

| LoRA | Generate | Fit | Keyframe edits |
| --- | --- | --- | --- |
| yours (override), no known role | on | **off** | on |
| system, no known role | off | off | off |
| fast-sampling (Lightning) | - | on | - |

(The reference sheets' use, and the camera-angle role, went with the Cast's reference sheet maker, removed on
2026-11-29: a camera-angle LoRA is now one of no known role.)

Fit keeps the photo's look, so a LoRA that changes the look is off for Fit unless you switch it on. A LoRA that is on
for a use is fused into that use's jobs at the strength set in *Settings* → *Models* (see "Strength" below), else its
`image-model.toml` strength, else its role's (1.0); FLUX.2 [klein] takes
LoRAs too (a LoRA in the original FLUX.2 naming, as ai-toolkit writes it, is mapped by diffusers' own
converter). **The steps follow the fast-sampling LoRA applied**: Lightning 8-step -> 8 steps, 4-step -> 4 (true CFG
1.0, Lightning's scheduler); none -> the model's own full-step settings from its model card (Qwen-Image-Edit-2511: 40
steps, true CFG 4.0, negative prompt " ", the model folder's scheduler; FLUX.2 [klein]: 4 steps, guidance 1.0). The
keyframe edits' resident klein is fused when it loads; when the LoRAs on for Keyframe edits change it is loaded again with
the new set (never a stale fusion). Each job's record lists the LoRAs it applied (with the use), the steps and CFG, and
every LoRA of the model it skipped, with why. A switch set by an earlier version (one switch for every use) still counts for every
use but Fit until you set a use's switch; that switch then takes its place. Fit keeps its default until
you set Fit's own switch.

## Override parts

You can replace the CPU director model or single LTX components by dropping files into the part folders of
`.local\models\overrides\video\ltx-2.5\` (or of another video model of yours) and into
`.local\models\overrides\language\gemma-4-E2B\`. The part folder's name is the file's role. Override files are read
when the app starts (and again when you pick another candidate, for the next scene); a running scene never swaps
models. The downloaded files in `.local\models\downloaded\` are never changed. (The slot folders
`.local\models\overrides\<slot>\` of the first release are the old layout: still read, flagged "move to".)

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
holds a valid file. To run once on the downloaded official files without moving yours, set
`IATDN_DISABLE_OVERRIDES=1` (or start with `scripts\start.ps1 -NoOverrides`); the tests and measurements do that.
It ignores the whole overlay: the image-edit models and LoRAs under `overrides\image\` (and in the old places; the
system's `downloaded\image\` stays in use), every video and language model part under `overrides\`, the LoRAs
under `overrides\` (`overrides-lora` names them alone) and the actors' trained LoRAs (`trained` names them alone; they
are then not even listed). The system's LoRAs (`downloaded\video\ltx-2.5\lora\`: MSR) and the old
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
| `comfy nvfp4` / `comfy nvfp4 (header config)` | NVFP4 layers: `weight` (U8, two 4-bit values a byte), `weight_scale` (FP8 block scales, one per 16 values), `weight_scale_2` (one F32), optional `input_scale`; configured by `comfy_quant` blobs (ComfyUI files) or only in the header (Lightricks' official NVFP4 file). Transformer slot only |
| `prequant nvfp4` | The same NVFP4 tensors without any layer config (ltx-core's prequantized layout). Transformer slot only |

Settings → Models shows each candidate's format in plain words (for example "NVFP4 4-bit (ComfyUI nvfp4), kept 4-bit
in memory"), or why it is refused.

**NVFP4 is kept 4-bit.** Every other format is decoded while the model loads (below); an NVFP4 layer is not: it stays
4-bit in the transformer's RAM and each layer is expanded only while it runs, so the file is never converted and the
RAM the transformer holds is smaller (the official file: 20.0 GiB retained instead of 26.6 GiB). LoRAs on an NVFP4
transformer (plain, an actor's, the identity hold's MSR adapter) are applied while rendering instead of being fused
into the weights, which would lose most of their effect at 4 bits; their factors stay in RAM (about 2 GiB for MSR,
about 13 GiB for a rank-768 plus a rank-128 LoRA), so with large LoRAs an NVFP4 transformer can use more RAM than the
FP8 one. An NVFP4 file is used only when you pick it in the Model file dropdown while another candidate works (a slot
keeps what it used before); alone in a slot it is used.

**The official NVFP4 file** (Lightricks/LTX-2.5, `diffusion_models/ltx-2.5-22b-distilled-transformer-nvfp4.safetensors`,
18.7 GB) is optional: Settings → Models → Video offers **Download** with its size (it needs the same Hugging Face
sign-in and license as LTX-2.5); it goes to `.local\models\downloaded\video\ltx-2.5\transformer\` beside the BF16 file,
and the Model file dropdown then offers it. It never becomes the default and nothing downloads it on its own.

Every format but NVFP4 is decoded tensor by tensor, while the model loads, into the
downloaded component's dtypes; the render recipe (FP8 transformer, streamed text
encoder) then runs unchanged. An INT8 text encoder is streamed from disk as INT8
and decoded on the GPU, so each new prompt reads about 14 GB instead of 25 GB. A
file whose format is not in the table is rejected with the format named, for
example `uses an unsupported weight format: ...: ComfyUI quantization format
'mxfp8' is not supported`; other ComfyUI formats (MXFP8, W4A4, W3A8/W5A8/W6A8),
per-row FP8 scales and GGUF weights are not read in this release. Layer configs that
ComfyUI keeps in the file header (`_quantization_metadata`) are read as ComfyUI reads
them: a layer that also stores its config must say the same in both places. A text encoder without its own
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

## LoRAs

A LoRA changes the video transformer a little (for example to keep one person's
face, or a style). Video LoRAs are fused when the GPU worker loads (a plain video LoRA into every render, an actor
LoRA only into the segments its actor is in, see *Binding an identity LoRA to a person*); each has an on/off switch
(and MSR a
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

The system's own (MSR) is in `.local\models\downloaded\video\ltx-2.5\lora\`. (The old places,
`.local\models\lora\ltx-2.5\` and `.local\models\overrides\lora\`, are still read, flagged "move to".)

**No manifest needed.** The app reads what it needs from the file's header: the **kind** (an MSR reference
adapter by its `reference_slot_embedding` tensors, otherwise LoRA factor pairs of no declared role: a plain video LoRA, unless
it is trained in the app or its `manifest.toml` says `kind = "identity"`), the **base model** (header metadata such as
`modelspec.architecture`, kohya's `ss_base_model_version` or `model_version`) and the **trigger** (`modelspec.
trigger_phrase`, the most frequent tag of kohya's `ss_tag_frequency`, or kohya's `<repeats>_<trigger>` dataset
folder); the strength is set in the app (see "Strength" below), 1.0 by default. What was detected, and from where, is shown in `diagnostics.models` and kept in
the app's database; the app never writes into your override folders. A file whose kind cannot be told is refused
with a message naming it and what is missing. A `manifest.toml` in the folder still **overrides** any of these
values:

```toml
base_model = "LTX-2.5 distilled"   # what the LoRA was trained for (reported, not checked)
strength = 0.8                       # optional fallback; -10 .. 10 (the app's own setting wins)
kind = "identity"                    # "identity" (an actor's LoRA) or "reference-adapter";
                                     # without it, a LoRA of factor pairs only is a plain video LoRA
trigger = "ohwx man"                 # the word it was trained with (see "Binding" below)
source = "https://..."               # provenance
notes = "..."                        # free text
```

- **How many:** at most 4 load: two actor (`identity`) LoRAs and one `reference-adapter`;
  a plain video LoRA counts only towards the 4.
  Folders and files are taken in name order (yours, then the old places, then the system's; a name already taken
  by a higher folder is *replaced*); one more than that
  is refused with the reason and the app starts without it. For the reference adapter your
  pick in Settings goes first.
- **Formats:** the usual LTX LoRA files: `<module>.lora_A.weight` /
  `lora_B.weight` or `lora_down.weight` / `lora_up.weight` pairs, with or without
  the `diffusion_model.` prefix, with or without `alpha` (folded in as alpha / rank).
  Refused by name: LoKr, LoHa, DoRA, full-weight or difference patches, kohya
  `lora_unet_...` names, and any text-encoder or VAE tensors (only the transformer
  takes LoRAs). A `reference-adapter` may carry extra tensors; an `identity` LoRA may not.
  The one reference adapter this build can use is **Licon MSR V2**
  (`LiconStudio/LTX-2.5-Multiple-Subject-Reference`, file `LTX-2.5-Licon-MSR-V2.safetensors`,
  Apache-2.0), a system download: turning *Identity hold* on asks to download it into
  `.local\models\downloaded\video\ltx-2.5\lora\licon-msr-v2\` and uses it without a restart (or fetch it ahead with
  `.venv\Scripts\python.exe -I -m i_am_the_director_now.models fetch --bundle licon-msr-v2`). Its slot embedding drives
  *Identity hold*. Like an `identity` LoRA (fused only into its actor's segments) it is fused only where it is used:
  **only while Identity hold is on**: with the switch off the renders are exactly those without the
  folder (the same GPU bundle id).
  Identity hold's second mechanism, Lightricks' LTX-2.5 IC-LoRA Ingredients (a `reference-sheet` LoRA), was
  removed on 2026-11-29 (W37): such a LoRA (kind `reference-sheet` in its `manifest.toml`, or Lightricks'
  `reference_downscale_factor` header metadata) is refused with the reason and never loaded. At its first start
  after the update the app deletes the Ingredients file it downloaded (and the one in the old place
  `.local\models\overrides\lora\ic-lora-ingredients\`), each only at its exact place and size, with the
  records beside it (the Hugging Face download records, the `manifest.toml` that declares `kind = "reference-sheet"`)
  and then its folder; a folder with anything else in it (such as a `manifest.toml` of another kind you wrote) stays,
  and *Settings* → *Storage* names it.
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

### Strength

Every LoRA's strength is set in the app: a number field under each LoRA in *Settings* → *Models* (video and image
LoRAs, yours and the system's, such as MSR), and on an actor's card in the *Cast* for the actor's LoRA.
Type a number from -10 to 10 with up to 3 decimals (most LoRAs work within -2 to 2; some slider-concept LoRAs expect
the wider range, with values such as 0.097) and press Enter, or leave the field: that saves it. The field shows two
decimals (1.00, 0.80), and three when the value has a third (0.097). An entry that is not such a number is not saved:
the field says so under it, and nothing is rounded into the range for you. The control says where the value comes
from: *set here*, *from the LoRA's file* (a `manifest.toml` or `image-model.toml` strength) or *default* (1.00 for a
video LoRA; an image LoRA's role default). *Reset* removes the app's value, so the file's (or the default) applies
again. The app keeps the value with its model picks in its own database, never in your folders.

- **When it applies:** a video LoRA's change from the next segment; the video model reloads for it, so that segment
  starts later. A render already running keeps its strength. An image LoRA's change applies from the next image job.
  A retry of an older segment renders with the strength set now, as the LoRA switches do.
- **An actor's LoRA** keeps its strength by actor: when the actor's LoRA is retrained (or the actor is given another
  one), the new LoRA gets the actor's strength.
- **Records:** each segment records the strength of every LoRA fused into it (its `models` record) and the GPU bundle
  id changes with a strength.
- A `strength` in a LoRA's `manifest.toml` / `image-model.toml` is now only the **fallback** when the app has none.

### Binding an identity LoRA to a person

A loaded actor (`identity`) LoRA - trained in the app, or with `kind = "identity"` in its `manifest.toml` - can be
**bound** to one person of the scene, so that its trigger
word reaches that person's part of the prompt. Example: a LoRA trained on "Anna" with the
trigger `ohwx woman`:

```text
.local\models\overrides\video\ltx-2.5\lora\anna\
    anna-ltx25.safetensors
    manifest.toml
```

```toml
base_model = "LTX-2.5 distilled"
kind = "identity"
trigger = "ohwx woman"
```

1. Put the folder in place and (re)start the app; `diagnostics.models` shows it as `selected`.
2. In the *Cast*, make the actor Anna (a photo with its box chosen) and pick `anna` in her **LoRA** list (an actor
   whose LoRA was trained in the app has it already).
3. In the scene's *References* panel, under *Cast in this scene*, add Anna with *Add actor*: her row shows
   *LoRA anna · trigger "ohwx woman"*. It applies from the next segment you direct, like any reference change.
   A reference photo also named `Anna` is one more photo of her and carries her LoRA; the trigger goes in once per
   mention. A LoRA comes into a scene only with its cast actor: a loose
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

**Which renders use a LoRA.** LoRAs are loaded at startup (at most two actor LoRAs; a LoRA whose
switch is off is not loaded), but an actor's LoRA is fused **only into the segments whose cast includes that actor** -
the actor's slot is in the scene's references and the LoRA is given to the actor: a segment without the actor renders
without it, and a scene with two such actors uses both. A loaded actor LoRA you placed and gave to **no** actor is
fused into **every** render (as a plain video LoRA always is); giving it to an actor in the *Cast* limits it to that
actor's segments from the
next render, and taking it away makes it apply everywhere again. Deleting an actor deletes the LoRAs the app trained
for them (one a render still uses goes when it is let go, at the latest at the next start; it is hidden at once and
never offered for *Restore actor*). A trained LoRA without an actor (taken away, or under *LoRAs without an actor*
after its records were cleared) is used **nowhere**: *Settings* -> *Models* says "not used: given to no actor (give it
to an actor in the Cast, or restore its actor)"; a scene that still shows a deleted actor's slot no longer fuses it. The bundle each segment rendered with is in its record (`gpu_bundle_id`). Adding or removing an
actor (or giving the actor another LoRA) inside a running scene applies from the next segment: before it the GPU
worker reloads once with the new set (the progress line says *switching model*); the scene's other models never
change inside a scene. *Settings* -> *Models* lists each actor LoRA as *used by the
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

## Prompt files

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

The model switches and the prompts are independent: `IATDN_DISABLE_OVERRIDES` (above)
still only chooses which model files load at start, and your prompt
edits apply to whichever director model runs. The *Director* switch decides per direction
whether any director runs at all; with it off, no director prompt is used.

Every scene keeps a description of its people, their look, the place and the light: the
director observes it first in the scene's opening image and gets it as context with every
direction. Each direction is two requests. The first writes the whole video prompt (the reply
form in the policy's "Reply form" section: `Changes:` and `Prompt:`); the second, sent only when
`Changes:` names something or the scene has no description yet, gets that prompt and writes the
scene as it stands at its end (the policy's `## Scene description task`: `People:`, one sentence
per person, `Place:`). When nothing changes, the description is kept exactly and no second request
is sent. The app sends the prompt to the video model as written and keeps the description for the
next direction. An edit of the policy must keep those labels and the `## Scene description task`
section, and a new edit without them is refused. A copy edited for an earlier form (one request)
lacks the section and cannot produce the replies: the app uses the new default, keeps your file as
it is, and Settings > Prompts says so and shows your text; *Restore original* removes it.

**The image model's words and the guides.** The words an image model gets are files too:
`config\guidance\tasks\start-fit.md` and `start-generate.md` (Fit and Generate).
`config\guidance\tasks\` and `config\guidance\models\` also hold short prompting guides for the director's
end-frame hold's end-state request (*Preserve styling*, superseded by end keyframes in post-S13 W41); they were measured
and did not improve the end pictures, so they were never used by default, and that request has no caller now. To use your own version of any of these, put a file with the same name in
`.local\config\guidance\tasks\` or `.local\config\guidance\models\`; it is read at the next job, an empty
file switches a guide off, and the app never changes these files.
