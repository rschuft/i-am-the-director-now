# Third-party components

This repository commits no third-party binaries, wheels or model weights. Bootstrap fetches
the components below into the ignored `.venv/` and `.local/` directories from their official
sources. Licenses were read from each component's own package metadata or repository on
2026-11-17. Exact versions and hashes are in `uv.lock`, `components.lock.toml` and
`web/package-lock.json`. Transitive packages have their own licenses in their metadata.

## Tools and native components

| Component | Version / identity | License | Source |
|---|---|---|---|
| uv | 0.13.8 | MIT OR Apache-2.0 | https://github.com/astral-sh/uv |
| llama.cpp (CPU x64 binaries) | v0.7.0 (build b11669, commit 620d2225) | MIT; the archive also ships `libomp.dll` under `LICENSE-LLVM-OpenMP` (Apache-2.0 WITH LLVM-exception) | https://github.com/ggml-org/llama.cpp |
| FFmpeg (existing local build, not redistributed) | 8.0.1-full_build-www.gyan.dev | GPL-3.0-or-later (configured with `--enable-gpl --enable-version3`) | https://www.gyan.dev/ffmpeg/builds/ |
| LTX-2 source (ltx-core, ltx-pipelines) | v1.6.2, commit f0f2f8607189c78a72420b2b63cb1975b5eca179 | Apache-2.0 (code) | https://github.com/Lightricks/LTX-2 |

The LTX-2 repository also carries the LTX-2 and LTX-2.x Community License Agreements
(`LICENSE-2`, `LICENSE-2_x`), which govern the model weights. Model weights are gated,
downloaded separately after the owner accepts the terms, and never committed.

## Model weights (downloaded by `bootstrap.ps1 -Models`, never committed)

Exact revisions, files, bytes and SHA-256 are in `models.lock.json`. Licenses below are the
model cards' Hub metadata, read on 2026-11-17.

| Bundle | Repository | License |
|---|---|---|
| CPU director | `unsloth/gemma-4-E2B-it-GGUF` (base `google/gemma-4-E2B-it`) | apache-2.0; license link https://ai.google.dev/gemma/docs/gemma_4_license |
| GPU LTX | `Lightricks/LTX-2.5` (gated) | LTX-2.x Community License Agreement, https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2_x |
| LTX-2.5 duration head (optional, post-S13 D6) | `Lightricks/LTX-2.5` (gated) @ 49b093a39c19169a8a81721dcc541e07e945232f, `model_patches/ltx-2.5-duration-head-bf16.safetensors` (3,843,690 bytes, SHA-256 `2ec71e4206ed365d015f00c05a48caccfb0ee862986809d06ae376c09f5d9190`; fetched by `bootstrap.ps1 -Models` into `.local\models\downloaded\duration-head\`) | LTX-2.x Community License Agreement, https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2_x (Hub metadata `license: other`, `license_name: ltx-2.x-community-license-agreement`, read 2026-11-23; the file's own header carries the same agreement) |

### Training background removal (fetched by `bootstrap.ps1 -Models`, never committed; post-S13 C2c)

A LoRA training can cut the person out of each training photo and put them on a plain background
(`training/backgrounds.py`). The segmentation is BiRefNet, optional (without it the backgrounds are kept), fetched by
the app's own model path (`python -m i_am_the_director_now.models fetch`, bundle `birefnet`) into
`.local\models\downloaded\birefnet\`, verified by size and SHA-256 (the Hub's LFS record; `models.lock.json`). Only
the weights are fetched; the repository's own Python model code is never executed (see "Vendored source").

| Model | Repository / file | License | Bytes | SHA-256 |
|---|---|---|---|---|
| BiRefNet (General, Swin-L, FP16) | `ZhengPeng7/BiRefNet` @ e2bf8e4460fc8fa32bba5ea4d94b3233d367b0e4, `model.safetensors` | MIT (model card `license: mit`, read 2026-11-24; copy: `docs/licenses/BiRefNet.LICENSE.txt`) | 444,473,596 | `9ab37426bf4de0567af6b5d21b16151357149139362e6e8992021b8ce356a154` |

### Cast face detector (fetched by `bootstrap.ps1 -Models`, never committed; post-S13 L1a)

The Cast screen proposes subject boxes with YuNet, fetched by the app's own model path (`python -m
i_am_the_director_now.models fetch`, bundle `face-detector`) from the official OpenCV Zoo into
`.local\models\downloaded\face-detector\`, verified by size and SHA-256 (the Git LFS pointer at the zoo commit)
before every use. Licence read 2026-11-22 from the zoo repository at that commit (copy:
`docs/licenses/YuNet.LICENSE.txt`).

| Model | Zoo commit / path | License | Bytes | SHA-256 |
|---|---|---|---|---|
| YuNet face detector | `opencv/opencv_zoo` @ f12e12798e8314f7c074a6656816c048dcc95b7a, `models/face_detection_yunet/face_detection_yunet_2023mar.onnx` | MIT, Copyright (c) 2020 Shiqi Yu | 232,589 | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` |

### LoRA training base (placed by the owner, never committed; post-S13 L1b)

Actor LoRA training starts from the LTX-2.5 **dev** transformer, `diffusion_models/ltx-2.5-22b-dev-transformer-bf16.safetensors`
of `Lightricks/LTX-2.5` (gated) at 49b093a39c19169a8a81721dcc541e07e945232f (the LTX bundle's revision),
42,018,190,584 bytes, SHA-256 `792a2bad501ca03262c0bc2ce7a2949e85b142ce18e30894aad5bc849c8e7584` (Hub LFS record,
confirmed against the bytes on the target machine 2026-11-22), in `.local\models\downloaded\video\ltx-2.5\training\`
(post-S13 T1; before, `.local\models\training-dev\`); license: the LTX-2.x
Community License Agreement, https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2_x. **The identity LoRAs the app
trains (`.local\models\overrides\video\ltx-2.5\trained\`; before post-S13 L7 `.local\training\loras\`) are derivatives of LTX-2.x** and fall under that license; they are the user's own
files and never leave the machine.

### Optional identity-hold LoRAs (fetched by the maintainers, Owner-approved; since post-S13 L7 system LoRAs of the video model, recorded in `models.lock.json` as `ic-lora-ingredients` and `licon-msr-v2`, in `.local/models/downloaded/video/ltx-2.5/lora/`; never committed)

| Model | Repository / file | License | SHA-256 |
|---|---|---|---|
| Licon MSR V2 (LoRA + reference-slot embedding) | `LiconStudio/LTX-2.5-Multiple-Subject-Reference` @ aa19b48f, `LTX-2.5-Licon-MSR-V2.safetensors` (2,215,094,328 bytes) | Apache-2.0 (model card and repository metadata, read 2026-11-19) | `7cf982168d4f77f44b02943fb458f937f90c89335dcf7cf71b2f425e78bab713` |
| LTX-2.5 IC-LoRA Ingredients 0.9 (reference sheet, post-S13 I7) | `Lightricks/LTX-2.5-22b-IC-LoRA-Ingredients` (gated) @ 5f83f6f7e5e6cd6eadfade02a57f03b9212d6434, `ltx-2.5-22b-ic-lora-ingredients-0.9.safetensors` (1,308,787,472 bytes) | LTX-2.x Community License Agreement, https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2_x (model card, read 2026-11-22; accepted by the owner on the Hub) | `ff873a5beada3c579a8137c7c53343916f78bcc9a529ba910143073fe8715e95` |

`src/i_am_the_director_now/inference/ingredients.py` calls upstream's IC-LoRA reference path (`ltx-pipelines`,
Apache-2.0) unchanged; no code of the model card's ComfyUI workflow is reproduced.

### Image-edit models for actor reference sheets (never committed; post-S13 L1c, L6)

The app ships no image model. The four below were fetched by the maintainers (Owner-approved) and, since post-S13 L6,
are recorded in `models.lock.json` as the app's own optional bundles, fetched only on request into
`.local\models\downloaded\image\<model>\` (a LoRA inside its model, in `lora\<name>\`); one the owner installs by hand
goes into `.local\models\overrides\image\<model>\`. The app detects them (`imagegen/detect.py`) and runs them through
diffusers' own pipelines; a FLUX.2 [klein] LoRA in the original FLUX.2 naming is mapped by diffusers' own converter
(`diffusers.loaders.lora_conversion_utils`, Apache-2.0, called, not copied). Installed on the target machine (Hub records
read from each folder's `.cache\huggingface`, licenses from the model cards, read 2026-11-23):

| Model | Repository @ revision | Size | License |
|---|---|---|---|
| Qwen-Image-Edit-2511 (`QwenImageEditPlusPipeline`) | `Qwen/Qwen-Image-Edit-2511` @ 6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9 | 53.76 GiB | Apache-2.0 |
| FLUX.2 [klein] 4B (`Flux2KleinPipeline`) | `black-forest-labs/FLUX.2-klein-4B` @ e7b7dc27f91deacad38e78976d1f2b499d76a294 | 14.88 GiB | Apache-2.0 |
| Qwen-Image-Edit-2511 Multiple-Angles LoRA (fal) | `fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA` @ e3066224ab74263f4a5b6179cd1a3b0a15577e44, `qwen-image-edit-2511-multiple-angles-lora.safetensors` (295,140,688 bytes, SHA-256 `42426ded4e25fd22879d9e198b857556445ef4ca56e8da3246d0345155bb6765`, Hub LFS record) | 0.275 GiB | Apache-2.0 |
| Qwen-Image-Edit-2511 Lightning LoRAs (lightx2v; post-S13 L2) | `lightx2v/Qwen-Image-Edit-2511-Lightning` @ 107d238d68b8387e32843d0b4a2e24ceb0d3ad86: `Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors` (849,608,296 bytes, SHA-256 `22226e8d05d354bb356627d428809f5afd7819399b077238a2b70a82883a904f`) and `...-8steps-V1.0-bf16.safetensors` (849,608,296 bytes, SHA-256 `a9e81a58a78f260f67b337a6f615e8fa4cd3bc79847c77b7d61a581b789b1ba8`), Hub LFS records | 1.58 GiB | Apache-2.0 |
| FLUX.2 [klein] 4B outpaint LoRA (fal; post-S13 F3, Owner-approved 2026-11-25) | `fal/flux-2-klein-4B-outpaint-lora` @ b11770ac6a3cf9325dcf81742c12b1c4e257880f, `flux-outpaint-lora.safetensors` (76,039,072 bytes, SHA-256 `9623927f2471613e0c9d7810da3c39f0b277a448193b223ea3cee67d5750974a`, Hub LFS record, verified before it was placed) | 0.071 GiB | Apache-2.0 |

The sampling settings for them are the authors' (ModelTC/Qwen-Image-Lightning `generate_with_diffusers.py`, Apache-2.0,
read 2026-11-23): the scheduler config values are restated in `imagegen/recipe.py`; no code is copied.

The reference sheets the app renders with them (`<state>\cast\<actor id>\`) are the user's own files.

## Ported source

`src/i_am_the_director_now/inference/msr.py` is a port of the "Multi-Reference Guide" (and the slot
embedding of the "IC-LoRA Loader") of **ComfyUI-LTX2.5-MSR** by LiconStudio,
https://github.com/liconstudio/ComfyUI-LTX2.5-MSR, `nodes.py` at commit
`03061c18f8a79d26f3c63931dd8e28f5e5d872a6`, licensed under the Apache License 2.0 (copy:
`docs/licenses/ComfyUI-LTX2.5-MSR.LICENSE.txt`; the plugin has no NOTICE file). Changes: re-expressed
against the pinned ltx-core / ltx-pipelines API (a custom conditioning item instead of ComfyUI's
`append_keyframe`, the pipeline's own VAE encoder, per-stage factories); audio references, tiled
encoding and the dilated small-grid path are not ported. The module header lists each reproduced
line. The plugin delegates positions and resizing to ComfyUI (GPL-3.0); none of that code is used or
reproduced (post-S13 I5b): positions come from the pinned ltx-core `get_pixel_coords` (Apache-2.0), and the
centre crop and bilinear resize from torchvision `center_crop` (BSD-3-Clause) and torch `interpolate`. On 960
size combinations the result equals the I5 version bit for bit in 956; the other 4 (a source exactly half a
pixel off the target aspect) shift the crop by one pixel (evidence in `docs/build-provenance.md`, I5b).

## Vendored source (post-S13 C2c)

`src/i_am_the_director_now/vendored/birefnet.py` is a reviewed copy of the inference path of BiRefNet's model code,
`birefnet.py` (91,896 bytes, git blob `8dea801e2b56facb8486ba351e6f91c3e664eb6d`, SHA-256
`208771ae626f653d64128fbf2d6ac9f8e645c5cc5e286258a73ec3322bbfe5ef`) and `BiRefNet_config.py` (git blob
`37c8ac58bec2f52dac34204978a7b61b69e3da76`) of `ZhengPeng7/BiRefNet` at e2bf8e4460fc8fa32bba5ea4d94b3233d367b0e4,
MIT (Copyright (c) 2024 Peng Zheng and the BiRefNet contributors; its Swin Transformer backbone Copyright (c) 2021
Microsoft, MIT). `vendored/foreground.py` is the blur-fusion foreground estimation of that revision's `handler.py`
(git blob `a7125cb498ca55e30b3632caa474056dff1f59a5`; after Photoroom's fast-foreground-estimation, MIT). Licence:
`docs/licenses/BiRefNet.LICENSE.txt`. Changes (listed in the module header): only the published General model's
inference path is kept; transformers' model base classes, timm and kornia are not imported (no new package); every
`eval()` became a direct reference; the unused backbones with their pretrained-weight downloads, the pretrained-backbone
file loader, the refiners and the training branches are removed. On the pinned weights the vendored model's output is
bit-identical to the reviewed upstream file's (CPU, FP32, a 512x512 input; C2c evidence).

## Python packages (direct dependencies)

| Package | Version | License |
|---|---|---|
| fastapi | 0.163.2 | MIT |
| uvicorn | 0.54.0 | BSD-3-Clause |
| python-multipart | 0.0.34 | Apache-2.0 |
| torch | 2.13.0+cu132 | Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause (package metadata). The Windows CUDA wheel bundles NVIDIA CUDA/cuDNN runtime libraries under NVIDIA's license terms. |
| torchvision | 0.28.0+cu132 | BSD-3-Clause |
| torchaudio (via ltx-core) | 2.11.1+cu132 | BSD-2-Clause |
| transformers | 5.14.1 | Apache-2.0 |
| ltx-core | 1.6.2 | Apache-2.0 |
| ltx-pipelines | 1.6.2 | Apache-2.0 |
| huggingface-hub | 1.33.0 | Apache-2.0 |
| opencv-python-headless | 4.14.0.94 | Apache-2.0 (package metadata). The wheel bundles third-party libraries under their own licenses (its `LICENSE-3RD-PARTY.txt`), among them FFmpeg libraries under the LGPL. Runtime since post-S13 L1a (the Cast's YuNet face detector, `cast/faces.py`); before that development only. |
| diffusers | 0.43.0 | Apache-2.0. Runtime since post-S13 L1c: the Cast's reference sheets run the owner's image-edit model through its pipelines in a child process (`imagegen/driver.py`); the app process never imports it. |

Notable packages pulled in by LTX: accelerate (Apache-2.0), safetensors (Apache-2.0),
einops (MIT), numpy (BSD-3-Clause and others), scipy (BSD-3-Clause), av / PyAV (BSD-3-Clause;
its wheels bundle LGPL FFmpeg libraries), openimageio (Apache-2.0), pillow (MIT-CMU),
cloudpickle (BSD-3-Clause), tqdm (MPL-2.0 AND MIT), colour-science (BSD-3-Clause).

Pulled in by diffusers (post-S13 L1c; added to `uv.lock` without changing any existing pin; licenses from the
installed packages' metadata, wheel SHA-256 from `uv.lock`): importlib-metadata 10.2.0 (Apache-2.0, `c7a4bf1c…dfba51`),
lazy-importer 0.1.0 (Apache-2.0, a dependency of importlib-metadata 10.x, `bd93fab7…80c739`), zipp 4.1.2 (MIT,
`b30cb6cd…b9e144d`), requests 2.34.2 (Apache-2.0, `2a0d60c1…f278e0`), urllib3 2.8.0 (MIT, `0cf3cae5…5ac6e3`),
charset-normalizer 3.5.2 (MIT, cp312 win_amd64 wheel `780fbe7c…4a96bc`); diffusers 0.43.0 itself
`8afb8ff1b09d693854de0412d8bdc94fc9e6e6e4efefb2386c616f64a4dc9ac6`.

Development only: pytest (MIT), httpx (BSD-3-Clause), playwright 1.65.2 (Apache-2.0; the
wheel bundles its Node.js driver; no browser is downloaded, the browser contracts drive the
system-installed Microsoft Edge) with greenlet 3.5.6 (MIT AND PSF-2.0). The identity/ageing yardstick in
`dev/identity_eval/` (evaluation tooling; the app never imports it) uses opencv-python-headless, a runtime
dependency since post-S13 L1a (above).

Evaluation models (fetched into `.local/cache/eval-models/` by `dev/identity_eval/fetch_models.py`,
never committed; the app uses only its own pinned copy of the YuNet file, above), from the official OpenCV Zoo (https://github.com/opencv/opencv_zoo),
read 2026-11-19:

| Model | Zoo commit | License | SHA-256 |
|---|---|---|---|
| YuNet face detector `face_detection_yunet_2023mar.onnx` | f12e1279 | MIT | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` |
| SFace face recognizer `face_recognition_sface_2021dec.onnx` | ba91a3b9 | Apache-2.0 | `0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79` |

## The LoRA trainer's environment (post-S13 L1b; installed on the first training, never committed)

The app trains actor LoRAs with **ltx-trainer** 1.6.2 (Apache-2.0, `packages/ltx-trainer` of
https://github.com/Lightricks/LTX-2 at f0f2f8607189c78a72420b2b63cb1975b5eca179, the commit of the ltx-core /
ltx-pipelines pin), installed `--no-deps` into its own venv, `.local\tools\training-venv`, which shares the app's
packages above read-only. `src/i_am_the_director_now/training/driver.py` calls the trainer's own classes; its only
change to the trainer's flow is how the transformer is loaded (block by block, quantized with the trainer's own
patterns), written for this app; no trainer source is copied. The packages training needs beyond the app's
(`training/requirements.txt`, exact and hashed; licenses from the installed packages' metadata, read 2026-11-22):

| Package | Version | License |
|---|---|---|
| ltx-trainer | 1.6.2 | Apache-2.0 |
| peft | 0.22.0 | Apache-2.0 |
| optimum-quanto | 0.2.7 | Apache-2.0 |
| ninja | 1.13.2 | Apache-2.0 |
| pandas | 3.1.1 | BSD-3-Clause |
| python-dateutil | 4.0.0 | BSD-3-Clause |
| tzdata | 2026.6 | Apache-2.0 |
| pillow-heif | 1.8.1 | BSD-3-Clause. The Windows wheel bundles libheif and libde265 (LGPL-3.0) and x265 (GPL-2.0) DLLs; the trainer imports it at module level, the app's training never decodes HEIF (its stills are PNG). |

The trainer's other declared dependencies (wandb, openai, google-genai, bitsandbytes, scenedetect, soundfile,
torchcodec, imageio, sentencepiece and their own) are not installed; wandb is replaced by a stub module.

## Test fixtures

`tests/fixtures/images/` holds two small photographs dedicated to the public domain under
CC0 1.0 (Wikimedia Commons, originally Unsplash). Sources, authors and derivation are in
`tests/fixtures/images/PROVENANCE.md`.

## Web (build-time; only the compiled `web/dist` is served)

| Package | Version | License |
|---|---|---|
| react | 19.3.1 | MIT |
| react-dom | 19.3.1 | MIT |
| vite | 8.3.8 | MIT |
| @vitejs/plugin-react | 6.3.0 | MIT |
| typescript | 7.0.2 | Apache-2.0 |
| @types/react, @types/react-dom | 19.3.0 | MIT |
| vitest | 5.1.0 | MIT |
