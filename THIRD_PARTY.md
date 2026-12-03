# Third-party components

The app's own code is MIT-licensed ([LICENSE](LICENSE)). Everything below keeps its own license.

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
| FFmpeg (an existing local build of the pinned version, else the pinned archive downloaded by setup since W17; not redistributed) | 8.0.1-full_build-www.gyan.dev | GPL-3.0-or-later (configured with `--enable-gpl --enable-version3`) | https://www.gyan.dev/ffmpeg/builds/; the archive from its GitHub mirror https://github.com/GyanD/codexffmpeg (release 8.0.1, size and SHA-256 pinned in `components.lock.toml`) |
| LTX-2 source (ltx-core, ltx-pipelines) | v1.6.2, commit f0f2f8607189c78a72420b2b63cb1975b5eca179 | Apache-2.0 (code) | https://github.com/Lightricks/LTX-2 |

The LTX-2 repository also carries the LTX-2 and LTX-2.x Community License Agreements
(`LICENSE-2`, `LICENSE-2_x`), which govern the model weights. Model weights are gated,
downloaded separately after the user accepts the terms, and never committed.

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

### LoRA training base (downloaded on request, never committed)

Actor LoRA training starts from the LTX-2.5 **dev** transformer, `diffusion_models/ltx-2.5-22b-dev-transformer-bf16.safetensors`
of `Lightricks/LTX-2.5` (gated) at 49b093a39c19169a8a81721dcc541e07e945232f (the LTX bundle's revision),
42,018,190,584 bytes, SHA-256 `792a2bad501ca03262c0bc2ce7a2949e85b142ce18e30894aad5bc849c8e7584` (Hub LFS record,
confirmed against the bytes on the target machine 2026-11-22), in `.local\models\downloaded\video\ltx-2.5\training\`
(post-S13 T1; before, `.local\models\training-dev\`); license: the LTX-2.x
Community License Agreement, https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2_x. **The identity LoRAs the app
trains (`.local\models\overrides\video\ltx-2.5\trained\`; before post-S13 L7 `.local\training\loras\`) are derivatives of LTX-2.x** and fall under that license; they are the user's own
files and never leave the machine.

### Identity hold's LoRAs: removed

Post-S13 W37 (2026-11-29) removed identity hold through Lightricks' LTX-2.5 IC-LoRA Ingredients (post-S13 I7) and its
download (`ic-lora-ingredients`), and W49 (2026-11-29) identity hold itself with the Licon MSR V2 reference adapter
(`LiconStudio/LTX-2.5-Multiple-Subject-Reference`, Apache-2.0) and its download (`licon-msr-v2`) and the port of its
ComfyUI plugin (`inference/msr.py`, with the plugin's licence copy). The app no longer fetches, ports or uses any of
them.

### Image-edit models (never committed; post-S13 L1c, L6)

The app ships no image model. The two below were fetched by the maintainers (approved by the project owner) and, since post-S13 L6,
are recorded in `models.lock.json` as the app's own optional bundles, fetched only on request into
`.local\models\downloaded\image\<model>\` (a LoRA inside its model, in `lora\<name>\`); one the user installs by hand
goes into `.local\models\overrides\image\<model>\`. The app detects them (`imagegen/detect.py`) and runs them through
diffusers' own pipelines; a FLUX.2 [klein] LoRA in the original FLUX.2 naming is mapped by diffusers' own converter
(`diffusers.loaders.lora_conversion_utils`, Apache-2.0, called, not copied). Installed on the target machine (Hub records
read from each folder's `.cache\huggingface`, licenses from the model cards, read 2026-11-23):

| Model | Repository @ revision | Size | License |
|---|---|---|---|
| FLUX.2 [klein] 4B (`Flux2KleinPipeline`) | `black-forest-labs/FLUX.2-klein-4B` @ e7b7dc27f91deacad38e78976d1f2b499d76a294 | 14.88 GiB | Apache-2.0 |
| FLUX.2 [klein] 4B outpaint LoRA (fal; approved by the project owner) | `fal/flux-2-klein-4B-outpaint-lora` @ b11770ac6a3cf9325dcf81742c12b1c4e257880f, `flux-outpaint-lora.safetensors` (76,039,072 bytes, SHA-256 `9623927f2471613e0c9d7810da3c39f0b277a448193b223ea3cee67d5750974a`, Hub LFS record, verified before it was placed) | 0.071 GiB | Apache-2.0 |

Post-S13 W37 (2026-11-29) removed the three image-edit downloads the Cast's reference sheets used (another image-edit
model, fal's Multiple-Angles LoRA and step-distilled LoRAs for that model), with the reference sheets; the app no
longer fetches them (W49 removed the start-up deletion of the files it had fetched). W52 (2026-11-30) removed that
model family from the app: FLUX.2 [klein] is the one image model, and the sampling settings restated from that family's
authors are gone from `imagegen/recipe.py`.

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

## Weight formats read from ComfyUI and comfy-kitchen (post-S13 W48b check)

The override weight formats (`models/comfy_int8.py`, `models/weight_formats.py`) are described
from reading ComfyUI (https://github.com/Comfy-Org/ComfyUI, GPL-3.0) `comfy/ops.py` and `comfy/utils.py` @ 491bf3b9 and
@ 1f13e29b, and comfy-kitchen (https://github.com/Comfy-Org/comfy-kitchen, Apache-2.0) at the commits the modules cite.
W48b compared both modules against those files: they restate the file format (tensor names, the layer-config keys and
their defaults, the dequantization arithmetic, the regular Hadamard matrix) and copy no code; their structure, checks
and refusals are this app's own. No ComfyUI code is used, copied or run.

Two test files transcribe comfy-kitchen's eager reference code as an independent oracle for the app's reader:
`tests/unit/test_comfy_int8.py` (`comfy_kitchen/tensor/int8_utils.py`, `backends/eager/quantization.py` @
a0fd1b8497867730f791aff998fb6f2520b3e45b; `tensor/w4a8_packed.py`, `backends/eager/w4a8_int8.py` @
6022b48b7e39fdd31f0124de268a8267af46d4e0) and `tests/contract/test_weight_decode_loader.py` (the INT8 ConvRot
writer). Copyright (c) 2025 Comfy Org, licensed under the Apache License, Version 2.0 (copy:
`docs/licenses/Apache-2.0.txt`); each file's header lists what it takes and what changed. The app never imports
them.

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
| diffusers | 0.43.0 | Apache-2.0. Runtime since post-S13 L1c: the image-edit model (the starting images and keyframe edits) runs through its pipelines in a child process (`imagegen/driver.py`); the app process never imports it. |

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

Development only: pytest (MIT), pytest-xdist 3.8.0 (MIT) with execnet 2.1.2 (MIT), httpx (BSD-3-Clause), playwright 1.65.2 (Apache-2.0; the
wheel bundles its Node.js driver; no browser is downloaded, the browser contracts drive the
system-installed Microsoft Edge) with greenlet 3.5.6 (MIT AND PSF-2.0).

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

The trainer's other declared dependencies (wandb, openai, google-genai, bitsandbytes, scenedetect, soundfile,
torchcodec, imageio, sentencepiece, pillow-heif and their own) are not installed; wandb and pillow-heif are replaced by
stub modules (pillow-heif's Windows wheel bundles LGPL-3.0 and GPL-2.0 libraries; the trainer imports it at module
level, and the app's training never opens a HEIF picture: its stills are PNG).

**The picture LoRA's trainer** (W87) is diffusers' `examples/dreambooth/train_dreambooth_lora_flux2_klein.py`
(Apache-2.0) at diffusers v0.43.0, commit 423ab90580b2847998591669b8326f47b6d14d8b, 87,383 bytes, SHA-256
`abb165f73fe31190370759a799836af6c7eb779640af3033c7a3c568eb684d56` (`components.lock.toml` `[picture_trainer]`): fetched
pinned into `.local\tools\picture-trainer\`, never committed, and run unchanged in the same environment with the app's
own diffusers (`training/picture_driver.py` loads it as a module and calls its own functions; no source is copied). It
starts from the FLUX.2 [klein] **base** 4B transformer, `transformer/diffusion_pytorch_model.safetensors` and
`transformer/config.json` of `black-forest-labs/FLUX.2-klein-base-4B` (Apache-2.0, not gated) at
a3b4f4849157f664bdbc776fd7453c2783562f4d, 7,751,109,744 + 531 bytes (SHA-256 in `models.lock.json`, the safetensors
equal to the Hub's LFS record and the config to its Git blob, confirmed against the bytes 2026-12-02), in
`.local\models\downloaded\image\flux2-klein-4b\training\transformer\`.

## Test fixtures

`tests/fixtures/images/` holds two small pictures of fictional people, generated locally by the app's own image model
(FLUX.2 [klein] 4B, Apache-2.0) through its *Generate* (post-S13 W48b; they replaced two CC0 photographs of real
people). Model, prompts, seed and derivation are in `tests/fixtures/images/PROVENANCE.md`.

`tests/fixtures/gguf/` holds GGUF golden vectors: random blocks of each GGUF type the app decodes and the values
the `gguf` Python package 0.19.0 (MIT, from llama.cpp's `gguf-py`; https://github.com/ggml-org/llama.cpp) gives
for them, written by `tests/make_gguf_golden.py` (its header: the wheel's SHA-256 and how to re-run it in a throwaway
venv). The package is not a dependency of the app and is never installed in its `.venv`. `models/gguf_blocks.py` and
`inference/gguf_decode.py` restate ggml's block layouts and follow the `gguf` package's order of float operations
(both MIT), written for torch.

## Code of conduct

`CODE_OF_CONDUCT.md` is the [Contributor Covenant](https://www.contributor-covenant.org), version 2.0, created by Coraline
Ada Ehmke and published under the [Creative Commons Attribution 4.0 International Public
License](https://creativecommons.org/licenses/by/4.0/) (CC BY 4.0). Only its contact method was filled in.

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
