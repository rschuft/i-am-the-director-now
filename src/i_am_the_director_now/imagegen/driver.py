"""The reference-sheet render driver (post-S13 L1c): one windowless child process per job (``imagegen/jobs.py``).

``python -I -m i_am_the_director_now.imagegen.driver probe`` imports diffusers and prints one JSON line of versions.
``... render <job.json> <events.jsonl>`` loads the job's image-edit model, renders each of the job's views
(``recipe.ViewPlan`` JSON) to its PNG and ends; the app kills the process tree to cancel. Post-S13 S1: the starting
image's jobs (``imagegen/start_jobs.py``) use the same command: Fit sends one picture (the photo on a canvas with empty
margins), Generate none or the actors' pictures; a view without pictures is text-to-image (FLUX.2 [klein] only).
Post-S13 S1b: a job with ``inpaint`` (Fit) renders each view's one picture through the family's diffusers inpainting
pipeline with the view's ``mask`` (255 = paint) and ``strength``. Post-S13 F3: a view with ``canvas`` (Fit's outpaint
with the green-border LoRA) has its one picture built here just before it renders (:func:`prepare_view`): ``source``
(the photo, or an earlier view's output: a later pass) scaled into ``box`` on a ``size`` canvas of ``fill`` green
(``start_compose.green_canvas``), saved to ``save``.
``... cutout <request.json> <events.jsonl>`` (post-S13 C2f) cuts the job's photos out onto the studio grey with
BiRefNet (``imagegen/cutouts.py``, the training's background step) and ends, before ``render`` starts.
``... serve`` (post-S13 H1, the end-frame hold's end stills, ``imagegen/still.py``) reads one job file path per stdin
line (``EXIT`` ends it), renders its views as ``render`` does, keeps the model loaded between jobs and answers each
job with one ``RESULT <json>`` stdout line (everything else it prints goes to stderr, the log). Before the first load
it checks the real device (``torch.cuda.mem_get_info``) against the job's ``fit`` (the model's measured load peak
plus the headroom that must stay free), answers ``no_fit`` without loading when it does not fit, and caps torch to
the free memory minus that headroom; after each job it empties the cache and reports the device's free memory with
the model idle (the app decides from it whether the model may stay resident beside an LTX render). Post-S13 L8: the
model is fused with the first job's LoRAs; a later job naming other LoRAs fails (the app loads a new child for it), so
a resident model never renders with a stale fusion. Progress goes to the events
file, one JSON object per line (``phase``, ``load``, ``view``, ``step``, ``view_done`` with its time and memory,
``done``); a view's kind is ``view_kind`` (``kind`` is the event's own name in ``training.driver.Events``).

**Memory.** The RTX 5090's 32 GiB and this machine's ~61 GiB of RAM decide how a family loads (measured in L1c,
``dev/cast_l1c/RESULTS.md``); torch is capped at the GPU's total minus ``headroom_gib`` so that much VRAM stays free.

* **flux2-klein** (4B transformer 7.2 GiB + Qwen3-4B text encoder 7.0 GiB, BF16): the whole pipeline on the GPU, as
  the card runs it. Post-S13 W1: the transformer and the text encoder are built empty and filled tensor by tensor from
  their safetensors files by positional reads (:func:`load_positional`: nothing is mapped, so host RAM holds one tensor
  at a time instead of a whole mapped file; HR measured the mapped load lowering available RAM by up to 8.3 GiB),
  straight onto the GPU in BF16, then handed to the pipeline; the VAE, tokenizer and scheduler load as before. A
  single-file transformer (another naming) still loads through ``from_single_file``. Post-S13 L6: the job's LoRAs (an
  Owner's LoRA in ``overrides\\image\\<model>\\lora\\``, on by default) are fused into the BF16 transformer once it is
  built, each ``W += strength * alpha / rank * B @ A`` (:func:`fuse_loras`); a LoRA in the original FLUX.2 naming
  (``double_blocks`` / ``single_blocks``, ai-toolkit's layout) is mapped to the diffusers module names by diffusers' own
  FLUX.2 LoRA converter (:func:`klein_lora_deltas`); a LoRA weight the transformer does not have fails the job.
* **qwen-image-edit** (20B transformer 38 GiB BF16 + Qwen2.5-VL-7B text encoder 15.4 GiB): neither fits beside the
  other, and the transformer alone does not fit at BF16. So, in two phases in this process: (1) the text encoder and
  the VAE on the GPU encode every view's prompt with its input pictures (the pipeline's own ``encode_prompt``), then
  the text encoder is freed; (2) the transformer is built empty and filled tensor by tensor from its shards
  (positional reads, nothing mapped, so host RAM holds one tensor at a time), straight onto the GPU in diffusers'
  standard *layerwise casting* layout (``enable_layerwise_casting``: FP8 E4M3 storage, BF16 compute, the model's own
  skip patterns kept BF16), about 20 GiB. The job's LoRAs (the camera-angle LoRA, a fast-sampling LoRA: diffusers/PEFT
  ``lora_A``/``lora_B`` keys, or ``lora_down``/``lora_up`` with a per-module ``alpha``) are fused into the BF16 weight
  before its FP8 cast, each ``W += strength * alpha / rank * B @ A``. A job's ``scheduler`` (a fast-sampling LoRA's
  config) replaces the folder's scheduler config.

**Parts (post-S13 L6).** A job's model may be an overlay (``imagegen/detect.py``): its ``parts`` name the folder each
part comes from (``overrides\\image\\<model>\\<part>`` or the system copy's); every part is read from there
(:func:`part`). The pipeline's other components (VAE, tokenizer, scheduler) load from the ``model_index.json``
folder, each one that the overlay takes from elsewhere explicitly from its own folder.
"""

from __future__ import annotations

import gc
import importlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

from i_am_the_director_now.imagegen.detect import part_path
from i_am_the_director_now.training.driver import Events, memory

PROBE_MARK = "IATDN-IMAGEGEN-PROBE "
RESULT_MARK = "RESULT "  # serve mode: one line per job (imagegen/still.py)
MODEL_PREFIXES = ("model.diffusion_model.", "diffusion_model.")
LORA_PREFIXES = ("transformer.", "diffusion_model.", "base_model.model.")
_LORA_KEY = re.compile(r"^(?P<module>.+)\.lora_(?P<part>A|B|down|up)(?:\.[A-Za-z0-9_]+)?\.weight$")
_ALPHA_KEY = re.compile(r"^(?P<module>.+)\.alpha$")
_PART = {"A": "A", "down": "A", "B": "B", "up": "B"}


def probe() -> dict[str, Any]:
    from importlib import metadata

    import diffusers  # noqa: F401
    import torch

    return {name: metadata.version(name) for name in ("diffusers", "transformers", "torch", "accelerate")} | {
        "cuda": torch.version.cuda}  # fmt: skip


def _strip(key: str, prefixes: tuple[str, ...]) -> str:
    for prefix in prefixes:
        if key.startswith(prefix):
            return key[len(prefix):]
    return key


def cap_vram(headroom_gib: float) -> dict[str, float]:
    import torch

    total = torch.cuda.get_device_properties(0).total_memory
    fraction = max(0.1, (total - headroom_gib * 2**30) / total)
    torch.cuda.set_per_process_memory_fraction(fraction, 0)
    return {"vram_total_gib": round(total / 2**30, 2), "vram_cap_gib": round(total * fraction / 2**30, 2)}


def lora_deltas(path: str, strength: float, alpha: float | None) -> dict[str, tuple[Any, Any, float]]:
    """Transformer weight key -> (A, B, scale) of a diffusers/PEFT LoRA file (tensors on the CPU)."""
    from i_am_the_director_now.inference.ltx_adapter import PositionalSafeOpen

    reader = PositionalSafeOpen(path)
    parts: dict[str, dict[str, Any]] = {}
    alphas: dict[str, float] = {}
    for key in reader.keys():
        name = _strip(key, LORA_PREFIXES)
        match = _LORA_KEY.match(name)
        if match is not None:
            parts.setdefault(match.group("module"), {})[_PART[match.group("part")]] = reader.get_tensor(key)
            continue
        found = _ALPHA_KEY.match(name)
        if found is not None:
            alphas[found.group("module")] = float(reader.get_tensor(key).float())
    out = {}
    for module, ab in parts.items():
        if set(ab) != {"A", "B"}:
            raise ValueError(f"LoRA {path} has an incomplete pair for {module}")
        rank = int(ab["A"].shape[0])
        module_alpha = alphas.get(module, alpha)
        out[f"{module}.weight"] = (ab["A"], ab["B"], strength * ((rank if module_alpha is None else module_alpha) / rank))
    return out


def klein_lora_deltas(path: str, strength: float, alpha: float | None) -> dict[str, tuple[Any, Any, float]]:
    """:func:`lora_deltas` of a FLUX.2 [klein] LoRA on the diffusers ``Flux2Transformer2DModel`` names (post-S13 L6).

    The original FLUX.2 naming (``double_blocks.N.img_attn.qkv``, ``single_blocks.N.linear1``, ...; ai-toolkit and
    BFL) goes through diffusers' own converter (``_convert_non_diffusers_flux2_lora_to_diffusers``, what
    ``Flux2LoraLoaderMixin.load_lora_weights`` uses for such a file: a fused ``qkv`` LoRA becomes ``to_q``/``to_k``/
    ``to_v`` with the shared ``A`` and ``B`` split in three); names already in the diffusers layout pass through it
    unchanged. Each pair's scale is folded into ``B`` first, so the result's scale is 1."""
    import torch
    from diffusers.loaders.lora_conversion_utils import _convert_non_diffusers_flux2_lora_to_diffusers as convert

    state: dict[str, Any] = {}
    for name, (a, b, scale) in lora_deltas(path, strength, alpha).items():
        module = name[: -len(".weight")]
        state[f"diffusion_model.{module}.lora_A.weight"] = a
        state[f"diffusion_model.{module}.lora_B.weight"] = b.to(torch.float32) * scale
    try:
        converted = convert(state)
    except ValueError as exc:
        raise ValueError(f"LoRA {Path(path).name} has weights no FLUX.2 [klein] module matches: {exc}"[:600]) from None
    pairs: dict[str, dict[str, Any]] = {}
    for key, tensor in converted.items():
        match = re.match(r"^transformer\.(?P<module>.+)\.lora_(?P<part>A|B)\.weight$", key)
        if match is None:
            raise ValueError(f"LoRA {Path(path).name}: unexpected converted key {key}")
        pairs.setdefault(match.group("module"), {})[match.group("part")] = tensor
    return {f"{module}.weight": (ab["A"], ab["B"], 1.0) for module, ab in pairs.items()}


def fuse_loras(model: Any, loras: list[dict[str, Any]], events: Events,
               deltas_of: Any = klein_lora_deltas) -> int:  # fmt: skip
    """Fuse ``loras`` into the built ``model``'s weights in place (post-S13 L6, FLUX.2 [klein]): every target is
    checked first (a weight the model does not have, or of another shape, fails before anything changes); then each
    ``W += B @ A`` in FP32, stored back in the weight's dtype. Returns the number of weights fused."""
    import torch

    params = dict(model.named_parameters())
    plan: list[tuple[str, Any, Any, float]] = []
    unmatched: list[str] = []
    for lora in loras:
        for name, (a, b, scale) in deltas_of(lora["path"], float(lora["strength"]), lora.get("alpha")).items():
            p = params.get(name)
            if p is None:
                unmatched.append(name)
            elif (int(b.shape[0]), int(a.shape[1])) != tuple(p.shape):
                raise ValueError(f"LoRA {lora['id']}: {name} is {tuple(p.shape)}, the LoRA's update is "
                                 f"{(int(b.shape[0]), int(a.shape[1]))}")  # fmt: skip
            else:
                plan.append((name, a, b, scale))
    if unmatched:
        raise ValueError(f"the LoRA targets {len(unmatched)} weights the transformer does not have (e.g. {unmatched[0]})")
    with torch.no_grad():
        for name, a, b, scale in plan:
            p = params[name]
            acc = p.data.to(torch.float32)
            acc += scale * (b.to(p.device, torch.float32) @ a.to(p.device, torch.float32))
            p.data.copy_(acc.to(p.dtype))
            del acc
    events.emit("loaded", part="loras", fused_lora_weights=len(plan), loras=[x["id"] for x in loras], **memory())
    return len(plan)


def load_transformer_fp8(transformer_cls: Any, config_dir: Path, files: list[Path], *, loras: list[dict[str, Any]],
                         events: Events) -> Any:  # fmt: skip
    """The transformer filled tensor by tensor onto the GPU in diffusers' layerwise-casting layout (see the module)."""
    import torch
    from accelerate import init_empty_weights
    from accelerate.utils import set_module_tensor_to_device

    from i_am_the_director_now.inference.ltx_adapter import PositionalSafeOpen

    config = transformer_cls.load_config(str(config_dir))
    with init_empty_weights():
        model = transformer_cls.from_config(config)
    model.eval()
    model.enable_layerwise_casting(storage_dtype=torch.float8_e4m3fn, compute_dtype=torch.bfloat16)
    params = dict(model.named_parameters())
    target = {name: (torch.float8_e4m3fn if p.dtype == torch.float8_e4m3fn else torch.bfloat16) for name, p in params.items()}
    deltas: dict[str, list[tuple[Any, Any, float]]] = {}
    for lora in loras:
        for name, delta in lora_deltas(lora["path"], float(lora["strength"]), lora.get("alpha")).items():
            deltas.setdefault(name, []).append(delta)
    loaded: set[str] = set()
    fused = 0
    total = sum(len(PositionalSafeOpen(f).keys()) for f in files)
    done = 0
    for file in files:
        reader = PositionalSafeOpen(file)
        for key in reader.keys():
            name = _strip(key, MODEL_PREFIXES)
            done += 1
            if name not in params:
                raise ValueError(f"{Path(file).name} has a tensor the {transformer_cls.__name__} does not: {name}")
            tensor = reader.get_tensor(key).to("cuda")
            if name in deltas:
                acc = tensor.float()
                for a, b, scale in deltas.pop(name):
                    acc += scale * (b.to("cuda").float() @ a.to("cuda").float())
                    fused += 1
                tensor = acc.to(torch.bfloat16)
            set_module_tensor_to_device(model, name, "cuda", value=tensor.to(target[name]), dtype=target[name])
            loaded.add(name)
            del tensor
            if done % 100 == 0 or done == total:
                events.emit("load", part="transformer", done=done, total=total, **memory())
    missing = sorted(set(params) - loaded)
    if missing:
        raise ValueError(f"the transformer files lack {len(missing)} tensors (e.g. {missing[0]})")
    if deltas:
        raise ValueError(f"the LoRA targets {len(deltas)} weights the transformer does not have (e.g. {next(iter(deltas))})")
    model.to("cuda")  # buffers built at init
    stored = {str(d): sum(p.numel() * p.element_size() for p in params2) for d, params2 in _by_dtype(model).items()}
    events.emit("loaded", part="transformer", fused_lora_weights=fused, bytes_by_dtype=stored, **memory())
    return model


def load_positional(model: Any, files: list[Path], *, dtype: Any, events: Events, part: str,
                    prefixes: tuple[str, ...] = (), device: str = "cuda") -> list[str]:  # fmt: skip
    """Fill the empty (meta) ``model`` tensor by tensor from ``files`` onto ``device`` in ``dtype`` (post-S13 W1).

    Positional reads (``PositionalSafeOpen``: the header plus one ``readinto`` per tensor, nothing mapped), so the
    host holds one tensor at a time. Every tensor in the files must belong to the model (else ``ValueError``); returns
    the parameters and persistent buffers the files did not fill (tied weights are tied afterwards by the caller)."""
    from accelerate.utils import set_module_tensor_to_device

    from i_am_the_director_now.inference.ltx_adapter import PositionalSafeOpen

    wanted = {name for name, _ in model.named_parameters()} | {
        name for name, _ in model.named_buffers() if not _non_persistent(model, name)}  # fmt: skip
    loaded: set[str] = set()
    readers = [PositionalSafeOpen(f) for f in files]
    total = sum(len(r.keys()) for r in readers)
    done = 0
    for reader in readers:
        for key in reader.keys():
            name = _strip(key, prefixes)
            done += 1
            if name not in wanted:
                raise ValueError(f"{part}: the file has a tensor the model does not: {name}")
            tensor = reader.get_tensor(key)
            set_module_tensor_to_device(model, name, device, value=tensor.to(device, dtype=dtype), dtype=dtype)
            loaded.add(name)
            del tensor
            if done % 100 == 0 or done == total:
                events.emit("load", part=part, done=done, total=total, **memory())
    missing = sorted(wanted - loaded)
    return missing


def _non_persistent(model: Any, name: str) -> bool:
    module_name, _, buffer = name.rpartition(".")
    module = model.get_submodule(module_name) if module_name else model
    return buffer in getattr(module, "_non_persistent_buffers_set", set())


def klein_transformer(folder: Path, events: Events) -> Any:
    """klein's diffusers transformer from its ``transformer`` folder, positionally filled (see the module)."""
    import torch
    from accelerate import init_empty_weights
    from diffusers import Flux2Transformer2DModel

    config = Flux2Transformer2DModel.load_config(str(folder))
    with init_empty_weights():
        model = Flux2Transformer2DModel.from_config(config)
    missing = load_positional(model, sorted(Path(folder).glob("*.safetensors")), dtype=torch.bfloat16,
                              events=events, part="transformer")  # fmt: skip
    if missing:
        raise ValueError(f"the transformer files lack {len(missing)} tensors (e.g. {missing[0]})")
    model.to("cuda")  # non-persistent buffers built at init
    return model.eval()


def klein_text_encoder(folder: Path, events: Events) -> Any:
    """klein's Qwen3 text encoder from its ``text_encoder`` folder, positionally filled (see the module); its tied
    output head is tied after."""
    import torch
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(str(folder))
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16)
    missing = load_positional(model, sorted(Path(folder).glob("*.safetensors")), dtype=torch.bfloat16,
                              events=events, part="text_encoder")  # fmt: skip
    model.tie_weights()  # the output head shares the filled input embedding (tie_word_embeddings)
    still = [name for name, p in model.named_parameters(remove_duplicate=False) if p.is_meta]
    if still:
        raise ValueError(f"the text encoder files lack {len(still)} tensors (e.g. {still[0]}; files lack {missing[:1]})")
    model.to("cuda")  # non-persistent buffers (rotary) built at init
    return model.eval()


def _by_dtype(model: Any) -> dict[Any, list[Any]]:
    out: dict[Any, list[Any]] = {}
    for p in model.parameters():
        out.setdefault(p.dtype, []).append(p)
    return out


def part(model: dict[str, Any], name: str) -> Path:
    """Where the job's model has one part (post-S13 L6: an overlay's own folder for it)."""
    return part_path(model, name)


def scheduler_for(job: dict[str, Any], scheduler_cls: Any, folder: Path) -> Any:
    """The model's scheduler (``folder``: its ``scheduler`` folder), or the job's own config (a fast-sampling LoRA's)
    when it names one."""
    if job.get("scheduler"):
        return scheduler_cls.from_config(dict(job["scheduler"]))
    return scheduler_cls.from_pretrained(str(folder))


def transformer_files(model: dict[str, Any]) -> list[Path]:
    if model["layout"] == "single-file":
        return [Path(model["path"])]
    return sorted(part(model, "transformer").glob("*.safetensors"))


def elsewhere(model: dict[str, Any], passed: dict[str, Any], dtype: Any) -> dict[str, Any]:
    """The pipeline components the overlay takes from another folder than the ``model_index.json`` one (post-S13
    L6), each loaded from its own folder with the class the index names (models in ``dtype`` on the GPU)."""
    from diffusers import ModelMixin

    index_file = part(model, "model_index.json")
    home = index_file.parent
    index = json.loads(index_file.read_text(encoding="utf-8"))
    out: dict[str, Any] = {}
    for name, spec in index.items():
        if name in passed or not isinstance(spec, list) or len(spec) != 2 or spec[0] is None:
            continue
        where = part(model, name)
        if where == home / name:
            continue
        cls = getattr(importlib.import_module(spec[0]), spec[1])
        if isinstance(cls, type) and issubclass(cls, ModelMixin):
            out[name] = cls.from_pretrained(str(where), torch_dtype=dtype).to("cuda")
        else:
            out[name] = cls.from_pretrained(str(where))
    return out


def inpaint_inputs(view: dict[str, Any]) -> tuple[Any, Any]:
    """An inpainting view's one picture (RGB) and its mask (``L``, 255 = paint; ``imagegen/start_compose.inpaint_mask``)."""
    from PIL import Image

    if len(view["images"]) != 1:
        raise ValueError("an inpainting view takes exactly one picture")
    with Image.open(view["images"][0]) as picture, Image.open(view["mask"]) as mask:
        image, mask_image = picture.convert("RGB"), mask.convert("L")
    if mask_image.size != image.size:
        raise ValueError("the inpainting mask is not the picture's size")
    return image, mask_image


class QwenEdit:
    """qwen-image-edit: prompts encoded first, then the FP8-stored transformer (see the module). An ``inpaint`` job
    (post-S13 S1b, Fit) uses diffusers' ``QwenImageEditInpaintPipeline`` instead of the edit-plus pipeline, with its own
    prompt template and picture size (encoded as its ``__call__`` would encode them)."""

    def __init__(self, job: dict[str, Any], events: Events) -> None:
        import torch
        from diffusers import AutoencoderKLQwenImage, FlowMatchEulerDiscreteScheduler, QwenImageEditInpaintPipeline
        from diffusers import QwenImageEditPlusPipeline, QwenImageTransformer2DModel
        from diffusers.pipelines.qwenimage import pipeline_qwenimage_edit_inpaint as inpaint_module
        from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import CONDITION_IMAGE_SIZE, calculate_dimensions
        from PIL import Image
        from transformers import Qwen2_5_VLForConditionalGeneration, Qwen2Tokenizer, Qwen2VLProcessor

        self.events = events
        self.inpaint = bool(job.get("inpaint"))
        model = job["model"]
        bf16 = torch.bfloat16
        events.emit("phase", phase="text_encoder", **memory())
        text_encoder = Qwen2_5_VLForConditionalGeneration.from_pretrained(str(part(model, "text_encoder")), dtype=bf16,
                                                                         device_map="cuda")  # fmt: skip
        vae = AutoencoderKLQwenImage.from_pretrained(str(part(model, "vae")), torch_dtype=bf16).to("cuda")
        pipe_cls = QwenImageEditInpaintPipeline if self.inpaint else QwenImageEditPlusPipeline
        pipe = pipe_cls(
            scheduler=scheduler_for(job, FlowMatchEulerDiscreteScheduler, part(model, "scheduler")), vae=vae,
            text_encoder=text_encoder, tokenizer=Qwen2Tokenizer.from_pretrained(str(part(model, "tokenizer"))),
            processor=Qwen2VLProcessor.from_pretrained(str(part(model, "processor"))), transformer=None,
        )  # fmt: skip
        pipe.set_progress_bar_config(disable=True)
        events.emit("loaded", part="text_encoder", **memory())
        self.embeds: dict[str, dict[str, Any]] = {}
        with torch.inference_mode():
            for view in job["views"]:
                if self.inpaint:  # the inpainting pipeline's own prompt picture: its one picture at ~1 MP
                    image, _mask = inpaint_inputs(view)
                    if view.get("prompt_image"):  # post-S13 F1b: the prompt read from the photo alone, sized alike
                        with Image.open(view["prompt_image"]) as photo:
                            image = photo.convert("RGB")
                    w, h, _ = inpaint_module.calculate_dimensions(1024 * 1024, image.width / image.height)
                    cond = pipe.image_processor.resize(image, h, w)
                else:
                    images = [Image.open(p).convert("RGB") for p in view["images"]]
                    cond = []
                    for img in images:
                        w, h = calculate_dimensions(CONDITION_IMAGE_SIZE, img.width / img.height)
                        cond.append(pipe.image_processor.resize(img, h, w))
                pe, pm = pipe.encode_prompt(prompt=view["prompt"], image=cond, device="cuda")
                entry = {"prompt_embeds": pe, "prompt_embeds_mask": pm}
                if view.get("true_cfg") and view.get("negative") is not None:
                    ne, nm = pipe.encode_prompt(prompt=view["negative"], image=cond, device="cuda")
                    entry |= {"negative_prompt_embeds": ne, "negative_prompt_embeds_mask": nm}
                self.embeds[view["kind"]] = entry
        events.emit("encoded", views=len(job["views"]), **memory())
        pipe.register_modules(text_encoder=None)
        del text_encoder
        gc.collect()
        torch.cuda.empty_cache()
        events.emit("phase", phase="transformer", **memory())
        transformer = load_transformer_fp8(QwenImageTransformer2DModel, part(model, "transformer"), transformer_files(model),
                                           loras=job.get("loras") or [], events=events)  # fmt: skip
        pipe.register_modules(transformer=transformer)
        self.pipe = pipe

    def render(self, view: dict[str, Any], on_step: Any) -> Any:
        import torch
        from PIL import Image

        extra = self.embeds[view["kind"]]
        cfg = view.get("true_cfg") or 1.0
        generator = torch.Generator("cuda").manual_seed(int(view["seed"]))
        if self.inpaint:  # the pipeline sizes its output from the picture (~1 MP of its shape)
            image, mask = inpaint_inputs(view)
            with torch.inference_mode():
                out = self.pipe(image=image, mask_image=mask, strength=float(view["strength"]),
                                num_inference_steps=view["steps"], true_cfg_scale=cfg, generator=generator,
                                callback_on_step_end=on_step, **extra)  # fmt: skip
            return out.images[0]
        images = [Image.open(p).convert("RGB") for p in view["images"]]
        with torch.inference_mode():
            out = self.pipe(image=images, height=view["height"], width=view["width"], num_inference_steps=view["steps"],
                            true_cfg_scale=cfg, generator=generator, callback_on_step_end=on_step, **extra)  # fmt: skip
        return out.images[0]


class Flux2Klein:
    """flux2-klein: the whole pipeline on the GPU (see the module). An ``inpaint`` job (post-S13 S1b, Fit) also builds
    diffusers' ``Flux2KleinInpaintPipeline`` over the same modules; a view with a ``mask`` renders through it."""

    def __init__(self, job: dict[str, Any], events: Events) -> None:
        import torch
        from diffusers import Flux2KleinInpaintPipeline, Flux2KleinPipeline, Flux2Transformer2DModel

        model = job["model"]
        bf16 = torch.bfloat16
        events.emit("phase", phase="pipeline", **memory())
        extra: dict[str, Any] = {}
        if model["layout"] == "single-file":
            extra["transformer"] = Flux2Transformer2DModel.from_single_file(
                model["path"], config=str(part(model, "transformer").parent), subfolder="transformer", torch_dtype=bf16)
        else:
            extra["transformer"] = klein_transformer(part(model, "transformer"), events)
            events.emit("loaded", part="transformer", **memory())
        extra["text_encoder"] = klein_text_encoder(part(model, "text_encoder"), events)
        events.emit("loaded", part="text_encoder", **memory())
        extra.update(elsewhere(model, extra, bf16))  # post-S13 L6: an overlay's parts from their own folders
        pipe = Flux2KleinPipeline.from_pretrained(str(part(model, "model_index.json").parent), torch_dtype=bf16,
                                                  device_map="cuda", **extra)  # fmt: skip
        self.fused = 0  # post-S13 L8: the weights the job's LoRAs changed (reported by serve)
        if job.get("loras"):  # post-S13 L6: fused into the built BF16 transformer
            self.fused = fuse_loras(pipe.transformer, job["loras"], events)
        pipe.set_progress_bar_config(disable=True)
        self.pipe = pipe
        self.inpaint = None
        if job.get("inpaint"):  # post-S13 S1b (Fit): diffusers' inpainting pipeline over the same loaded modules
            self.inpaint = Flux2KleinInpaintPipeline(scheduler=pipe.scheduler, vae=pipe.vae, text_encoder=pipe.text_encoder,
                                                     tokenizer=pipe.tokenizer, transformer=pipe.transformer,
                                                     is_distilled=bool(getattr(pipe.config, "is_distilled", False)))  # fmt: skip
            self.inpaint.set_progress_bar_config(disable=True)
        events.emit("loaded", part="pipeline", **memory())

    def render(self, view: dict[str, Any], on_step: Any) -> Any:
        import torch
        from PIL import Image

        generator = torch.Generator("cuda").manual_seed(int(view["seed"]))
        if view.get("mask"):  # the pipeline sizes its output from the picture (at most 1 MP of its shape)
            if self.inpaint is None:
                raise ValueError("an inpainting view in a job that is not an inpainting job")
            image, mask = inpaint_inputs(view)
            with torch.inference_mode():
                out = self.inpaint(prompt=view["prompt"], image=image, mask_image=mask, strength=float(view["strength"]),
                                   num_inference_steps=view["steps"], guidance_scale=view.get("guidance") or 1.0,
                                   generator=generator, callback_on_step_end=on_step)  # fmt: skip
            return out.images[0]
        images = [Image.open(p).convert("RGB") for p in view["images"]]
        with torch.inference_mode():  # no picture (post-S13 S1, Generate from text): the pipeline's text-to-image
            out = self.pipe(image=images or None, prompt=view["prompt"], height=view["height"], width=view["width"],
                            num_inference_steps=view["steps"], guidance_scale=view.get("guidance") or 1.0,
                            generator=generator, callback_on_step_end=on_step)  # fmt: skip
        return out.images[0]


RUNNERS = {"qwen-image-edit": QwenEdit, "flux2-klein": Flux2Klein}


def prepare_view(view: dict[str, Any]) -> dict[str, Any]:
    """The view to render (post-S13 F3): a view with ``canvas`` gets its one picture built now (an earlier view of the
    same job may have made its source); any other view as it is."""
    spec = view.get("canvas")
    if not spec:
        return view
    from PIL import Image

    from i_am_the_director_now.imagegen.start_compose import green_canvas

    with Image.open(spec["source"]) as opened:
        canvas = green_canvas(opened.convert("RGB"), (int(spec["size"][0]), int(spec["size"][1])),
                              tuple(int(v) for v in spec["box"]), tuple(int(v) for v in spec["fill"]))  # fmt: skip
    save = Path(spec["save"])
    tmp = save.with_name(save.name + ".tmp")
    canvas.save(tmp, format="PNG")
    tmp.replace(save)
    return {**view, "images": [str(save)]}


def render(job_path: Path, events: Events) -> None:
    import torch

    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    started = time.perf_counter()
    events.emit("phase", phase="loading", **cap_vram(float(job.get("headroom_gib", 2.0))), **memory())
    runner = RUNNERS[job["family"]](job, events)
    load_s = round(time.perf_counter() - started, 1)
    events.emit("phase", phase="rendering", load_s=load_s, **memory())
    views = job["views"]
    for index, view in enumerate(views):
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        events.emit("view", index=index, total=len(views), view_kind=view["kind"])

        def on_step(_pipe: Any, step: int, _t: Any, kwargs: dict[str, Any], kind: str = view["kind"]) -> dict[str, Any]:
            events.emit("step", view_kind=kind, step=step + 1, total=int(view["steps"]))
            return kwargs

        image = runner.render(prepare_view(view), on_step)
        out = Path(view["output"])
        tmp = out.with_name(out.name + ".tmp")
        image.save(tmp, format="PNG")
        tmp.replace(out)
        events.emit("view_done", index=index, view_kind=view["kind"], seconds=round(time.perf_counter() - t0, 2),
                    width=image.width, height=image.height, **memory())  # fmt: skip
    events.emit("done", load_s=load_s, total_s=round(time.perf_counter() - started, 1), **memory())


def _render_views(runner: Any, job: dict[str, Any], events: Events) -> dict[str, float]:
    import torch

    seconds: dict[str, float] = {}
    for index, view in enumerate(job["views"]):
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        events.emit("view", index=index, total=len(job["views"]), view_kind=view["kind"])
        image = runner.render(prepare_view(view), lambda _p, _s, _t, kwargs: kwargs)
        out = Path(view["output"])
        tmp = out.with_name(out.name + ".tmp")
        image.save(tmp, format="PNG")
        tmp.replace(out)
        seconds[view["kind"]] = round(time.perf_counter() - t0, 2)
        events.emit("view_done", index=index, view_kind=view["kind"], seconds=seconds[view["kind"]],
                    width=image.width, height=image.height, **memory())  # fmt: skip
    return seconds


def lora_set(job: dict[str, Any]) -> tuple[tuple[str, str, float], ...]:
    """The LoRAs a job's model is fused with (post-S13 L8): id, file and strength of each."""
    return tuple((str(x["id"]), str(x["path"]), float(x["strength"])) for x in job.get("loras") or [])


def serve(lines: Any, protocol: Any) -> int:
    """The resident loop (see the module): ``lines`` are the job paths, ``protocol`` gets the RESULT lines."""
    import torch

    gib = float(2**30)
    runner = None
    fused: tuple[tuple[str, str, float], ...] = ()
    for line in lines:
        cmd = line.strip()
        if not cmd:
            continue
        if cmd == "EXIT":
            break
        out: dict[str, Any] = {"ok": False}
        failed = False
        try:
            job_path = Path(cmd)
            job = json.loads(job_path.read_text(encoding="utf-8"))
            events = Events(job_path.with_name("events.jsonl"))
            started = time.perf_counter()
            load_s = 0.0
            if runner is None:
                free, total = torch.cuda.mem_get_info()
                fit = job["fit"]
                out.update(free_gib_before=round(free / gib, 2), total_gib=round(total / gib, 2))
                if free / gib - float(fit["load_peak_gib"]) < float(fit["headroom_gib"]):
                    out["no_fit"] = True
                    events.emit("phase", phase="no_fit", **out, **memory())
                    protocol.write(RESULT_MARK + json.dumps(out) + "\n")
                    protocol.flush()
                    continue
                fraction = max(0.1, (free - float(fit["headroom_gib"]) * gib) / total)
                torch.cuda.set_per_process_memory_fraction(fraction, 0)
                out["cap_gib"] = round(total * fraction / gib, 2)
                events.emit("phase", phase="loading", **out, **memory())
                runner = RUNNERS[job["family"]](job, events)
                fused = lora_set(job)
                load_s = round(time.perf_counter() - started, 1)
            elif lora_set(job) != fused:
                raise ValueError(f"the loaded model is fused with other LoRAs ({[x[0] for x in fused]}) than this job "
                                 f"names ({[x[0] for x in lora_set(job)]}): load it again")  # fmt: skip
            out.update(loras=[x[0] for x in fused], fused_lora_weights=getattr(runner, "fused", None))
            events.emit("phase", phase="rendering", load_s=load_s, **memory())
            seconds = _render_views(runner, job, events)
            torch.cuda.empty_cache()
            free_after, _ = torch.cuda.mem_get_info()
            idle = {"allocated_gib": round(torch.cuda.memory_allocated() / gib, 2),
                    "reserved_gib": round(torch.cuda.memory_reserved() / gib, 2), "free_gib": round(free_after / gib, 2)}
            out.update(ok=True, load_s=load_s, seconds=next(iter(seconds.values()), None), view_s=seconds, idle=idle,
                       total_s=round(time.perf_counter() - started, 2), peak=memory())  # fmt: skip
            events.emit("done", **{k: v for k, v in out.items() if k != "ok"})
        except Exception as exc:  # noqa: BLE001 - reported; the loop ends (a half-loaded model is not reused)
            out = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:800]}
            failed = True
        protocol.write(RESULT_MARK + json.dumps(out) + "\n")
        protocol.flush()
        if failed:
            return 1
    return 0


def main(argv: list[str]) -> int:
    if len(argv) == 2 and argv[1] == "serve":
        protocol = sys.stdout
        sys.stdout = sys.stderr  # library prints never reach the protocol pipe
        return serve(sys.stdin, protocol)
    if len(argv) >= 2 and argv[1] == "probe":
        print(PROBE_MARK + json.dumps(probe(), sort_keys=True), flush=True)
        return 0
    if len(argv) == 4 and argv[1] == "render":
        render(Path(argv[2]), Events(Path(argv[3])))
        return 0
    if len(argv) == 4 and argv[1] == "cutout":  # post-S13 C2f: the sheet's photos cut out (imagegen/cutouts.py)
        from i_am_the_director_now.imagegen import cutouts

        cutouts.run(Path(argv[2]), Events(Path(argv[3])))
        return 0
    print("usage: python -I -m i_am_the_director_now.imagegen.driver probe | render <job.json> <events.jsonl> | "
          "cutout <request.json> <events.jsonl> | serve", file=sys.stderr)  # fmt: skip
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
