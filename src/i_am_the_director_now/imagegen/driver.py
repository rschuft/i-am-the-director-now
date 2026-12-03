"""The image render driver: one windowless child process per job (``imagegen/jobs.py``).

``python -I -m i_am_the_director_now.imagegen.driver probe`` imports diffusers and prints one JSON line of versions.
``... render <job.json> <events.jsonl>`` loads the job's image-edit model, renders each of the job's views to its
PNG and ends; the app kills the process tree to cancel. The starting image's jobs (``imagegen/start_jobs.py``) use it:
Fit sends one picture (the photo on a canvas with empty margins), Generate none or the actors' pictures; a view without
pictures is text-to-image (FLUX.2 [klein] only).
A view with ``canvas`` (Fit's outpaint
with the green-border LoRA) has its one picture built here just before it renders (:func:`prepare_view`): ``source``
(the photo, or an earlier view's output: a later pass) scaled into ``box`` on a ``size`` canvas of ``fill`` green
(``start_compose.green_canvas``), saved to ``save``.
``... cutout <request.json> <events.jsonl>`` cuts the job's photos out onto the studio grey with
BiRefNet (``imagegen/cutouts.py``, the training's background step) and ends, before ``render`` starts.
``... serve`` (the end-frame hold's end stills, ``imagegen/still.py``) reads one job file path per stdin
line (``EXIT`` ends it), renders its views as ``render`` does, keeps the model loaded between jobs and answers each
job with one ``RESULT <json>`` stdout line (everything else it prints goes to stderr, the log). Before the first load
it reads the card device-wide (``device_memory.read``, before its own CUDA context exists, ADR 0031: torch's own view
leaves other processes out) and decides how the model loads (``still.exclusive_mode`` when the job's ``fit`` says that
no video worker runs, else ``still.beside_worker_mode``), answers ``no_fit`` without loading when it does not fit, and
limits torch to the free memory minus the headroom and its context; after each job it empties the cache and reports the
device's free memory with the model idle (a record). The
model is fused with the first job's LoRAs; a later job naming other LoRAs fails (the app loads a new child for it), so
a resident model never renders with a stale fusion. Progress goes to the events
file, one JSON object per line (``phase``, ``load``, ``view``, ``step``, ``view_done`` with its time and memory,
``done``); a view's kind is ``view_kind`` (``kind`` is the event's own name in ``training.driver.Events``).

**Memory.** The RTX 5090's 32 GiB and the target PC's ~61 GiB of RAM decide how the model loads (measured on the
target PC); torch is limited to what the whole card has free minus the headroom and this process's CUDA context, so
that the headroom stays free beside everything else on the card (``still.allocator_limit_gib``, ADR 0031).

**flux2-klein** (4B transformer 7.2 GiB + its 4B text encoder 7.0 GiB, BF16): the whole pipeline on the GPU, as the card
runs it. The transformer and the text encoder are built empty and filled tensor by tensor from their safetensors files
by positional reads (:func:`load_positional`: nothing is mapped, so host RAM holds one tensor at a time instead of a
whole mapped file; HR measured the mapped load lowering available RAM by up to 8.3 GiB), straight onto the GPU in BF16,
then handed to the pipeline; the VAE, tokenizer and scheduler load as before. A single-file transformer (another
naming) still loads through ``from_single_file``, except a GGUF (ADR 0035, told by its header): its tensors are decoded
to BF16 straight onto the device the model loads on, a chunk of whole blocks at a time, as diffusers' FLUX.2 single-file
conversion names and cuts them (:func:`klein_gguf_transformer`), so memory, speed and the LoRAs' fusing are as with the
official files. The job's LoRAs (a user's LoRA in ``overrides\\image\\<model>\\lora\\``,
on by default) are fused into the BF16 transformer once it is built, each ``W += strength * alpha / rank * B @ A``
(:func:`fuse_loras`); a LoRA in the original FLUX.2 naming (``double_blocks`` / ``single_blocks``, ai-toolkit's
layout) is mapped to the diffusers module names by diffusers' own FLUX.2 LoRA converter (:func:`klein_lora_deltas`); a
LoRA weight the transformer does not have fails the job. W52 removed the other image family and its loader.

**Smaller cards** (W51, ADR 0026). klein loads whole when its load peak plus the headroom fits the card's free memory
(as the measurement-only cap makes it look, ``inference/vram_cap.py``); with the card to itself it otherwise loads
**offloaded** when that fits: the same
positional fill into host RAM instead of the GPU, its LoRAs summed on the GPU one weight at a time and stored back on the
CPU, then diffusers' standard ``enable_sequential_cpu_offload`` brings each layer's weights to the GPU while that layer
runs (no quantization, no conversion). W54 replaced W51's whole-part offload (``enable_model_cpu_offload``), which
placed the text encoder, the transformer and the VAE on the GPU whole, in its declared order (text encoder,
transformer, VAE) and not the order the pipeline runs them in (text encoder, the VAE encoding the job's pictures, the
transformer, the VAE decoding): the text encoder (7.6 GiB) stayed on the GPU while the VAE encoded Fit's canvas, and
even without that the whole transformer (7.3 GiB) plus Fit's denoising (the canvas's tokens beside the picture's) left
too little of a 12 GiB card; layer by layer the job peaks at about 3 GiB, the same pictures bit for bit, about as fast
with klein's 4 steps. ``render`` (Generate and Fit) and an edit with no video worker running (``serve``) choose by the
same ``still.exclusive_mode`` (ADR 0031); beside the worker klein loads whole or not at all. An offloaded load also needs
the floor plus its host need (``host_short`` otherwise); ``render`` says why it cannot load with a ``host_short`` or a
``card_short`` event.

**Lean** (W58, ADR 0029). An offloaded klein keeps its text encoder in host RAM (7.5 GiB) though only a new prompt needs
it. When the computer is short of memory (``still.offload_retention``, read here right before the load) it runs lean:
the text encoder is built empty and never filled; accelerate's offload hook (the mechanism of the sequential offload)
takes each layer's weights from :func:`file_weights`, which reads them from their files straight to the GPU when the
layer runs, large tensors a part at a time. Nothing of it is ever held in host RAM, so there is nothing to free before
the transformer loads (loading it whole and dropping it first was measured: the freed memory stayed in the process), and
new words on a resident model leave the transformer, and the LoRAs fused into it, where they are. The last prompt's
embeddings are kept, so the same words again need no text encoder. The same weights and steps: the same pictures. The
choice is the child's, so the job files are the same either way; its answer and events name it (``retention``).

**Parts.** A job's model may be an overlay (``imagegen/detect.py``): its ``parts`` name the folder each
part comes from (``overrides\\image\\<model>\\<part>`` or the system copy's); every part is read from there
(:func:`part`). The pipeline's other components (VAE, tokenizer, scheduler) load from the ``model_index.json``
folder, each one that the overlay takes from elsewhere explicitly from its own folder.

**Code.** A model folder can only name the classes the app uses: before anything of the model is imported or loaded,
its ``model_index.json`` and its text encoder's ``config.json`` are checked against the classes written in the code
(``detect.check_code``, :func:`check_model_code`); a folder naming anything else fails the job with the reason (a
``refused`` event, or ``refused`` in serve's answer). The components loaded here take their classes from
:func:`component_classes`, never from a name the folder gives.
"""

from __future__ import annotations

import json
import re
import sys
import time
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from i_am_the_director_now import device_memory, host_memory
from i_am_the_director_now.host_memory import FULL, LEAN
from i_am_the_director_now.imagegen.detect import (
    FAMILIES,
    KLEIN_FAMILY,
    ImageModelRejected,
    check_code,
    index_refusal,
    part_path,
)
from i_am_the_director_now.imagegen.still import (
    CARD,
    HOST,
    OFFLOAD,
    WHOLE,
    allocator_limit_gib,
    beside_worker_mode,
    exclusive_mode,
    offload_host_need_gib,
    offload_retention,
)
from i_am_the_director_now.inference import vram_cap
from i_am_the_director_now.models.formats import sniff
from i_am_the_director_now.training.driver import Events, memory

PROBE_MARK = "IATDN-IMAGEGEN-PROBE "
KLEIN = FAMILIES[KLEIN_FAMILY]  # the one family this driver loads (its classes: component_classes)
RESULT_MARK = "RESULT "  # serve mode: one line per job (imagegen/still.py)
STREAM_CHUNK_BYTES = 64 * 2**20  # W58: how much of a tensor :class:`FileWeights` holds in host RAM at once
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


def limit_vram(card: device_memory.Card | None) -> float:
    """Limit torch's allocator to what ``card``, read before this process's CUDA context existed, leaves it
    (``still.allocator_limit_gib``), and return the limit (GiB). Its fraction is of torch's own total of the device."""
    import torch

    total = torch.cuda.get_device_properties(0).total_memory
    limit = allocator_limit_gib(None if card is None else card.free_gib)
    fraction = min(1.0, limit * 2**30 / total)
    torch.cuda.set_per_process_memory_fraction(fraction, 0)
    return round(total * fraction / 2**30, 2)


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
    """:func:`lora_deltas` of a FLUX.2 [klein] LoRA on the diffusers ``Flux2Transformer2DModel`` names.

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
               deltas_of: Any = klein_lora_deltas, compute: Any = None) -> int:  # fmt: skip
    """Fuse ``loras`` into the built ``model``'s weights in place (FLUX.2 [klein]): every target is
    checked first (a weight the model does not have, or of another shape, fails before anything changes); then each
    ``W += B @ A`` in FP32, stored back in the weight's dtype. Returns the number of weights fused. ``compute``: where
    the sum is made (None: on the weight's own device; W51's offloaded klein, kept on the CPU, sums on the GPU, one
    weight at a time, so its fused weights are the whole load's bit for bit)."""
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
            device = p.device if compute is None else torch.device(compute)
            acc = p.data.to(device, torch.float32)
            acc += scale * (b.to(device, torch.float32) @ a.to(device, torch.float32))
            p.data.copy_(acc.to(p.dtype))
            del acc
    events.emit("loaded", part="loras", fused_lora_weights=len(plan), loras=[x["id"] for x in loras], **memory())
    return len(plan)


def load_positional(model: Any, files: list[Path], *, dtype: Any, events: Events, part: str,
                    prefixes: tuple[str, ...] = (), device: str = "cuda") -> list[str]:  # fmt: skip
    """Fill the empty (meta) ``model`` tensor by tensor from ``files`` onto ``device`` in ``dtype``.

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


def klein_transformer(folder: Path, events: Events, device: str = "cuda") -> Any:
    """klein's diffusers transformer from its ``transformer`` folder, positionally filled (see the module) onto
    ``device`` (W51: ``cpu`` when it loads offloaded)."""
    import torch
    from accelerate import init_empty_weights
    from diffusers import Flux2Transformer2DModel

    config = Flux2Transformer2DModel.load_config(str(folder))
    with init_empty_weights():
        model = Flux2Transformer2DModel.from_config(config)
    missing = load_positional(model, sorted(Path(folder).glob("*.safetensors")), dtype=torch.bfloat16,
                              events=events, part="transformer", device=device)  # fmt: skip
    if missing:
        raise ValueError(f"the transformer files lack {len(missing)} tensors (e.g. {missing[0]})")
    model.to(device)  # non-persistent buffers built at init
    return model.eval()


def klein_gguf_transformer(path: Path, folder: Path, events: Events, device: str = "cuda") -> Any:
    """klein's diffusers transformer (the configuration of the paired model's ``transformer`` ``folder``) from the GGUF
    ``path`` (ADR 0035): each tensor decoded to BF16 straight onto ``device`` (the GPU, or the CPU when it loads
    offloaded) from its blocks in the file, a chunk of whole blocks at a time (``gguf_decode.decode_pieces``), as
    diffusers' FLUX.2 single-file conversion names and cuts it (``gguf_transformer.plan``, against the model's own
    tensors). The file's key/value metadata is never read. Every tensor must be the model's and none missing, as for
    :func:`klein_transformer`."""
    import torch
    from accelerate import init_empty_weights
    from accelerate.utils import set_module_tensor_to_device
    from diffusers import Flux2Transformer2DModel

    from i_am_the_director_now.imagegen import gguf_transformer
    from i_am_the_director_now.inference.gguf_decode import decode_pieces
    from i_am_the_director_now.models.formats import read_gguf_header

    config = Flux2Transformer2DModel.load_config(str(folder))
    with init_empty_weights():
        model = Flux2Transformer2DModel.from_config(config)
    wanted = {name for name, _ in model.named_parameters()} | {
        name for name, _ in model.named_buffers() if not _non_persistent(model, name)}  # fmt: skip
    header = read_gguf_header(Path(path))
    targets = gguf_transformer.plan(header, wanted)
    unknown = sorted(set(targets) - wanted)
    if unknown:
        raise ValueError(f"transformer: the GGUF has a tensor the model does not: {unknown[0]}")
    missing = sorted(wanted - set(targets))
    if missing:
        raise ValueError(f"the GGUF transformer lacks {len(missing)} tensors (e.g. {missing[0]})")
    bf16 = torch.bfloat16
    with Path(path).open("rb") as handle:
        for done, target in enumerate(targets.values(), start=1):
            value = decode_pieces(handle, header, target.pieces, target.shape, dtype=bf16, device=device)
            set_module_tensor_to_device(model, target.name, device, value=value, dtype=bf16)
            del value
            if done % 100 == 0 or done == len(targets):
                events.emit("load", part="transformer", done=done, total=len(targets), **memory())
    model.to(device)  # non-persistent buffers built at init
    return model.eval()


def klein_text_encoder(folder: Path, events: Events, device: str = "cuda") -> Any:
    """klein's text encoder from its ``text_encoder`` folder, positionally filled (see the module) onto
    ``device`` (W51: ``cpu`` when it loads offloaded); its tied output head is tied after."""
    import torch
    from accelerate import init_empty_weights
    from transformers import AutoModelForCausalLM, Qwen3Config

    config = Qwen3Config.from_pretrained(str(folder))  # its model_type checked (check_model_code): Qwen3ForCausalLM
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16)
    missing = load_positional(model, sorted(Path(folder).glob("*.safetensors")), dtype=torch.bfloat16,
                              events=events, part="text_encoder", device=device)  # fmt: skip
    model.tie_weights()  # the output head shares the filled input embedding (tie_word_embeddings)
    still = [name for name, p in model.named_parameters(remove_duplicate=False) if p.is_meta]
    if still:
        raise ValueError(f"the text encoder files lack {len(still)} tensors (e.g. {still[0]}; files lack {missing[:1]})")
    model.to(device)  # non-persistent buffers (rotary) built at init
    return model.eval()


class FileWeights(Mapping[str, Any]):
    """W58: a model's weights by name, each read from its file straight onto ``device`` in ``dtype`` when it is asked
    for: the ``weights_map`` of accelerate's offload hooks (upstream's own keeps them in host RAM, or memory-maps
    files). Positional reads of at most :data:`STREAM_CHUNK_BYTES` at a time (whole rows), so host RAM never holds a
    large tensor (the 0.7 GiB token embedding) whole. ``tied``: a name that is another weight's -> that weight's."""

    def __init__(self, readers: dict[str, Any], tied: dict[str, str], *, dtype: Any, device: Any) -> None:
        self._readers, self._tied, self._dtype, self._device = readers, tied, dtype, device

    def __getitem__(self, name: str) -> Any:
        import torch

        key = self._tied.get(name, name)
        reader = self._readers[key]
        shape = reader.shape(key)
        out = torch.empty(shape, dtype=self._dtype, device=self._device)
        if not shape or out.nbytes <= STREAM_CHUNK_BYTES:
            return out.copy_(reader.get_tensor(key))
        step = max(1, STREAM_CHUNK_BYTES // (out.nbytes // shape[0]))
        for first in range(0, shape[0], step):
            last = min(shape[0], first + step)
            out[first:last].copy_(reader.get_tensor(key, rows=(first, last)))
        return out

    def __iter__(self) -> Iterator[str]:
        return iter([*self._readers, *self._tied])

    def __len__(self) -> int:
        return len(self._readers) + len(self._tied)


def file_weights(model: Any, files: list[Path], *, dtype: Any, device: Any, part: str) -> FileWeights:
    """:class:`FileWeights` of the empty (meta) ``model`` (its tied weights tied) over ``files``; like
    :func:`load_positional` every tensor in the files must belong to the model, and here every weight must be in them
    (or tied to one that is), else ``ValueError``. The model's empty weights become ``dtype`` ones: the hooks give each
    weight its empty one's type."""
    from i_am_the_director_now.inference.ltx_adapter import PositionalSafeOpen

    readers = {key: reader for reader in map(PositionalSafeOpen, files) for key in reader.keys()}
    names: dict[int, list[str]] = {}
    for name, p in model.named_parameters(remove_duplicate=False):
        names.setdefault(id(p), []).append(name)
    unknown = sorted(set(readers) - {name for group in names.values() for name in group})
    if unknown:
        raise ValueError(f"{part}: the file has a tensor the model does not: {unknown[0]}")
    tied: dict[str, str] = {}
    for group in names.values():
        held = next((name for name in group if name in readers), None)
        if held is None:
            raise ValueError(f"{part}: the files lack the weight {group[0]}")
        tied.update({name: held for name in group if name not in readers})
    for p in model.parameters():
        p.data = p.data.to(dtype)
    return FileWeights(readers, tied, dtype=dtype, device=device)


def klein_streamed_text_encoder(folder: Path, device: Any) -> Any:
    """W58: klein's text encoder for a lean offloaded load: built empty (as :func:`klein_text_encoder`), with
    accelerate's offload hooks, as its ``cpu_offload`` attaches them, over :func:`file_weights`: each layer's weights
    are read onto ``device`` when it runs and dropped after it."""
    import torch
    from accelerate import init_empty_weights
    from accelerate.hooks import AlignDevicesHook, add_hook_to_module, attach_align_device_hook
    from transformers import AutoModelForCausalLM, Qwen3Config

    config = Qwen3Config.from_pretrained(str(folder))  # its model_type checked (check_model_code): Qwen3ForCausalLM
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16)
    model.tie_weights()  # the output head shares the input embedding (tie_word_embeddings)
    weights = file_weights(model, sorted(Path(folder).glob("*.safetensors")), dtype=torch.bfloat16, device=device,
                           part="text_encoder")  # fmt: skip
    add_hook_to_module(model, AlignDevicesHook(io_same_device=True), append=True)
    attach_align_device_hook(model, execution_device=device, offload=True, weights_map=weights)
    return model.eval()


def part(model: dict[str, Any], name: str) -> Path:
    """Where the job's model has one part (an overlay's own folder for it)."""
    return part_path(model, name)


def component_classes() -> dict[tuple[str, str], Any]:
    """The classes klein's components load with, by the ``[library, class]`` its ``model_index.json`` names
    (``detect`` ``Family.components``): imported here by name in the code, never by a name a model folder gives."""
    from diffusers import AutoencoderKLFlux2, FlowMatchEulerDiscreteScheduler, Flux2Transformer2DModel
    from transformers import Qwen2Tokenizer, Qwen2TokenizerFast, Qwen3ForCausalLM

    return {("diffusers", "FlowMatchEulerDiscreteScheduler"): FlowMatchEulerDiscreteScheduler,
            ("transformers", "Qwen3ForCausalLM"): Qwen3ForCausalLM,
            ("transformers", "Qwen2TokenizerFast"): Qwen2TokenizerFast,
            ("transformers", "Qwen2Tokenizer"): Qwen2Tokenizer,
            ("diffusers", "Flux2Transformer2DModel"): Flux2Transformer2DModel,
            ("diffusers", "AutoencoderKLFlux2"): AutoencoderKLFlux2}  # fmt: skip


def check_model_code(model: dict[str, Any]) -> None:
    """Refuse (``detect.ImageModelRejected``, words for the user) a job's model whose ``model_index.json`` or text
    encoder names code the app does not load (``detect.check_code``); called before anything of the model is imported
    or loaded."""
    check_code(KLEIN, part(model, "model_index.json"), part(model, "text_encoder"))


def elsewhere(model: dict[str, Any], passed: dict[str, Any], dtype: Any, device: str = "cuda") -> dict[str, Any]:
    """The pipeline components the overlay takes from another folder than the ``model_index.json`` one, each loaded
    from its own folder with the class the app uses for it (:func:`component_classes`; an index naming any other is
    refused first; models in ``dtype`` on ``device``: the GPU, or the CPU for an offloaded load)."""
    index_file = part(model, "model_index.json")
    home = index_file.parent
    index = json.loads(index_file.read_text(encoding="utf-8"))
    words = index_refusal(KLEIN, index)
    if words is not None:
        raise ImageModelRejected(words)
    from diffusers import ModelMixin

    classes = component_classes()
    out: dict[str, Any] = {}
    for name, _ in KLEIN.components:
        if name in passed:
            continue
        where = part(model, name)
        if where == home / name:
            continue
        cls = classes[tuple(index[name])]
        if isinstance(cls, type) and issubclass(cls, ModelMixin):
            out[name] = cls.from_pretrained(str(where), torch_dtype=dtype, use_safetensors=True).to(device)
        else:
            out[name] = cls.from_pretrained(str(where))
    return out


class Flux2Klein:
    """flux2-klein: the whole pipeline on the GPU (see the module); W51 ``offload``: the parts filled into host RAM
    instead and brought to the GPU layer by layer by diffusers' standard sequential CPU offload (W54; a card too small
    for the whole pipeline: the same weights and the same steps); W58 ``lean`` (offloaded only): the text encoder stays
    in its files (see the module)."""

    def __init__(self, job: dict[str, Any], events: Events, *, offload: bool = False, lean: bool = False) -> None:
        model = job["model"]
        check_model_code(model)  # before anything is imported: the folder names only the classes the app uses
        import torch
        from diffusers import Flux2KleinPipeline, Flux2Transformer2DModel

        bf16 = torch.bfloat16
        device = "cpu" if offload else "cuda"
        self._lean = lean
        self._encoded: tuple[str, Any] | None = None  # W58 lean: the last prompt and its embeddings
        events.emit("phase", phase="pipeline", **({"mode": OFFLOAD, "retention": LEAN if lean else FULL} if offload
                                                  else {}), **memory())  # fmt: skip
        extra: dict[str, Any] = {}
        if model["layout"] == "single-file" and sniff(Path(model["path"])) == "gguf":  # ADR 0035: by its header
            extra["transformer"] = klein_gguf_transformer(Path(model["path"]), part(model, "transformer"), events, device)
            events.emit("loaded", part="transformer", **memory())
        elif model["layout"] == "single-file":
            extra["transformer"] = Flux2Transformer2DModel.from_single_file(
                model["path"], config=str(part(model, "transformer").parent), subfolder="transformer", torch_dtype=bf16)
        else:
            extra["transformer"] = klein_transformer(part(model, "transformer"), events, device)
            events.emit("loaded", part="transformer", **memory())
        if lean:
            extra["text_encoder"] = None  # given to the pipeline below, after its parts in host RAM got their hooks
        else:
            extra["text_encoder"] = klein_text_encoder(part(model, "text_encoder"), events, device)
            events.emit("loaded", part="text_encoder", **memory())
        extra.update(elsewhere(model, extra, bf16, device))  # an overlay's parts from their own folders
        placed = {} if offload else {"device_map": "cuda"}
        pipe = Flux2KleinPipeline.from_pretrained(str(part(model, "model_index.json").parent), torch_dtype=bf16,
                                                  use_safetensors=True, **placed, **extra)  # fmt: skip
        self.fused = 0  # the weights the job's LoRAs changed (reported by serve)
        if job.get("loras"):  # fused into the built BF16 transformer (offloaded: summed on the GPU, kept on the CPU)
            self.fused = fuse_loras(pipe.transformer, job["loras"], events, compute="cuda" if offload else None)
        if offload:  # W54: layer by layer (see the module), not whole parts
            pipe.enable_sequential_cpu_offload(device="cuda")
        if lean:
            pipe.register_modules(text_encoder=klein_streamed_text_encoder(part(model, "text_encoder"),
                                                                           torch.device("cuda:0")))  # fmt: skip
        pipe.set_progress_bar_config(disable=True)
        self.pipe = pipe
        events.emit("loaded", part="pipeline", **memory())

    def _prompt(self, words: str) -> dict[str, Any]:
        """The pipeline's prompt: the words, which it encodes itself; lean, their embeddings, made by the pipeline's own
        ``encode_prompt`` and kept until the words change."""
        if not self._lean:
            return {"prompt": words}
        if self._encoded is None or self._encoded[0] != words:
            self._encoded = (words, self.pipe.encode_prompt(words)[0])
        return {"prompt_embeds": self._encoded[1]}

    def render(self, view: dict[str, Any], on_step: Any) -> Any:
        import torch
        from PIL import Image

        generator = torch.Generator("cuda").manual_seed(int(view["seed"]))
        images = [Image.open(p).convert("RGB") for p in view["images"]]
        with torch.inference_mode():  # no picture (Generate from text): the pipeline's text-to-image
            out = self.pipe(image=images or None, **self._prompt(view["prompt"]), height=view["height"],
                            width=view["width"], num_inference_steps=view["steps"],
                            guidance_scale=view.get("guidance") or 1.0, generator=generator,
                            callback_on_step_end=on_step)  # fmt: skip
        return out.images[0]


def runner_for(job: dict[str, Any], events: Events, mode: str, retention: str = FULL) -> Any:
    """The job's runner, offloaded when ``mode`` is :data:`OFFLOAD` (lean when ``retention`` says so)."""
    if mode == OFFLOAD:
        return Flux2Klein(job, events, offload=True, lean=retention == LEAN)
    return Flux2Klein(job, events)


def host_choice(job: dict[str, Any]) -> tuple[str, dict[str, float] | None]:
    """How an offloaded klein loads with the computer's memory now (W58: ``still.offload_retention``, full or lean),
    and the figures when even that needs more host RAM than is available (W51: the floor, klein's weights in RAM, the
    LoRAs' fusing), or None (enough, or not measurable)."""
    now = host_memory.read()
    loras = job.get("loras") or []
    retention = offload_retention(now, loras)
    need = offload_host_need_gib(loras, retention)
    if now is None or now.avail_gib >= need:
        return retention, None
    return retention, {"avail_gib": host_memory.short_reading(now.avail_gib, need), "need_gib": need}


def prepare_view(view: dict[str, Any]) -> dict[str, Any]:
    """The view to render: a view with ``canvas`` gets its one picture built now (an earlier view of the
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


def ran_out(exc: BaseException) -> str | None:
    """Which memory ``exc`` says ran out (``still.CARD`` / ``still.HOST``), or None: it says neither."""
    import torch

    return CARD if isinstance(exc, torch.cuda.OutOfMemoryError) else HOST if host_memory.ran_out(exc) else None


class HostShort(RuntimeError):
    """W51: an offloaded load would take the host's RAM below the floor (the job's plain failure)."""


class CardShort(RuntimeError):
    """ADR 0031: not even an offloaded load fits on the card (the job's plain failure)."""


def render(job_path: Path, events: Events) -> None:
    import torch

    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    started = time.perf_counter()
    cap = job.get("vram_cap_gib")  # W51: the measurement-only VRAM cap (inference/vram_cap.py), as serve has it
    # Generate and Fit hold the whole GPU (the video worker stopped): THE exclusive rule on the device-wide reading,
    # taken before this process's CUDA context exists (ADR 0031).
    card = vram_cap.read_card(cap)
    free_g = None if card is None else card.free_gib
    total = 0.0 if card is None else card.total_gib  # 0: unknown (the plain failure then names no size)
    figures: dict[str, Any] = {"vram_total_gib": None if card is None else total,
                               **({"card_unreadable": True} if card is None else {}),
                               **({} if cap is None else {"card_cap_gib": cap})}  # fmt: skip
    mode = exclusive_mode(free_g)
    if mode is None:
        events.emit("card_short", free_gib=free_g, **figures, **memory())
        raise CardShort(f"{free_g:.2f} GiB free on the card")
    retention = FULL
    extra: dict[str, Any] = {"free_gib_before": None if free_g is None else round(free_g, 2)}
    if mode == OFFLOAD:
        retention, short = host_choice(job)
        extra.update(mode=mode, retention=retention)
        if short is not None:
            events.emit("host_short", **short, **memory())
            raise HostShort(f"host RAM {short['avail_gib']} GiB available, an offloaded load needs "
                            f"{short['need_gib']} GiB")  # fmt: skip
    events.emit("phase", phase="loading", vram_cap_gib=limit_vram(card), **figures, **extra, **memory())
    try:
        _render_job(job, events, started, mode, retention)
    except ImageModelRejected as exc:  # the model names code the app does not load: the job's failure says why
        events.emit("refused", reason=str(exc))
        raise
    except torch.cuda.OutOfMemoryError:  # W48b2: named for the job's plain failure; the traceback goes to the log
        events.emit("out_of_memory", vram_total_gib=total, **memory())
        raise
    except Exception as exc:  # the traceback goes to the log here too
        if ran_out(exc) == HOST:
            events.emit("host_out_of_memory", **memory())
        raise


def _render_job(job: dict[str, Any], events: Events, started: float, mode: str = WHOLE,
                retention: str = FULL) -> None:  # fmt: skip
    import torch

    runner = runner_for(job, events, mode, retention)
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
    """The LoRAs a job's model is fused with: id, file and strength of each."""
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
                # The device-wide reading, before this process's CUDA context exists (ADR 0031), so nothing of its own
                # is counted (a refused child is stopped, so nothing was loaded before either).
                fit = job["fit"]
                cap = fit.get("vram_cap_gib")  # W48b: the measurement-only VRAM cap (inference/vram_cap.py)
                card = vram_cap.read_card(cap)
                if card is None:
                    out["card_unreadable"] = True
                else:
                    out.update(free_gib_before=card.free_gib, total_gib=card.total_gib)
                if cap is not None:
                    out["vram_cap_gib"] = cap
                free_g = None if card is None else card.free_gib
                mode = exclusive_mode(free_g) if fit.get("exclusive") else beside_worker_mode(free_g)
                retention = FULL
                if mode == OFFLOAD:
                    retention, short = host_choice(job)
                    out.update(mode=OFFLOAD, retention=retention)
                    if short is not None:  # its weights stay in host RAM: the floor must survive them
                        out["host_short"] = short
                        mode = None
                if mode is None:
                    out["no_fit"] = True
                    events.emit("phase", phase="no_fit", **out, **memory())
                    protocol.write(RESULT_MARK + json.dumps(out) + "\n")
                    protocol.flush()
                    continue
                out["cap_gib"] = limit_vram(card)
                events.emit("phase", phase="loading", **out, **memory())
                runner = runner_for(job, events, mode, retention)
                fused = lora_set(job)
                load_s = round(time.perf_counter() - started, 1)
            elif lora_set(job) != fused:
                raise ValueError(f"the loaded model is fused with other LoRAs ({[x[0] for x in fused]}) than this job "
                                 f"names ({[x[0] for x in lora_set(job)]}): load it again")  # fmt: skip
            out.update(loras=[x[0] for x in fused], fused_lora_weights=getattr(runner, "fused", None))
            events.emit("phase", phase="rendering", load_s=load_s, **memory())
            seconds = _render_views(runner, job, events)
            torch.cuda.empty_cache()
            after = vram_cap.read_card(job.get("fit", {}).get("vram_cap_gib"))
            idle = {"allocated_gib": round(torch.cuda.memory_allocated() / gib, 2),
                    "reserved_gib": round(torch.cuda.memory_reserved() / gib, 2),
                    "free_gib": None if after is None else round(after.free_gib, 2)}  # device-wide
            out.update(ok=True, load_s=load_s, seconds=next(iter(seconds.values()), None), view_s=seconds, idle=idle,
                       total_s=round(time.perf_counter() - started, 2), peak=memory())  # fmt: skip
            events.emit("done", **{k: v for k, v in out.items() if k != "ok"})
        except Exception as exc:  # noqa: BLE001 - reported; the loop ends (a half-loaded model is not reused)
            short = ran_out(exc)
            out = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:800], **({"ran_out": short} if short else {})}
            if isinstance(exc, ImageModelRejected):  # the model names code the app does not load: the page says why
                out["refused"] = str(exc)[:800]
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
    if len(argv) == 4 and argv[1] == "cutout":  # Generate's actors' photos cut out (imagegen/cutouts.py)
        from i_am_the_director_now.imagegen import cutouts

        cutouts.run(Path(argv[2]), Events(Path(argv[3])))
        return 0
    print("usage: python -I -m i_am_the_director_now.imagegen.driver probe | render <job.json> <events.jsonl> | "
          "cutout <request.json> <events.jsonl> | serve", file=sys.stderr)  # fmt: skip
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
