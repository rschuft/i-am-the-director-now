"""The training driver: runs INSIDE the training environment (``training/environment.py``).

``python -I -m i_am_the_director_now.training.driver probe`` imports the trainer and prints one JSON line of versions.
``... preprocess <config.json> <events.jsonl>`` precomputes the stills' latents and caption embeddings (Lightricks'
``scripts/preprocess.py`` flow, in-process); ``... train <config.json> <events.jsonl>`` trains the LoRA
(``LtxvTrainer``; ``... train <config.json> <events.jsonl> <loss_masks.json>`` counts only the
person's tokens in the loss, :func:`use_loss_masks`). Each is its own process, so every model of a phase is gone when
it ends; the app runs them one after the other (``training/jobs.py``) and kills the process tree to cancel. ``... backgrounds
<backgrounds.json> <events.jsonl>`` replaces the photos' backgrounds before the encoding (``training/backgrounds.py``,
BiRefNet on the GPU; it imports nothing of the trainer).

Progress goes to the events file, one JSON object per line (``phase``, ``step`` with the loss and step time,
``done``); the trainer's own console output (Rich) goes to the process's stdout/stderr, i.e. the job's log file.

Windows adaptations, all from the app's own GPU worker (``inference/ltx_adapter.py``): the ``host_bytes`` shim
(ltx-core's pinned host buffers use ``mmap.MAP_PRIVATE``, absent on Windows) and the Gemma-assets shim (safetensors
maps the 24.5 GiB text encoder copy-on-write twice and overruns the commit limit). ``wandb`` is imported by
``ltx_trainer.trainer`` unconditionally and never used (``wandb.enabled: false``): a stub module stands in for it, and
another for ``pillow_heif`` (:func:`stub_pillow_heif`). The picture LoRA has its own driver, ``training/picture_driver.py``.

**Block-wise quantized load** (the one change to the trainer's flow, :func:`load_quantized_transformer`). Upstream
``FlexibleStrategy.build_models`` builds the whole BF16 transformer on the CPU (39.1 GiB of host RAM for the 22B dev
model), casts it, then quantizes it block by block (``ltx_trainer.quantization.quantize_model``: each block to the GPU,
int8-quanto, back to the CPU). On a 61.6 GiB machine that leaves less than the 6 GiB free-RAM floor. Here the same
groups are quantized the same way (the same ``EXCLUDE_PATTERNS``, the same skipped root modules, BF16 first), but
each group's BF16 weights are read from the checkpoint only when it is quantized (positional reads, nothing mapped)
and the quantized group stays on the GPU, where ``accelerator.prepare`` would put it anyway. The shell is
ltx-core's own (``create_shell`` from the checkpoint's config, ``LTXV_MODEL_COMFY_RENAMING_MAP``'s prefix and the
connector exclusion of ``transformer_checkpoint_selection_ops``); every persistent tensor must come from the file.
Host RAM then holds one block (~0.8 GiB) at a time instead of the model.

**Loss masks (:func:`use_loss_masks`).** The trainer's flexible strategy already carries a per-token loss
mask (``ModalityProcessingResult.loss_mask`` -> ``ModelInputs.video_loss_mask`` -> ``compute_modality_loss``, the
masked MSE normalized by the masked fraction); upstream sets it only through conditioning (a masked token is also
given clean, at timestep 0). The ``mask`` background setting wants the opposite of conditioning: every token stays
noised in the input, only the loss ignores the background. So, without touching the trainer's files or config: each
dataset item also carries its loss mask (``PrecomputedDataset.__getitem__`` wrapped: the item's latent file names
its training image, whose grid the job's masks file holds; the grid must equal the latent's height and width), and
``FlexibleStrategy._prepare_training_inputs`` is wrapped to AND that mask into the video loss mask upstream built.
Everything else (noise, timesteps, positions, the loss and its normalization) is upstream's.
"""

from __future__ import annotations

import importlib.machinery
import json
import os
import sys
import time
import types
from pathlib import Path
from typing import Any


PROBE_MARK = "IATDN-TRAINING-PROBE "  # the probe's result line (other output: library noise at exit)
# Packages of the app's .venv the training environment was never resolved with, hidden from the trainer's
# process (see :func:`isolate_app_packages`).
APP_ONLY_PACKAGES = ("diffusers",)


def isolate_app_packages() -> list[str]:
    """Hide the app-only packages of ``.venv`` from this process; returns the names hidden.

    The training environment borrows the app's ``.venv`` (one ``.pth``), and was resolved and probed against it
    without ``diffusers`` (L1b). ``diffusers`` joined ``.venv`` for the reference sheets (L1c), and optimum-quanto
    imports its diffusers models whenever ``find_spec("diffusers")`` finds it; diffusers' import then calls
    ``find_spec("matplotlib")`` on the ``MagicMock`` that ``colour.plotting`` (imported by ``ltx_core.color``) leaves in
    ``sys.modules`` and raises ``ValueError: matplotlib.__spec__ is not set``: the block-wise transformer load failed
    ("Loading the model"). A ``None`` entry in ``sys.modules`` makes ``find_spec`` answer None and ``import`` fail
    with ImportError, so the trainer runs on exactly the package set it was resolved with. Must run first.
    """
    hidden = []
    for name in APP_ONLY_PACKAGES:
        if name not in sys.modules:  # already hidden (None) or imported: nothing to do
            sys.modules[name] = None  # type: ignore[assignment]
            hidden.append(name)
    return hidden


class Events:
    """Append-only JSON-lines progress for the app (flushed per line)."""

    def __init__(self, path: Path | None) -> None:
        self.path = path

    def emit(self, kind: str, **data: Any) -> None:
        line = json.dumps({"t": round(time.time(), 3), "event": kind, **data}, sort_keys=True)
        if self.path is None:
            print(line, flush=True)
            return
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
            fh.flush()


def stub_wandb() -> None:
    """Stand in for ``wandb`` (never installed here): importable, unusable."""
    import accelerate  # noqa: F401  (first: accelerate probes find_spec("wandb") at import)

    if "wandb" in sys.modules:
        return
    module = types.ModuleType("wandb")
    module.__spec__ = importlib.machinery.ModuleSpec("wandb", None)

    def unavailable(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("wandb is not part of the app's training environment (wandb.enabled must stay false)")

    module.init = unavailable  # type: ignore[attr-defined]
    module.Video = module.Image = module.Audio = unavailable  # type: ignore[attr-defined]
    sys.modules["wandb"] = module


def stub_pillow_heif() -> None:
    """Stand in for ``pillow_heif`` (W87: not installed, its Windows wheel bundles LGPL and GPL libraries):
    ``ltx_trainer.preprocessing.media`` imports it and registers its HEIF opener at import; the app's training stills
    are PNG, so no HEIF file is ever opened. Registering does nothing here."""
    if "pillow_heif" in sys.modules:
        return
    module = types.ModuleType("pillow_heif")
    module.__spec__ = importlib.machinery.ModuleSpec("pillow_heif", None)
    module.register_heif_opener = lambda *_args, **_kwargs: None  # type: ignore[attr-defined]
    sys.modules["pillow_heif"] = module


def install_shims() -> list[str]:
    from i_am_the_director_now.inference.ltx_adapter import (
        install_windows_gemma_assets_shim,
        install_windows_host_bytes_shim,
    )

    patched = list(install_windows_host_bytes_shim())
    if install_windows_gemma_assets_shim():
        patched.append("gemma_assets")
    return patched


def probe() -> dict[str, Any]:
    """The versions, importing what the preprocess and train steps import, in their order (the shims,
    whose ``ltx_core`` imports ``colour``, before the trainer and quanto, as in the train step)."""
    from importlib import metadata

    stub_wandb()
    stub_pillow_heif()
    install_shims()
    import torch

    import ltx_trainer.trainer  # noqa: F401
    import ltx_trainer.validation.runner  # noqa: F401
    import optimum.quanto  # noqa: F401
    import peft  # noqa: F401

    return {name: metadata.version(name) for name in ("ltx-trainer", "ltx-core", "peft", "optimum-quanto", "torch")} | {
        "cuda": torch.version.cuda}  # fmt: skip


def load_config(path: Path, mode: str) -> Any:
    from ltx_trainer.config import LtxTrainerConfig

    return LtxTrainerConfig.from_dict(json.loads(Path(path).read_text(encoding="utf-8")), mode=mode)


def memory() -> dict[str, float]:
    """Host and device memory now (GiB), for the events."""
    import ctypes

    class _Status(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]  # fmt: skip

    out: dict[str, float] = {}
    if sys.platform == "win32":
        status = _Status()
        status.dwLength = ctypes.sizeof(_Status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            out["host_avail_gib"] = round(status.ullAvailPhys / 2**30, 2)
            out["commit_avail_gib"] = round(status.ullAvailPageFile / 2**30, 2)
    try:
        import torch

        if torch.cuda.is_available():
            out["vram_peak_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
            out["vram_reserved_gib"] = round(torch.cuda.max_memory_reserved() / 2**30, 2)
    except Exception:  # noqa: BLE001 - telemetry only
        pass
    return out


def use_lean_caption_encoding() -> None:
    """Encode the training captions with only the embeddings processor's feature extractor on the GPU.

    Upstream's caption step (``ltx_trainer.preprocessing.captions``) puts the whole embeddings processor on the GPU
    beside the 12B text encoder, but uses only its feature extractor (2.15 GiB); the video and audio connectors
    (3.75 GiB of the dev checkpoint) are applied at training time. Built on the CPU (1.2 s), only the feature extractor
    moves to the device: the same weights, dtype and device for every computation, 3.75 GiB less VRAM at the step's
    peak (L1b measured 31.3 GiB reserved, which left the desktop less than 1 GiB of a 32 GiB card).
    """
    import ltx_trainer.preprocessing.captions as captions

    upstream = captions.load_embeddings_processor

    def load(checkpoint_path: Any, gemma_model_path: Any, device: Any = "cpu", dtype: Any = None) -> Any:
        processor = upstream(checkpoint_path, gemma_model_path=gemma_model_path, device="cpu", dtype=dtype)
        processor.feature_extractor.to(device)
        return processor

    captions.load_embeddings_processor = load


class HandoffRefused(RuntimeError):
    """What the trainer needs is not free on this machine; the message is user-facing."""


def check_handoff(phase: str, events: Events, *, gpu: Any = None, host: Any = None, commit: Any = None,
                  need_vram_gib: float | None = None, need_host_gib: float | None = None,
                  need_commit_gib: float | None = None) -> dict[str, Any]:  # fmt: skip
    """Before a phase loads anything, and before this process's CUDA context exists: the card's free memory,
    device-wide (``device_memory.read``, ADR 0031: torch's own view leaves other processes out), available host RAM
    and what Windows can still commit (#72) against the recipe's needs (the Owner's rule; ``need_*``: another recipe's,
    the picture trainer's); emits a ``handoff`` event with the numbers, raises :class:`HandoffRefused` when one is short
    or the card cannot be read (unmeasured RAM or commit passes)."""
    from i_am_the_director_now import device_memory
    from i_am_the_director_now.training import recipe
    from i_am_the_director_now.training.handoff import (
        UNREADABLE_CARD, card_short_text, commit_available_gib, commit_short_text, host_available_gib, host_short_text,
    )  # fmt: skip

    vram_need = recipe.HANDOFF_VRAM_FREE_GIB if need_vram_gib is None else need_vram_gib
    host_need = recipe.HANDOFF_HOST_FREE_GIB if need_host_gib is None else need_host_gib
    commit_need = recipe.HANDOFF_COMMIT_FREE_GIB if need_commit_gib is None else need_commit_gib
    card = (gpu or device_memory.read)()
    host_avail = (host or host_available_gib)()
    commit_avail = (commit or commit_available_gib)()
    row = {"phase": phase, "vram_free_gib": None if card is None else card.free_gib,
           "vram_total_gib": None if card is None else card.total_gib,
           "host_avail_gib": host_avail, "commit_avail_gib": commit_avail, "need_vram_gib": vram_need,
           "need_host_gib": host_need, "need_commit_gib": commit_need}  # fmt: skip
    problems = []
    if card is None:
        problems.append(UNREADABLE_CARD)
    elif card.free_gib < vram_need:
        problems.append(card_short_text(card.free_gib, card.total_gib, vram_need))
    if host_avail is not None and host_avail < host_need:
        problems.append(host_short_text(host_avail, host_need))
    if commit_avail is not None and commit_avail < commit_need:
        problems.append(commit_short_text(commit_avail, commit_need))
    row["ok"] = not problems
    if problems:
        row["reason"] = "; ".join(problems)
    events.emit("handoff", **row)
    if problems:
        raise HandoffRefused(row["reason"])
    return row


def preprocess(config_path: Path, events: Events) -> None:
    from accelerate import PartialState
    from ltx_trainer.preprocessing.manifest import assert_preprocess_manifest_can_be_updated, write_preprocess_manifest
    from ltx_trainer.training_strategies import get_training_strategy

    check_handoff("preprocess", events)
    use_lean_caption_encoding()
    config = load_config(config_path, "preprocess")
    strategy = get_training_strategy(config.training_strategy)
    fingerprint = strategy.preprocessing_fingerprint()
    pipeline = strategy.build_preprocessing_pipeline()
    events.emit("phase", phase="preprocess", **memory())
    assert_preprocess_manifest_can_be_updated(fingerprint.artifact_root, fingerprint.fields, overwrite=True)
    pipeline.run(device="cuda", overwrite=True)
    PartialState().wait_for_everyone()
    write_preprocess_manifest(fingerprint.artifact_root, fingerprint.fields)
    events.emit("preprocessed", **memory())


MODEL_PREFIX = "model.diffusion_model."  # LTXV_MODEL_COMFY_RENAMING_MAP
CONNECTOR_PREFIXES = ("video_embeddings_connector.", "audio_embeddings_connector.")
QUANTIZED_MARK = "_iatdn_quantized"


def load_quantized_transformer(checkpoint_path: str | Path, precision: str, device: Any = "cuda",
                               on_group: Any = None) -> Any:  # fmt: skip
    """The transformer, built group by group from ``checkpoint_path`` and quantized on ``device`` (see the module)."""
    import torch
    from ltx_core.loader.checkpoint import CheckpointReader
    from ltx_core.loader.helpers import assign_state_dict
    from ltx_core.loader.shell import create_shell, materialize_nonpersistent_buffers
    from ltx_core.model.transformer.model_configurator import LTXModelConfigurator
    from ltx_trainer.quantization import EXCLUDE_PATTERNS, SKIP_ROOT_MODULES
    from optimum import quanto

    from i_am_the_director_now.inference.ltx_adapter import PositionalSafeOpen

    formats = {"int8-quanto": quanto.qint8, "int4-quanto": quanto.qint4, "fp8-quanto": quanto.qfloat8}
    if precision not in formats:
        raise ValueError(f"block-wise loading supports {sorted(formats)}, not {precision!r}")
    device = torch.device(device)
    path = Path(checkpoint_path)
    with CheckpointReader.open((path,)) as reader:
        metadata = reader.read_checkpoint_metadata()
    connectors = bool(metadata.get("config", {}).get("transformer", {}).get("use_embeddings_connector", False))
    entry = create_shell(LTXModelConfigurator, dict(metadata))
    model = entry.shell
    persistent = set(entry.persistent_metadata)
    source = PositionalSafeOpen(path)
    keys = {k[len(MODEL_PREFIX):]: k for k in source.keys() if k.startswith(MODEL_PREFIX)}
    if connectors:
        keys = {k: v for k, v in keys.items() if not k.startswith(CONNECTOR_PREFIXES)}
    missing, extra = sorted(persistent - set(keys)), sorted(set(keys) - persistent)
    if missing or extra:
        raise ValueError(f"{path.name} does not match the transformer: missing {missing[:5]}, unexpected {extra[:5]}")

    def fill(names: set[str]) -> None:
        assign_state_dict(model, {n: source.get_tensor(keys[n]).to(torch.bfloat16) for n in sorted(names)})

    def quantize(group: torch.nn.Module) -> None:
        group.to(device, dtype=torch.bfloat16)
        quanto.quantize(group, weights=formats[precision], exclude=EXCLUDE_PATTERNS)
        quanto.freeze(group)

    done: set[str] = set()
    blocks = list(model.transformer_blocks)
    for index, block in enumerate(blocks):
        names = {n for n in persistent if n.startswith(f"transformer_blocks.{index}.")}
        fill(names)
        quantize(block)
        done |= names
        if on_group is not None:
            on_group(index + 1, len(blocks))
    rest = persistent - done
    fill(rest)
    for name, child in model.named_children():
        if name == "transformer_blocks":
            continue
        if name in SKIP_ROOT_MODULES:
            child.to(device, dtype=torch.bfloat16)
            continue
        quantize(child)
    model.to(device)
    materialize_nonpersistent_buffers(model, device)
    leftovers = [n for n, v in (*model.named_parameters(), *model.named_buffers()) if v.device.type == "meta"]
    if leftovers:
        raise ValueError(f"transformer tensors left unloaded: {leftovers[:5]}")
    setattr(model, QUANTIZED_MARK, precision)
    return model


def use_blockwise_loading(events: Events) -> None:
    """Route the flexible strategy's transformer load through :func:`load_quantized_transformer`."""
    import ltx_trainer.training_strategies.flexible.strategy as strategy

    upstream_quantize = strategy.quantize_model
    pending: dict[str, Any] = {}

    def load_transformer(checkpoint_path: Any, device: Any = "cpu", dtype: Any = None) -> Any:
        precision = pending.get("precision") or "int8-quanto"

        def progress(done: int, total: int) -> None:
            if done == 1 or done == total or done % 8 == 0:
                events.emit("load", blocks=done, total=total, **memory())

        return load_quantized_transformer(checkpoint_path, precision, "cuda", on_group=progress)

    def quantize_model(model: Any, precision: str, *args: Any, **kwargs: Any) -> Any:
        if getattr(model, QUANTIZED_MARK, None) == precision:
            return model
        return upstream_quantize(model, precision, *args, **kwargs)

    original_build = strategy.FlexibleStrategy.build_models

    def build_models(self: Any) -> Any:
        if self.config.quantization is None:
            raise ValueError("the app's training recipe quantizes the transformer (block-wise loading)")
        pending["precision"] = self.config.quantization
        return original_build(self)

    strategy.load_transformer = load_transformer
    strategy.quantize_model = quantize_model
    strategy.FlexibleStrategy.build_models = build_models


def use_sequential_validation_encoding(events: Events) -> None:
    """Cache the validation prompts' embeddings with the text encoder and the embeddings processor on the GPU one
    after the other, never together: upstream's ``ValidationRunner._cache_prompt_embeddings`` holds the
    12B text encoder and the whole processor (5.9 GiB) at once. Here every prompt's hidden states are encoded and moved
    to the CPU (about 0.4 GB each), the encoder is freed, then the processor turns them into the same embeddings (the
    same modules, dtype and device for every computation). Also reports how long the caching took."""
    import torch
    from ltx_trainer.model_loader import embedding_weight_paths, load_embeddings_processor, load_text_encoder
    from ltx_trainer.validation import runner as runner_mod

    def cache(self: Any, text_encoder_path: Any, load_in_8bit: bool) -> list[Any]:
        prompts = [s.prompt for s in self._config.samples]
        if not prompts:
            return []
        started = time.time()
        device = runner_mod._local_rank_device()
        with torch.no_grad():
            encoder = load_text_encoder(gemma_model_path=text_encoder_path, device=device, dtype=torch.bfloat16,
                                        load_in_8bit=load_in_8bit)  # fmt: skip
            hidden = []
            for text in [self._config.negative_prompt, *prompts]:
                states, mask = encoder.encode([text])[0]
                hidden.append((tuple(h.cpu() for h in states), mask.cpu()))
            del encoder
            torch.cuda.empty_cache()
            processor = load_embeddings_processor(embedding_weight_paths(self._model_path, text_encoder_path),
                                                  gemma_model_path=text_encoder_path, device=device,
                                                  dtype=torch.bfloat16)  # fmt: skip
            outs = [processor.process_hidden_states(tuple(h.to(device) for h in states), mask.to(device))
                    for states, mask in hidden]  # fmt: skip
            del processor
            torch.cuda.empty_cache()
        negative, positives = outs[0], outs[1:]
        cached = [runner_mod.CachedPromptEmbeddings(
            video_context_positive=out.video_encoding.cpu(), audio_context_positive=out.audio_encoding.cpu(),
            video_context_negative=negative.video_encoding.cpu(),
            audio_context_negative=None if negative.audio_encoding is None else negative.audio_encoding.cpu())
            for out in positives]  # fmt: skip
        events.emit("validation_setup", s=round(time.time() - started, 2), prompts=len(prompts), **memory())
        return cached

    runner_mod.ValidationRunner._cache_prompt_embeddings = cache


LOSS_MASK_KEY = "iatdn_loss_mask"  # the batch key of the person's token mask


def read_loss_masks(path: Path) -> dict[str, list[str]]:
    """The job's masks file (``training/backgrounds.py``): training image path without its suffix -> grid rows."""
    from i_am_the_director_now.training.backgrounds import read_masks

    data = read_masks(Path(path))
    return {str(Path(item["media"]).with_suffix("").as_posix()): item["rows"] for item in data["items"]}


def use_loss_masks(masks: dict[str, list[str]], events: Events) -> None:
    """Count only the person's tokens in the video loss (see the module): every dataset item gets its mask, every
    training batch's video loss mask is ANDed with it. Fails (KeyError / ValueError) on an item without a mask or a
    mask that does not fit its latent."""
    import torch
    import ltx_trainer.training_strategies.flexible.strategy as strategy
    from ltx_trainer.datasets import PrecomputedDataset

    from i_am_the_director_now.training.backgrounds import parse_rows

    upstream_item = PrecomputedDataset.__getitem__
    upstream_inputs = strategy.FlexibleStrategy._prepare_training_inputs
    reported: dict[str, Any] = {}

    def getitem(self: Any, index: int) -> Any:
        item = upstream_item(self, index)
        name = str(Path(self.sample_files["video_latents"][index]).with_suffix("").as_posix())
        if name not in masks:
            raise KeyError(f"no loss mask for the training item {name!r}")
        latents = item["video_latents"]["latents"]  # [C, F, H, W]
        frames, height, width = (int(v) for v in latents.shape[1:])
        grid = torch.tensor(parse_rows(masks[name], height, width), dtype=torch.bool)
        item[LOSS_MASK_KEY] = grid.unsqueeze(0).expand(frames, height, width).contiguous()
        return item

    def prepare_inputs(self: Any, batch: dict[str, Any]) -> Any:
        inputs = upstream_inputs(self, batch)
        person = batch[LOSS_MASK_KEY]
        loss_mask = inputs.video_loss_mask
        person = person.reshape(person.shape[0], -1).to(device=loss_mask.device, dtype=torch.bool)
        tokens = person.shape[1]
        if loss_mask.shape[0] != person.shape[0] or loss_mask.shape[1] < tokens:
            raise ValueError(f"a loss mask of {tuple(person.shape)} does not fit the video tokens {tuple(loss_mask.shape)}")
        combined = loss_mask.clone()
        combined[:, -tokens:] &= person  # the target tokens are last (upstream prepends reference tokens)
        inputs.video_loss_mask = combined
        if not reported:
            reported["first"] = True
            events.emit("loss_mask_applied", tokens=int(tokens), loss_tokens=int(combined[:, -tokens:].sum()),
                        upstream_tokens=int(loss_mask[:, -tokens:].sum()))  # fmt: skip
        return inputs

    PrecomputedDataset.__getitem__ = getitem
    strategy.FlexibleStrategy._prepare_training_inputs = prepare_inputs
    fractions = [sum(r.count("1") for r in rows) / sum(len(r) for r in rows) for rows in masks.values()]
    events.emit("loss_masks", items=len(masks), loss_fraction_mean=round(sum(fractions) / len(fractions), 4),
                loss_fraction_min=round(min(fractions), 4))  # fmt: skip


def train(config_path: Path, events: Events, loss_masks: Path | None = None) -> None:
    from ltx_trainer.trainer import LtxvTrainer

    check_handoff("train", events)
    use_blockwise_loading(events)
    use_sequential_validation_encoding(events)
    if loss_masks is not None:
        use_loss_masks(read_loss_masks(loss_masks), events)
    config = load_config(config_path, "train")
    total = config.optimization.steps

    class ReportingTrainer(LtxvTrainer):
        """The trainer, reporting each optimization step's loss and time to the events file."""

        def _build_and_prepare(self) -> None:
            events.emit("phase", phase="load", **memory())
            super()._build_and_prepare()
            events.emit("phase", phase="train", total=total, **memory())

        def _run_validation(self, progress: Any) -> Any:
            """Report each validation sample (the result view's samples and with/without pair)."""
            step = self._global_step
            events.emit("sampling", step=step)
            started = time.time()
            result = super()._run_validation(progress)
            seconds = round(time.time() - started, 2)
            for media in result.media:
                events.emit("sample", step=step, file=str(media.path), media=media.kind, s=seconds, **memory())
            return result

        def _log_step(self, result: Any, step_start_time: float, *, is_optimization_step: bool, progress: Any) -> None:
            super()._log_step(result, step_start_time, is_optimization_step=is_optimization_step, progress=progress)
            if not is_optimization_step:
                return
            loss = result.metrics.get("train/loss")
            value = getattr(loss, "value", loss)
            step = self._global_step
            extra = memory() if step == 1 or step % 50 == 0 else {}
            events.emit("step", step=step, total=total, loss=None if value is None else float(value),
                        step_s=round(time.time() - step_start_time, 3), **extra)  # fmt: skip

    trainer = ReportingTrainer(config)
    saved, stats = trainer.train(disable_progress_bars=True)
    weights = Path(saved) / "weights.safetensors"
    events.emit("done", checkpoint=str(weights), step=total, stats=stats.model_dump(), **memory())


def main(argv: list[str]) -> int:
    for stream in (sys.stdout, sys.stderr):  # the log file: the trainer's Rich output is not cp1252
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")
    if not argv:
        print("usage: driver probe | preprocess <config.json> <events.jsonl> | train <config.json> <events.jsonl> "
              "[<loss_masks.json>] | backgrounds <backgrounds.json> <events.jsonl>", file=sys.stderr)  # fmt: skip
        return 2
    command = argv[0]
    if command == "probe":
        isolate_app_packages()
        print(PROBE_MARK + json.dumps(probe(), sort_keys=True), flush=True)
        return 0
    if command not in ("preprocess", "train", "backgrounds") or len(argv) not in ((3, 4) if command == "train" else (3,)):
        print(f"unknown command {argv!r}", file=sys.stderr)
        return 2
    events = Events(Path(argv[2]))
    hidden = isolate_app_packages()
    if command == "backgrounds":  # the photos' backgrounds (training/backgrounds.py); no trainer import
        from i_am_the_director_now.training.backgrounds import run_request

        events.emit("start", command=command, hidden=hidden, pid=os.getpid())
        run_request(Path(argv[1]), events)
        return 0
    stub_wandb()
    stub_pillow_heif()
    patched = install_shims()
    events.emit("start", command=command, shims=patched, hidden=hidden, pid=os.getpid())
    if command == "preprocess":
        preprocess(Path(argv[1]), events)
    else:
        train(Path(argv[1]), events, Path(argv[3]) if len(argv) == 4 else None)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
