"""The training driver (post-S13 L1b): runs INSIDE the training environment (``training/environment.py``).

``python -I -m i_am_the_director_now.training.driver probe`` imports the trainer and prints one JSON line of versions.
``... preprocess <config.json> <events.jsonl>`` precomputes the stills' latents and caption embeddings (Lightricks'
``scripts/preprocess.py`` flow, in-process); ``... train <config.json> <events.jsonl>`` trains the LoRA
(``LtxvTrainer``). Each is its own process, so every model of a phase is gone when it ends; the app runs them one
after the other (``training/jobs.py``) and kills the process tree to cancel.

Progress goes to the events file, one JSON object per line (``phase``, ``step`` with the loss and step time,
``done``); the trainer's own console output (Rich) goes to the process's stdout/stderr, i.e. the job's log file.

Windows adaptations, all from the app's own GPU worker (``inference/ltx_adapter.py``): the ``host_bytes`` shim
(ltx-core's pinned host buffers use ``mmap.MAP_PRIVATE``, absent on Windows) and the Gemma-assets shim (safetensors
maps the 24.5 GiB text encoder copy-on-write twice and overruns the commit limit). ``wandb`` is imported by
``ltx_trainer.trainer`` unconditionally and never used (``wandb.enabled: false``): a stub module stands in for it.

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
    from importlib import metadata

    stub_wandb()
    import torch

    import ltx_trainer.trainer  # noqa: F401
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
    """Encode the training captions with only the embeddings processor's feature extractor on the GPU (post-S13 C2a).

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


def preprocess(config_path: Path, events: Events) -> None:
    from accelerate import PartialState
    from ltx_trainer.preprocessing.manifest import assert_preprocess_manifest_can_be_updated, write_preprocess_manifest
    from ltx_trainer.training_strategies import get_training_strategy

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


def train(config_path: Path, events: Events) -> None:
    from ltx_trainer.trainer import LtxvTrainer

    use_blockwise_loading(events)
    config = load_config(config_path, "train")
    total = config.optimization.steps

    class ReportingTrainer(LtxvTrainer):
        """The trainer, reporting each optimization step's loss and time to the events file."""

        def _build_and_prepare(self) -> None:
            events.emit("phase", phase="load", **memory())
            super()._build_and_prepare()
            events.emit("phase", phase="train", total=total, **memory())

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
        print("usage: driver probe | preprocess <config.json> <events.jsonl> | train <config.json> <events.jsonl>",
              file=sys.stderr)  # fmt: skip
        return 2
    command = argv[0]
    if command == "probe":
        print(PROBE_MARK + json.dumps(probe(), sort_keys=True), flush=True)
        return 0
    if command not in ("preprocess", "train") or len(argv) != 3:
        print(f"unknown command {argv!r}", file=sys.stderr)
        return 2
    events = Events(Path(argv[2]))
    stub_wandb()
    patched = install_shims()
    events.emit("start", command=command, shims=patched, pid=os.getpid())
    if command == "preprocess":
        preprocess(Path(argv[1]), events)
    else:
        train(Path(argv[1]), events)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
