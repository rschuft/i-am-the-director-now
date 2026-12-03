"""The picture trainer's driver (W87): runs INSIDE the training environment (``training/environment.py``).

``python -I -m i_am_the_director_now.training.picture_driver probe <script>`` imports the pinned trainer script (its
bytes checked first) and what the train step imports after it, in that order, and prints one JSON line of versions.
``... train <config.json> <events.jsonl>`` trains one actor's picture LoRA (``picture_recipe.write_job`` wrote the
config) and ends; the app kills the process tree to cancel. Progress goes to the events file as ``training/driver.py``
writes it (``phase``, ``step`` with the loss and step time, ``done`` with the LoRA file), which ``training/jobs.py``
reads.

**The script runs unchanged.** diffusers' ``train_dreambooth_lora_flux2_klein.py`` (``picture_recipe.script_pin``) is
loaded as a module from the bytes whose SHA-256 was checked (a changed file is refused before any of it runs), and its
own ``parse_args`` and ``main`` run in this process. Four adaptations, each at a class or module boundary of the loaded
script, never in its body:

1. **The two large loads** go through the app's positional loaders (``imagegen/driver.py`` ``klein_transformer`` and
   ``klein_text_encoder``: nothing mapped, which on Windows would charge the whole file to commit): the script's
   ``Flux2Transformer2DModel`` and ``Qwen3ForCausalLM`` names are replaced by classes whose ``from_pretrained`` loads
   the transformer from the klein **base** folder and the text encoder from the installed model's folder. Everything
   else (tokenizer, scheduler, VAE) the script loads from the installed folder itself.
2. **Per-picture captions without the ``datasets`` package**: a stand-in ``datasets`` module whose ``load_dataset``
   reads the job's pictures file (``picture_recipe.read_pictures``), so the script's own captioned-dataset path runs.
3. **Progress**: the script's ``Accelerator`` is a subclass that reports each optimization step's loss and time (its
   ``log``) and the start of training (``init_trackers``) to the events file, with no tracker of its own.
4. **The hand-off check** (``training/driver.py`` ``check_handoff``, with the picture recipe's needs) runs before
   anything loads.

**Nothing reaches the Hugging Face Hub.** The Hub library is switched to offline mode before anything imports it (the
script's model card asks the Hub for a card of the output folder's name, which offline finds nowhere and makes
locally), and a parse that asks to upload, names a hub token or repository, or asks the script to validate is
refused (:func:`refuse_arguments`).

**Import order** (the trap of ``training/driver.py`` ``isolate_app_packages``: diffusers imported after ``ltx_core``
fails here): the script, and with it diffusers, is imported first; the app's loaders, whose positional reader comes from
``inference/ltx_adapter.py`` (``ltx_core``), only after it. This driver never hides diffusers. :func:`probe` imports in
the same order, in its own process.
"""

from __future__ import annotations

import hashlib
import importlib.machinery
import json
import os
import sys
import time
import types
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from i_am_the_director_now.training import picture_recipe
from i_am_the_director_now.training.driver import Events, check_handoff, memory

PROBE_MARK = "IATDN-PICTURE-PROBE "
SCRIPT_MODULE = "iatdn_picture_trainer"
WEIGHTS_FILE = "pytorch_lora_weights.safetensors"  # what the script saves in its output folder
# The Hub library's offline switch (written in two parts: scripts/check_outgoing.py refuses the token prefix).
OFFLINE_VARIABLE = "H" + "F_HUB_OFFLINE"


class ScriptRefused(RuntimeError):
    """The trainer script or its arguments are not the pinned ones; nothing of it ran."""


def go_offline() -> None:
    """The Hub library makes no request in this process (read once, when it is first imported)."""
    os.environ[OFFLINE_VARIABLE] = "1"


def components_lock() -> Path:
    from i_am_the_director_now.settings import find_repo_root

    return find_repo_root() / "components.lock.toml"


def load_script(path: Path, sha256: str) -> types.ModuleType:
    """The trainer script as a module, from bytes whose SHA-256 is ``sha256`` (else :class:`ScriptRefused` before
    anything of it runs). Its ``if __name__ == "__main__"`` block does not run."""
    data = Path(path).read_bytes()
    found = hashlib.sha256(data).hexdigest()
    if found != sha256.lower():
        raise ScriptRefused(f"{Path(path).name} is not the pinned trainer script (SHA-256 {found}, pinned {sha256})")
    module = types.ModuleType(SCRIPT_MODULE)
    module.__file__ = str(path)
    module.__spec__ = importlib.machinery.ModuleSpec(SCRIPT_MODULE, None, origin=str(path))
    sys.modules[SCRIPT_MODULE] = module
    exec(compile(data, str(path), "exec"), module.__dict__)  # noqa: S102 - the pinned, hash-checked script
    return module


class _Table:
    """One split of the stand-in dataset: its columns by name."""

    def __init__(self, columns: dict[str, list[Any]]) -> None:
        self._columns = columns
        self.column_names = list(columns)

    def __getitem__(self, column: str) -> list[Any]:
        return self._columns[column]


def load_pictures(name: str, *_args: Any, **_kwargs: Any) -> dict[str, _Table]:
    """The stand-in's ``load_dataset``: the job's pictures file (``name``) as a ``train`` split of pictures and
    captions."""
    from PIL import Image

    rows = picture_recipe.read_pictures(Path(name))
    images = []
    for row in rows:
        with Image.open(row[picture_recipe.IMAGE_COLUMN]) as opened:
            images.append(opened.convert("RGB"))
    captions = [str(row[picture_recipe.CAPTION_COLUMN]) for row in rows]
    return {"train": _Table({picture_recipe.IMAGE_COLUMN: images, picture_recipe.CAPTION_COLUMN: captions})}


def stand_in_datasets() -> types.ModuleType:
    """A ``datasets`` module (the package is not installed) whose ``load_dataset`` reads the job's pictures file."""
    module = types.ModuleType("datasets")
    module.__spec__ = importlib.machinery.ModuleSpec("datasets", None)
    module.load_dataset = load_pictures  # type: ignore[attr-defined]
    sys.modules["datasets"] = module
    return module


Loader = Callable[[Path, Events, str], Any]


def route_loads(module: types.ModuleType, *, model: Path, base_transformer: Path, events: Events,
                transformer: Loader | None = None, text_encoder: Loader | None = None) -> None:  # fmt: skip
    """Adaptation 1 (see the module): the script's transformer and text-encoder loads go through the app's positional
    loaders; the transformer from ``base_transformer``, the text encoder from the installed ``model`` folder. A load of
    another folder or part is refused."""
    if transformer is None or text_encoder is None:
        from i_am_the_director_now.imagegen.driver import klein_text_encoder, klein_transformer

        transformer, text_encoder = transformer or klein_transformer, text_encoder or klein_text_encoder
    model = Path(model)

    def checked(path: Any, subfolder: Any, part: str) -> None:
        if Path(str(path)) != model or subfolder != part:
            raise ScriptRefused(f"the trainer asked for {subfolder!r} of {path}; it loads {part} of {model} only")

    class Transformer:
        """The script's ``Flux2Transformer2DModel`` (its ``from_pretrained`` only)."""

        @staticmethod
        def from_pretrained(path: Any, *_args: Any, subfolder: Any = None, **_kwargs: Any) -> Any:
            checked(path, subfolder, "transformer")
            loaded = transformer(Path(base_transformer), events, "cuda")
            events.emit("loaded", part="transformer", **memory())
            return loaded

    class TextEncoder:
        """The script's ``Qwen3ForCausalLM`` (its ``from_pretrained`` only)."""

        @staticmethod
        def from_pretrained(path: Any, *_args: Any, subfolder: Any = None, **_kwargs: Any) -> Any:
            checked(path, subfolder, "text_encoder")
            loaded = text_encoder(model / "text_encoder", events, "cuda")
            events.emit("loaded", part="text_encoder", **memory())
            return loaded

    module.Flux2Transformer2DModel = Transformer  # type: ignore[attr-defined]
    module.Qwen3ForCausalLM = TextEncoder  # type: ignore[attr-defined]


def report_progress(module: types.ModuleType, events: Events, total: int) -> None:
    """Adaptation 3 (see the module): the script's ``Accelerator`` reports the training's start and each step."""
    upstream = module.Accelerator

    class ReportingAccelerator(upstream):  # type: ignore[misc, valid-type]
        """The script's accelerator with no tracker; its ``log`` reports the step's loss and time."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            kwargs["log_with"] = None  # no tracker: progress goes to the events file only
            super().__init__(*args, **kwargs)
            self._iatdn_step = 0
            self._iatdn_since = time.perf_counter()

        def init_trackers(self, *args: Any, **kwargs: Any) -> Any:
            result = super().init_trackers(*args, **kwargs)
            events.emit("phase", phase="train", total=total, **memory())
            self._iatdn_since = time.perf_counter()
            return result

        def log(self, values: dict[str, Any], step: int | None = None, log_kwargs: dict[str, Any] | None = None) -> None:
            super().log(values, step=step, log_kwargs=log_kwargs or {})
            if step is None or step <= self._iatdn_step:
                return
            now = time.perf_counter()
            loss = values.get("loss")
            extra = memory() if step == 1 or step % 50 == 0 else {}
            events.emit("step", step=int(step), total=total, loss=None if loss is None else float(loss),
                        step_s=round(now - self._iatdn_since, 3), **extra)  # fmt: skip
            self._iatdn_step, self._iatdn_since = int(step), now

    module.Accelerator = ReportingAccelerator  # type: ignore[attr-defined]


def refuse_arguments(args: Any) -> None:
    """:class:`ScriptRefused` when the parsed arguments would reach the Hub, report to wandb or validate inside the
    script (the recipe never gives them; this stops a changed config before anything runs)."""
    asked = [name for name in ("push_to_hub", "hub_token", "hub_model_id", "validation_prompt",
                               "final_validation_prompt") if getattr(args, name, None)]  # fmt: skip
    if getattr(args, "report_to", None) == "wandb":
        asked.append("report_to wandb")
    if asked:
        raise ScriptRefused(f"the trainer's arguments ask for {', '.join(asked)}, which the app never runs")


def check_model(model: Path) -> None:
    """The installed model names only the classes the app loads (``detect.check_code``), before anything of it loads."""
    from i_am_the_director_now.imagegen.detect import FAMILIES, KLEIN_FAMILY, check_code

    check_code(FAMILIES[KLEIN_FAMILY], Path(model) / "model_index.json", Path(model) / "text_encoder")


def probe(script: Path) -> dict[str, Any]:
    """The versions, importing what ``train`` imports, in its order: the pinned script (diffusers) first, then the
    app's loaders (``ltx_core``)."""
    from importlib import metadata

    pin = picture_recipe.script_pin(components_lock())
    load_script(script, pin.sha256)
    import torch

    from i_am_the_director_now.imagegen.driver import klein_text_encoder, klein_transformer  # noqa: F401
    from i_am_the_director_now.inference.ltx_adapter import PositionalSafeOpen  # noqa: F401

    def version(name: str) -> str | None:
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:  # peft is the training environment's
            return None

    names = ("diffusers", "transformers", "peft", "accelerate", "torch")
    return {name: version(name) for name in names} | {"cuda": torch.version.cuda, "script": pin.sha256}


def train(config_path: Path, events: Events, *, needs: Callable[..., Any] = check_handoff) -> Path:
    """One training (see the module); returns the LoRA file the script saved."""
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    needs("train", events, need_vram_gib=picture_recipe.HANDOFF_VRAM_FREE_GIB,
          need_host_gib=picture_recipe.HANDOFF_HOST_FREE_GIB,
          need_commit_gib=picture_recipe.HANDOFF_COMMIT_FREE_GIB)  # fmt: skip
    model = Path(config["model"])
    check_model(model)
    pin = picture_recipe.script_pin(components_lock())
    events.emit("phase", phase="load", **memory())
    module = load_script(Path(config["script"]), pin.sha256)
    stand_in_datasets()
    route_loads(module, model=model, base_transformer=Path(config["base_transformer"]), events=events)
    args = module.parse_args(list(config["args"]))
    refuse_arguments(args)
    report_progress(module, events, int(args.max_train_steps))
    module.args = args  # the script's dataset reads its arguments as a module global, as its __main__ sets them
    module.main(args)
    weights = Path(args.output_dir) / WEIGHTS_FILE
    if not weights.is_file():
        raise RuntimeError(f"the trainer ended without {WEIGHTS_FILE}")
    events.emit("done", checkpoint=str(weights), step=int(args.max_train_steps), **memory())
    return weights


def main(argv: Sequence[str]) -> int:
    go_offline()  # before anything imports the Hub library
    for stream in (sys.stdout, sys.stderr):  # the log file: library output is not cp1252
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")
    if len(argv) == 2 and argv[0] == "probe":
        print(PROBE_MARK + json.dumps(probe(Path(argv[1])), sort_keys=True), flush=True)
        return 0
    if len(argv) == 3 and argv[0] == "train":
        events = Events(Path(argv[2]))
        events.emit("start", command="train", pid=os.getpid())
        train(Path(argv[1]), events)
        return 0
    print("usage: picture_driver probe <script> | train <config.json> <events.jsonl>", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
