"""Exporting a trained LoRA into the app-owned trained-LoRA folder (post-S13 L1b); stdlib only, no torch.

* **Id and layout.** ``<actor id>-<n>`` (``n`` counts the actor's trainings), one folder per LoRA in the video model
  it was trained on: ``.local\\models\\overrides\\video\\ltx-2.5\\trained\\`` (post-S13 L7, the Owner's decision of
  2026-11-25; :attr:`Settings.trained_lora_dir`, ``models.layout.trained_dir``; before L7 ``<state>\\training\\loras\\``,
  no longer written), scanned by the LoRA discovery after the model's LoRA folders, holding ``<id>.safetensors`` only:
  every value the app needs is in the file's own header.
* **Metadata.** The trainer writes the factors without metadata; the export rewrites the safetensors header (the
  tensors' bytes are copied unchanged) with ``iatdn.trigger``, ``iatdn.base_model`` ("LTX-2.5 dev"), ``iatdn.kind``
  (``identity``), ``iatdn.actor_id``, ``iatdn.steps``, ``iatdn.recipe`` (JSON), ``iatdn.job_id``, ``iatdn.trainer``,
  ``iatdn.dataset`` (counts and the set's hash), ``iatdn.created`` and (post-S13 L7) ``iatdn.base_video_model`` and
  ``iatdn.family`` (the video model and family it was trained on: the app offers it only for a model of that family).
  The LoRA detection (``models/lora.py``) reads the kind, base model and trigger from exactly these keys.
* **Atomic.** The folder is written under ``trained\\.staging`` and renamed into place (same volume); a previous LoRA
  of the same actor is moved to ``trained\\retired`` in the same step, so the discovery sees one LoRA per actor and
  never a half-written file.
* **Removal.** Deleting an actor schedules its trained LoRAs for removal (``training\\remove.json``); they are removed
  at the next app start, before the models are selected: the running launch may still have one fused, and its GPU
  worker re-selects the same files whenever it restarts.
* **Result (post-S13 C2a).** What a training learned - ``result.json`` (the loss of every step, the samples, the
  with/without pair, the time the samples added) and the sample clips ``step-NNNNN.mp4`` - lives in
  ``<state>\\training\\results\\<lora id>\\`` (a LoRA folder holds exactly one ``.safetensors``, the discovery's
  contract), written atomically (staged, renamed) after the LoRA passed its checks, and removed whenever its LoRA is
  (a withdrawn export, an actor's LoRAs purged at the next start).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import struct
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

LORA_SUFFIX = ".safetensors"
STAGING = "staging"  # <training>\staging: a result being written
RETIRED = "retired"  # <trained>\retired (post-S13 L7; before: <training>\retired)
TRAINED_STAGING = ".staging"  # <trained>\.staging: a LoRA being written (same volume as its folder)
REMOVALS = "remove.json"
RESULTS = "results"  # post-S13 C2a: <training>\results\<lora id>\
RESULT_FILE = "result.json"
RESULT_SCHEMA = "iatdn-training-result.v1"
_RESULT_NAME = re.compile(r"^step-\d{5}\.(mp4|png)$")
_MAX_HEADER = 100_000_000


class ExportError(RuntimeError):
    """The trained LoRA cannot be exported; the message is user-facing."""


def lora_id_for(actor_id: str, n: int) -> str:
    return f"{actor_id}-{n}"


def next_version(loras_dir: Path, actor_id: str) -> int:
    """1 + the highest ``<actor id>-<n>`` among the actor's current and retired LoRAs (``loras_dir``: the trained
    folder, post-S13 L7)."""
    pattern = re.compile(rf"^{re.escape(actor_id)}-(\d+)$")
    best = 0
    for folder in (Path(loras_dir), Path(loras_dir) / RETIRED):
        try:
            names = [p.name for p in folder.iterdir()]
        except OSError:
            continue
        for name in names:
            match = pattern.match(name)
            if match:
                best = max(best, int(match.group(1)))
    return best + 1


def rewrite_metadata(source: Path, dest: Path, metadata: Mapping[str, str]) -> None:
    """Copy a safetensors file adding ``metadata`` to its header (tensor bytes unchanged)."""
    with open(source, "rb") as src:
        head = src.read(8)
        if len(head) != 8:
            raise ExportError(f"{source.name} is not a safetensors file")
        (size,) = struct.unpack("<Q", head)
        if size > _MAX_HEADER:
            raise ExportError(f"{source.name} has an implausible header")
        header = json.loads(src.read(size))
        meta = {str(k): str(v) for k, v in (header.get("__metadata__") or {}).items()}
        meta.update({str(k): str(v) for k, v in metadata.items()})
        header["__metadata__"] = meta
        raw = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        raw += b" " * ((8 - len(raw) % 8) % 8)
        with open(dest, "wb") as out:
            out.write(struct.pack("<Q", len(raw)))
            out.write(raw)
            shutil.copyfileobj(src, out, 16 << 20)
            out.flush()
            os.fsync(out.fileno())


def metadata_for(*, trigger: str, actor_id: str, job_id: str, steps: int, recipe: Mapping[str, Any], trainer: str,
                 dataset: Mapping[str, Any], base_model: str, base_video_model: str = "ltx-2.5",
                 family: str = "ltx") -> dict[str, str]:  # fmt: skip
    return {
        "iatdn.base_video_model": base_video_model,
        "iatdn.family": family,
        "iatdn.kind": "identity",
        "iatdn.trigger": trigger,
        "iatdn.base_model": base_model,
        "iatdn.actor_id": actor_id,
        "iatdn.job_id": job_id,
        "iatdn.steps": str(int(steps)),
        "iatdn.recipe": json.dumps(dict(recipe), sort_keys=True, separators=(",", ":")),
        "iatdn.trainer": trainer,
        "iatdn.dataset": json.dumps(dict(dataset), sort_keys=True, separators=(",", ":")),
        "iatdn.created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def install(loras_dir: Path, actor_id: str, lora_id: str, weights: Path, metadata: Mapping[str, str]) -> Path:
    """Write ``<trained>\\<lora id>\\<lora id>.safetensors`` atomically; retire the actor's earlier LoRAs into
    ``<trained>\\retired`` (``loras_dir``: the trained folder of the model it was trained on, post-S13 L7).

    Returns the new folder.
    """
    loras = Path(loras_dir)
    staging, retired = loras / TRAINED_STAGING, loras / RETIRED
    for folder in (loras, staging, retired):
        folder.mkdir(parents=True, exist_ok=True)
    final = loras / lora_id
    if final.exists():
        raise ExportError(f"a trained LoRA {lora_id!r} exists already")
    tmp = staging / lora_id
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    try:
        rewrite_metadata(Path(weights), tmp / f"{lora_id}{LORA_SUFFIX}", metadata)
        for older in earlier_loras(loras, actor_id):
            target = retired / older.name
            shutil.rmtree(target, ignore_errors=True)
            os.replace(older, target)
        os.replace(tmp, final)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return final


def earlier_loras(loras: Path, actor_id: str) -> list[Path]:
    pattern = re.compile(rf"^{re.escape(actor_id)}-\d+$")
    try:
        return sorted(p for p in Path(loras).iterdir() if p.is_dir() and pattern.match(p.name))
    except OSError:
        return []


def withdraw(loras_dir: Path, training_dir: Path, lora_id: str) -> None:
    """Remove an installed LoRA that failed its checks (the export is undone), and its result."""
    shutil.rmtree(Path(loras_dir) / lora_id, ignore_errors=True)
    shutil.rmtree(Path(training_dir) / RESULTS / lora_id, ignore_errors=True)


def install_result(training_dir: Path, lora_id: str, result: Mapping[str, Any], files: list[tuple[Path, str]]) -> Path:
    """Write ``<training>\\results\\<lora id>\\`` (``result.json`` + the sample files, copied under ``files``' names)
    atomically; an earlier result of the same id is replaced. Returns the folder."""
    training_dir = Path(training_dir)
    results, staging = training_dir / RESULTS, training_dir / STAGING
    for folder in (results, staging):
        folder.mkdir(parents=True, exist_ok=True)
    for _source, name in files:
        if not _RESULT_NAME.match(name):
            raise ExportError(f"unexpected result file name {name!r}")
    tmp = staging / f"{lora_id}.result"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    try:
        for source, name in files:
            shutil.copyfile(source, tmp / name)
        (tmp / RESULT_FILE).write_text(json.dumps(dict(result), indent=1) + "\n", encoding="utf-8")
        final = results / lora_id
        shutil.rmtree(final, ignore_errors=True)
        os.replace(tmp, final)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return final


def read_result(training_dir: Path, lora_id: str) -> dict[str, Any] | None:
    """A LoRA's training result (``result.json``), or None when it has none (or it is unreadable)."""
    try:
        data = json.loads((Path(training_dir) / RESULTS / lora_id / RESULT_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) and data.get("schema") == RESULT_SCHEMA else None


def result_file(training_dir: Path, lora_id: str, name: str) -> Path | None:
    """A file of a LoRA's result that its ``result.json`` names (a sample), or None (the result view's file route)."""
    result = read_result(training_dir, lora_id)
    if result is None or not _RESULT_NAME.match(name):
        return None
    if name not in {s.get("file") for s in result.get("samples") or ()}:
        return None
    path = Path(training_dir) / RESULTS / lora_id / name
    return path if path.is_file() else None


def schedule_removal(training_dir: Path, actor_id: str) -> None:
    """Remove the actor's trained LoRAs at the next app start (see the module)."""
    path = Path(training_dir) / REMOVALS
    pending = set(scheduled(training_dir))
    pending.add(actor_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(sorted(pending)) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def scheduled(training_dir: Path) -> list[str]:
    try:
        data = json.loads((Path(training_dir) / REMOVALS).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [str(x) for x in data if isinstance(x, str)] if isinstance(data, list) else []


def purge_scheduled(training_dir: Path, loras_dir: Path) -> list[str]:
    """At startup: remove the scheduled actors' current and retired LoRAs (in ``loras_dir``, the trained folder, post-S13
    L7) and their results; returns the removed folder names."""
    training_dir = Path(training_dir)
    removed = []
    for actor_id in scheduled(training_dir):
        for folder in (Path(loras_dir), Path(loras_dir) / RETIRED, training_dir / RESULTS):
            for path in earlier_loras(folder, actor_id):
                shutil.rmtree(path, ignore_errors=True)
                if folder.name != RESULTS:
                    removed.append(path.name)
    (training_dir / REMOVALS).unlink(missing_ok=True)
    shutil.rmtree(training_dir / STAGING, ignore_errors=True)
    return removed
