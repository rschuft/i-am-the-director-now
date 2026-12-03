"""Exporting a trained LoRA into the app-owned trained-LoRA folder; no torch.

* **Id and layout.** (the Owner's decision of 2026-11-25: "leverage the actor name in its own naming"): a
  filesystem-safe slug of the actor's name and a short unique suffix (``wren-3f9a``, :func:`new_lora_id`); LoRAs trained
  before keep their ``<actor id>-<n>`` (renaming would change bundle ids and move the user's files). Which actor a LoRA
  belongs to is read from its header (``iatdn.actor_id``) or sidecar, never from its name (:func:`actor_loras`); a
  renamed actor keeps its LoRA's name. One folder per LoRA in the video model
  it was trained on: ``.local\\models\\overrides\\video\\ltx-2.5\\trained\\`` (the Owner's decision of
  2026-11-25; :attr:`Settings.trained_lora_dir`, ``models.layout.trained_dir``; before L7 ``<state>\\training\\loras\\``,
  no longer written), scanned by the LoRA discovery after the model's LoRA folders, holding ``<id>.safetensors``
  (every value the renderer needs is in the file's own header) and its actor's sidecar and reference
  image (``cast/lora_references.py``, ``models.lora.TRAINED_SIDECAR_FILES``).
* **Metadata.** The trainer writes the factors without metadata; the export rewrites the safetensors header (the
  tensors' bytes are copied unchanged) with ``iatdn.trigger``, ``iatdn.base_model`` ("LTX-2.5 dev"), ``iatdn.kind``
  (``identity``), ``iatdn.actor_id``, ``iatdn.steps``, ``iatdn.recipe`` (JSON), ``iatdn.job_id``, ``iatdn.trainer``,
  ``iatdn.dataset`` (counts and the set's hash), ``iatdn.created`` and ``iatdn.base_video_model`` and
  ``iatdn.family`` (the video model and family it was trained on: the app offers it only for a model of that family).
  The LoRA detection (``models/lora.py``) reads the kind, base model and trigger from exactly these keys.
* **Atomic.** The folder is written under ``trained\\.staging`` and renamed into place (same volume), so the discovery
  never sees a half-written file. A training installs it with ``retire=False`` and moves the actor's earlier LoRAs to
  ``trained\\retired`` (:func:`retire_earlier`) only once the new one passed its checks (#80), so the discovery sees one
  LoRA per actor and a refused LoRA leaves the actor's working one bound and in place.
* **Removal** (post-S13 W23). Deleting an actor deletes its trained LoRAs at once (:func:`delete_loras`): recorded,
  hidden from every listing, removed; one whose files a render or the GPU worker still holds is removed when they are
  let go (at the latest at the next start). Before W23 the deletion was only scheduled for the next start
  (``training\\remove.json``, still honoured).
* **Result.** What a training learned - ``result.json`` (the loss of every step, the samples, the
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
import threading
import time
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from i_am_the_director_now.domain.references import is_lora_id
from i_am_the_director_now.models.layout import PENDING_DELETES
from i_am_the_director_now.safe_paths import contained, inside

LORA_SUFFIX = ".safetensors"
STAGING = "staging"  # <training>\staging: a result being written
RETIRED = "retired"  # <trained>\retired (before: <training>\retired)
TRAINED_STAGING = ".staging"  # <trained>\.staging: a LoRA being written (same volume as its folder)
REMOVALS = "remove.json"
RESULTS = "results"  # <training>\results\<lora id>\
RESULT_FILE = "result.json"
RESULT_SCHEMA = "iatdn-training-result.v1"
_RESULT_NAME = re.compile(r"step-[0-9]{5}\.(mp4|png)")
_MAX_HEADER = 100_000_000


class ExportError(RuntimeError):
    """The trained LoRA cannot be exported; the message is user-facing."""


def lora_id_for(actor_id: str, n: int) -> str:
    """The id older LoRAs have (kept for the LoRAs named so)."""
    return f"{actor_id}-{n}"


_SLUG_MAX = 40


def slug(name: str) -> str:
    """A filesystem-safe, lower-case form of an actor's name (ASCII letters and digits joined by '-'); "actor" when
    nothing is left."""
    import unicodedata

    text = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode("ascii").lower()
    out = re.sub(r"[^a-z0-9]+", "-", text).strip("-")[:_SLUG_MAX].strip("-")
    return out or "actor"


def _suffix() -> str:
    """A new LoRA name's unique suffix (4 hex digits; tests replace it)."""
    import uuid

    return uuid.uuid4().hex[:4]


def new_lora_id(loras_dir: Path, name: str, suffix: Any = None, also: Sequence[Path] = ()) -> str:
    """``<slug of the actor's name>-<4 hex>``, unused among the trained folder's current and retired LoRAs and those of
    the trained folders ``also`` (W87: the video and the picture LoRAs share one id space; ``suffix``: a callable giving
    the suffix; default :func:`_suffix`)."""
    make = suffix or _suffix
    taken: set[str] = set()
    for folder in (p for root in (Path(loras_dir), *map(Path, also)) for p in (root, root / RETIRED)):
        try:
            taken |= {p.name.lower() for p in folder.iterdir()}
        except OSError:
            continue
    base = slug(name)
    for _ in range(1000):
        candidate = f"{base}-{make()}"
        if is_lora_id(candidate) and candidate.lower() not in taken:
            return candidate
    raise ExportError("no free LoRA name")


def lora_folder(loras_dir: Path, lora_id: str) -> Path | None:
    """The folder of the LoRA ``lora_id`` in the trained folder ``loras_dir`` (it may not exist), or None: no folder of
    a LoRA can have that name."""
    if not is_lora_id(lora_id) or lora_id.lower() == RETIRED:
        return None
    return inside(loras_dir, lora_id)


def result_folder(training_dir: Path, lora_id: str) -> Path | None:
    """The folder of the LoRA's training result (it may not exist), or None: no LoRA's folder can have that name."""
    return inside(Path(training_dir) / RESULTS, lora_id) if is_lora_id(lora_id) else None


def header_metadata(path: Path) -> dict[str, str]:
    """A safetensors file's ``__metadata__`` (stdlib; {} when unreadable)."""
    try:
        with open(path, "rb") as src:
            head = src.read(8)
            if len(head) != 8:
                return {}
            (size,) = struct.unpack("<Q", head)
            if size > _MAX_HEADER:
                return {}
            meta = json.loads(src.read(size)).get("__metadata__") or {}
    except (OSError, ValueError, AttributeError):
        return {}
    return {str(k): str(v) for k, v in meta.items()} if isinstance(meta, dict) else {}


def lora_actor_id(folder: Path) -> str | None:
    """The actor a trained LoRA folder belongs to: its header's ``iatdn.actor_id``, else its sidecar's, else (a LoRA
    with an older name) its ``<actor id>-<n>`` name."""
    folder = Path(folder)
    meta = header_metadata(folder / f"{folder.name}{LORA_SUFFIX}")
    if meta.get("iatdn.actor_id"):
        return meta["iatdn.actor_id"]
    try:
        side = json.loads((folder / "actor.json").read_text(encoding="utf-8"))
        actor = (side.get("actor") or {}).get("actor_id") if isinstance(side, dict) else None
        if isinstance(actor, str) and actor:
            return actor
    except (OSError, ValueError, AttributeError):
        pass
    match = re.match(r"^(actor_[0-9a-f]{16})-\d+$", folder.name)
    return match.group(1) if match else None


def actor_loras(loras: Path, actor_id: str) -> list[Path]:
    """The actor's LoRA folders in ``loras`` (a trained folder or its ``retired``), whatever their names."""
    try:
        folders = sorted(p for p in Path(loras).iterdir() if p.is_dir() and not p.name.startswith("."))
    except OSError:
        return []
    return [p for p in folders if p.name != RETIRED and lora_actor_id(p) == actor_id]


def actor_deletion_folders(loras_dir: Path, others: Sequence[Mapping[str, Any]], actor_id: str,
                           lora_id: str | None = None, *,
                           pictures: tuple[Path, str | None] | None = None) -> list[Path]:  # fmt: skip
    """The trained LoRA folders deleting the actor ``actor_id`` deletes (``lora_id``: the LoRA they had; ``others``:
    the cast's other actors, rows with ``actor_id``, ``lora_id`` and ``image_lora_id``), in order, each once.

    Theirs (post-S13 W23): the current and retired LoRAs trained for them (their header or sidecar names them) and the
    trained LoRA they had (a restored actor's LoRA names the actor it was trained for), with that LoRA's own actor's
    retired versions when that actor is gone too. A LoRA another actor of the cast has now is never deleted (it is that
    actor's). Only the trained folder is looked in: the user's own files are never touched.

    ``pictures`` (W87, #27): the picture LoRAs' trained folder and the picture LoRA they had (``image_lora_id``): their
    picture LoRAs go the same way, after the video ones. The actors a LoRA they had was trained for are theirs in both
    folders (a restored actor stands for the actor whose records were cleared)."""
    kinds = [(Path(loras_dir), "lora_id", lora_id)]
    if pictures is not None:
        kinds.append((Path(pictures[0]), "image_lora_id", pictures[1]))
    existing = {str(a["actor_id"]) for a in others} - {actor_id}
    owners = {actor_id}
    had: list[Path | None] = []
    for root, _key, had_id in kinds:
        folder = lora_folder(root, had_id) if had_id else None
        if folder is None or not (folder / f"{folder.name}{LORA_SUFFIX}").is_file():
            had.append(None)
            continue
        had.append(folder)
        owner = lora_actor_id(folder)
        if owner and owner not in existing:
            owners.add(owner)
    out: list[Path] = []
    for (root, key, _had_id), mine in zip(kinds, had, strict=True):
        taken = {str(a[key]).lower() for a in others if a.get(key) and a["actor_id"] != actor_id}
        folders = [] if mine is None else [mine]
        for owner in sorted(owners):
            folders += actor_loras(root, owner) + actor_loras(root / RETIRED, owner)
        out += [f for i, f in enumerate(folders) if f not in folders[:i]
                and not (f.parent == root and f.name.lower() in taken)]  # fmt: skip
    return out


def next_version(loras_dir: Path, actor_id: str) -> int:
    """1 + the highest ``<actor id>-<n>`` among the actor's current and retired LoRAs (``loras_dir``: the trained
    folder)."""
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
                 family: str = "ltx", actor_name: str | None = None) -> dict[str, str]:  # fmt: skip
    extra = {} if actor_name is None else {"iatdn.actor_name": actor_name}
    return {
        **extra,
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


def picture_metadata_for(*, trigger: str, actor_id: str, job_id: str, steps: int, recipe: Mapping[str, Any],
                         trainer: str, dataset: Mapping[str, Any], base_model: str, base_image_model: str,
                         family: str, transformer: tuple[int, int], actor_name: str | None = None) -> dict[str, str]:  # fmt: skip
    """W87: a picture LoRA's header (the image model it was trained for, ``overrides\\image\\<model>\\trained\\``):
    the identity keys of :func:`metadata_for` with ``iatdn.base_image_model`` and ``iatdn.family`` of the image model,
    and the trained transformer's size (``iatdn.transformer_blocks``, ``iatdn.transformer_width``: its config's, as
    ``imagegen/detect.py`` ``transformer_dir_shape`` reads a model folder), so that a model of another size skips it."""
    extra = {} if actor_name is None else {"iatdn.actor_name": actor_name}
    blocks, width = transformer
    return {
        **extra,
        "iatdn.base_image_model": base_image_model,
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
        "iatdn.transformer_blocks": str(int(blocks)),
        "iatdn.transformer_width": str(int(width)),
        "iatdn.created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def install(loras_dir: Path, actor_id: str, lora_id: str, weights: Path, metadata: Mapping[str, str], *,
            retire: bool = True) -> Path:  # fmt: skip
    """Write ``<trained>\\<lora id>\\<lora id>.safetensors`` atomically; retire the actor's earlier LoRAs into
    ``<trained>\\retired`` (``loras_dir``: the trained folder of the model it was trained on), unless not ``retire``
    (a training's export passes ``retire=False`` and retires them only once the new LoRA passed its checks,
    :func:`retire_earlier`).

    Returns the new folder.
    """
    loras = Path(loras_dir)
    staging, retired = loras / TRAINED_STAGING, loras / RETIRED
    final = lora_folder(loras, lora_id)
    if final is None:
        raise ExportError(f"{lora_id!r} cannot name a LoRA's folder")
    for folder in (loras, staging, retired):
        folder.mkdir(parents=True, exist_ok=True)
    if final.exists():
        raise ExportError(f"a trained LoRA {lora_id!r} exists already")
    tmp = staging / lora_id
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    try:
        rewrite_metadata(Path(weights), tmp / f"{lora_id}{LORA_SUFFIX}", metadata)
        if retire:
            retire_earlier(loras, actor_id)
        os.replace(tmp, final)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return final


def retire_earlier(loras_dir: Path, actor_id: str, keep: str | None = None, *, had: str | None = None,
                   taken: Iterable[str] = ()) -> list[str]:  # fmt: skip
    """Move the actor's LoRAs in ``loras_dir`` (by their header or sidecar, whatever their names) and ``had``, the LoRA
    the actor is bound to before the new one (#83: a restored actor's LoRA names the actor it was first trained for, so
    its header does not find it), into ``<trained>\\retired``; returns their names. Never ``keep`` (the new one), nor a
    LoRA another actor is bound to now (``taken``: their LoRA ids; it is that actor's). Only the trained folder is
    looked in: the user's own files are never moved."""
    loras = Path(loras_dir)
    retired = loras / RETIRED
    retired.mkdir(parents=True, exist_ok=True)
    skip = {str(x).lower() for x in (*taken, keep) if x}
    folders = actor_loras(loras, actor_id)
    mine = lora_folder(loras, had) if had else None
    if mine is not None and (mine / f"{mine.name}{LORA_SUFFIX}").is_file() and mine not in folders:
        folders.append(mine)
    moved = []
    for older in folders:
        if older.name.lower() in skip:
            continue
        target = retired / older.name
        shutil.rmtree(target, ignore_errors=True)
        os.replace(older, target)
        moved.append(older.name)
    return moved


def earlier_loras(loras: Path, actor_id: str) -> list[Path]:
    pattern = re.compile(rf"^{re.escape(actor_id)}-\d+$")
    try:
        return sorted(p for p in Path(loras).iterdir() if p.is_dir() and pattern.match(p.name))
    except OSError:
        return []


def withdraw(loras_dir: Path, training_dir: Path, lora_id: str) -> None:
    """Remove an installed LoRA that failed its checks (the export is undone), and its result."""
    for folder in (lora_folder(loras_dir, lora_id), result_folder(training_dir, lora_id)):
        if folder is not None:
            shutil.rmtree(folder, ignore_errors=True)


def install_result(training_dir: Path, lora_id: str, result: Mapping[str, Any], files: list[tuple[Path, str]]) -> Path:
    """Write ``<training>\\results\\<lora id>\\`` (``result.json`` + the sample files, copied under ``files``' names)
    atomically; an earlier result of the same id is replaced. Returns the folder."""
    training_dir = Path(training_dir)
    results, staging = training_dir / RESULTS, training_dir / STAGING
    final = result_folder(training_dir, lora_id)
    if final is None:
        raise ExportError(f"{lora_id!r} cannot name a result's folder")
    for folder in (results, staging):
        folder.mkdir(parents=True, exist_ok=True)
    for _source, name in files:
        if not _RESULT_NAME.fullmatch(name):
            raise ExportError(f"unexpected result file name {name!r}")
    tmp = staging / f"{lora_id}.result"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    try:
        for source, name in files:
            shutil.copyfile(source, tmp / name)
        (tmp / RESULT_FILE).write_text(json.dumps(dict(result), indent=1) + "\n", encoding="utf-8")
        shutil.rmtree(final, ignore_errors=True)
        os.replace(tmp, final)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return final


def read_result(training_dir: Path, lora_id: str) -> dict[str, Any] | None:
    """A LoRA's training result (``result.json``), or None when it has none (or it is unreadable)."""
    folder = result_folder(training_dir, lora_id)
    if folder is None:
        return None
    try:
        data = json.loads((folder / RESULT_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) and data.get("schema") == RESULT_SCHEMA else None


def result_file(training_dir: Path, lora_id: str, name: str) -> Path | None:
    """A file of a LoRA's result that its ``result.json`` names (a sample), or None (the result view's file route)."""
    folder = result_folder(training_dir, lora_id)
    path = None if folder is None or not _RESULT_NAME.fullmatch(name) else inside(folder, name)
    if path is None:
        return None
    result = read_result(training_dir, lora_id)
    if result is None or name not in {s.get("file") for s in result.get("samples") or ()}:
        return None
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
    """At startup: delete what is still to be deleted (:func:`finish_deletes`; before W23 an actor's deletion only
    scheduled its current and retired LoRAs, ``remove.json``: those are recorded as pending deletes first, so a folder
    still in use stays recorded and hidden instead of coming back as a LoRA without an actor) and their results;
    returns the removed folder names."""
    training_dir = Path(training_dir)
    actors = scheduled(training_dir)
    if actors:
        folders = [path for actor_id in actors for folder in (Path(loras_dir), Path(loras_dir) / RETIRED)
                   for path in actor_loras(folder, actor_id)]  # by header or sidecar, whatever the name  # fmt: skip
        _add_pending(Path(loras_dir), folders)
        for actor_id in actors:
            for path in earlier_loras(training_dir / RESULTS, actor_id):  # an old-named result whose LoRA is gone
                shutil.rmtree(path, ignore_errors=True)
        (training_dir / REMOVALS).unlink(missing_ok=True)
    removed, _ = finish_deletes(loras_dir, training_dir)
    shutil.rmtree(training_dir / STAGING, ignore_errors=True)
    return removed


# --- deleting trained LoRAs (post-S13 W23) ----------------------------------------------------------------------
#
# The Owner: "It's good to be able to restore if the lora gets disconnected from the rest of the data by manual
# cleanup, but removal by asking for deletion should work." A deletion is recorded first (``<trained>\.staging\
# pending-delete.json``, ``models.layout.pending_deletes``: every listing of the trained folder - the model selection,
# the Cast's LoRAs without an actor, Storage - skips a recorded folder, so it is hidden at once and never a Restore
# candidate), then each folder is renamed into ``.staging`` and removed with its result. A folder whose files are in use
# (a render or a GPU worker still has it open: Windows refuses the rename) stays recorded and in place;
# :func:`finish_deletes` tries again (the app's minute timer, and every start before the models are selected) until it
# is gone.

_DELETES_LOCK = threading.Lock()
_DELETING = ".deleting-"


def _pending_file(loras: Path) -> Path:
    return Path(loras) / TRAINED_STAGING / PENDING_DELETES


def _read_pending(loras: Path) -> list[str]:
    try:
        data = json.loads(_pending_file(loras).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    entries = data.get("pending") if isinstance(data, dict) else None
    return [e for e in entries or () if isinstance(e, str) and _pending_folder(loras, e) is not None]


def _pending_folder(loras: Path, entry: str) -> Path | None:
    """The folder a recorded deletion removes, or None unless it is one the app records: a LoRA's folder in ``loras``
    or its ``retired``, or one already moved to ``.staging``."""
    *place, name = entry.split("/")
    if not place:
        known = name.lower() not in (RETIRED, TRAINED_STAGING)
    else:
        known = place == [RETIRED] or place == [TRAINED_STAGING] and name.find(_DELETING) > 0
    if not name or not known:
        return None
    folder = Path(os.path.abspath(Path(loras).joinpath(*place)))
    path = contained(folder, folder / name)
    return path if path is not None and (path.parent, path.name) == (folder, name) else None


def _write_pending(loras: Path, entries: list[str]) -> None:
    path = _pending_file(loras)
    if not entries:
        path.unlink(missing_ok=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps({"pending": sorted(set(entries))}, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _add_pending(loras: Path, folders: list[Path]) -> None:
    loras = Path(loras)
    with _DELETES_LOCK:
        entries = _read_pending(loras)
        for folder in folders:
            rel = Path(folder).relative_to(loras).as_posix()
            if rel not in entries:
                entries.append(rel)
        _write_pending(loras, entries)


def pending_deletes(loras_dir: Path) -> list[str]:
    """The recorded deletions not finished yet (folders relative to the trained folder ``loras_dir``)."""
    return _read_pending(Path(loras_dir))


def delete_loras(loras_dir: Path, training_dir: Path, folders: list[Path]) -> tuple[list[str], list[str]]:
    """Delete these trained LoRA folders (of ``loras_dir`` or its ``retired``) and their results now; one whose files
    are in use is hidden and deleted when they are let go (see above). Returns ``(removed, pending)`` folder names."""
    if folders:
        _add_pending(Path(loras_dir), [Path(f) for f in folders])
    return finish_deletes(loras_dir, training_dir)


def finish_deletes(loras_dir: Path, training_dir: Path) -> tuple[list[str], list[str]]:
    """Try every recorded deletion again: ``(removed, pending)`` folder names (a LoRA's results go with it)."""
    loras = Path(loras_dir)
    removed: list[str] = []
    left: list[str] = []
    with _DELETES_LOCK:
        entries = _read_pending(loras)
        if not entries:
            return [], []
        for rel in entries:
            path = _pending_folder(loras, rel)
            if path is None:
                continue
            name = path.name.split(_DELETING)[0]
            result = result_folder(training_dir, name)
            if path.exists() and path.parent.name != TRAINED_STAGING:
                moved = loras / TRAINED_STAGING / f"{name}{_DELETING}{os.urandom(4).hex()}"
                moved.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.rename(path, moved)
                except FileNotFoundError:
                    moved = path
                except OSError:  # in use (WinError 5 / 32): hidden, tried again later
                    left.append(rel)
                    continue
                path, rel = moved, moved.relative_to(loras).as_posix()
            if path.exists():
                shutil.rmtree(path, ignore_errors=True)
            if path.exists() or result is not None and result.exists() and not _removed(result):
                left.append(rel)
                continue
            removed.append(name)
        _write_pending(loras, left)
    return removed, [Path(e).name.split(_DELETING)[0] for e in left]


def _removed(path: Path) -> bool:
    shutil.rmtree(path, ignore_errors=True)
    return not path.exists()
