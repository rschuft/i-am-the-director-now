"""Settings > Storage (W7): every kind of file the app writes, its size and count, and the cleanups the Owner can run.

Sizes are measured on demand (when the Storage tab asks), never in the scene's hot path: one walk of each folder
(``os.scandir``, links and junctions are never followed). Every category says what it is for in plain words.

**Categories** (:func:`measure`), from :class:`Places` (the state folders of ``Settings`` and the scene media root):

* ``scenes``: the scenes' videos, images and end stills (the media folder without its exports, previews and caches);
  counted in scenes. Removed with the scenes (Delete all scenes, or each scene's own Delete).
* ``exports``: the exported scene videos; counted in files. Removed with their scene.
* ``cast``: the actors' photos, crops and reference sheets; counted in actors. Removed with the actor.
* ``training-leftovers``: training job folders (the photos copied for the training, the prepared images, the trainer's
  settings and progress); counted in jobs. Cleanup :data:`TRAINING_LEFTOVERS`.
* ``retired-loras``: earlier LoRA versions a newer training of the same actor replaced; counted in versions. Cleanup
  :data:`RETIRED_LORAS`.
* ``trained-loras``: the actors' current LoRAs (with their reference images); counted in LoRAs. Never offered for
  removal (deleting an actor removes theirs).
* ``training-results``: each LoRA's samples and loss curve, shown in the Cast; counted in LoRAs. A retired version's
  goes with it.
* ``lora-references``: the reference images saved for LoRAs the app did not train; counted in LoRAs.
* ``previews``: starting images made by Fit or Generate and not used for a scene. Cleanup :data:`PREVIEWS_CACHES`.
* ``caches``: reference sheets composed for identity hold (Ingredients) and half-written stream files; counted in
  files. Cleanup :data:`PREVIEWS_CACHES` (the reference sheets; stream files are removed at every start).
* ``logs``: the app's and its helpers' log files; counted in files.
* ``database``: the scene history, the cast and the settings (SQLite); counted in files.

**Cleanups** (:func:`plan` lists what goes and the space it frees; :func:`run` plans again and removes exactly that).
Never removed: an actor's current trained LoRA, a LoRA an actor is bound to, anything a running training or
starting-image job uses, the reference-sheet cache while a render runs, and anything a scene references (none of the
cleaned folders is referenced by a scene: a scene keeps its own copies of what it started from). A folder whose
ownership is unclear is never touched: a training job folder whose name is not the app's, and a retired LoRA that this
app's training did not make (no training job of this install in its header) are listed as kept, with the reason.
"Train again" needs nothing from earlier jobs (it copies the actor's current photos again); a job whose LoRA still
exists keeps its prepared images, which the Cast shows as the images that LoRA was trained on.
"""

from __future__ import annotations

import os
import shutil
import stat
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from i_am_the_director_now.imagegen.start_jobs import ROOT_DIR as PREVIEWS_DIR
from i_am_the_director_now.media.export import EXPORT_DIR
from i_am_the_director_now.media.reference_sheet import SHEETS_DIR
from i_am_the_director_now.media.stream import REMUX_DIR
from i_am_the_director_now.models import layout
from i_am_the_director_now.training import backgrounds, export

TRAINING_LEFTOVERS, RETIRED_LORAS, PREVIEWS_CACHES = "training-leftovers", "retired-loras", "previews-caches"
ACTIONS = (TRAINING_LEFTOVERS, RETIRED_LORAS, PREVIEWS_CACHES)
TITLES = {
    TRAINING_LEFTOVERS: "Remove finished trainings' leftovers",
    RETIRED_LORAS: "Remove retired LoRA versions",
    PREVIEWS_CACHES: "Clear previews and caches",
}
KEPT_PREPARED = (backgrounds.PREPARED_FILE, backgrounds.PREPARED_DIR)  # shown with the LoRA that job made
FINISHED = ("done", "failed", "cancelled")  # persistence.training.TERMINAL
NOT_OURS = "not made by this app: left as it is"


@dataclass(frozen=True)
class Places:
    """Where the app writes (one install: the state folders of ``Settings`` and the scene media root)."""

    media: Path
    cast: Path
    training: Path
    trained: Path  # the training base model's trained\ folder (models.layout.trained_dir)
    logs: Path
    data: Path

    @property
    def exports(self) -> Path:
        return self.media / EXPORT_DIR

    @property
    def previews(self) -> Path:
        return self.media / PREVIEWS_DIR

    @property
    def sheets(self) -> Path:
        return self.media / SHEETS_DIR

    @property
    def remux(self) -> Path:
        return self.media / REMUX_DIR

    @property
    def jobs(self) -> Path:
        return self.training / "jobs"

    @property
    def results(self) -> Path:
        return self.training / export.RESULTS

    @property
    def lora_references(self) -> Path:
        from i_am_the_director_now.cast.lora_references import OTHER_DIR

        return self.training / OTHER_DIR

    @property
    def retired(self) -> Path:
        return self.trained / export.RETIRED

    @classmethod
    def of(cls, settings: Any, media_root: Path) -> Places:
        return cls(Path(media_root), Path(settings.cast_dir), Path(settings.training_dir),
                   Path(settings.trained_lora_dir), Path(settings.logs_dir), Path(settings.data_dir))  # fmt: skip


# --- sizes ----------------------------------------------------------------------------------------------------


def _link(entry: os.DirEntry[str]) -> bool:
    """A symlink or a junction (a reparse point): never followed (its target is not ours to count or remove)."""
    if entry.is_symlink():
        return True
    try:
        attrs = getattr(entry.stat(follow_symlinks=False), "st_file_attributes", 0)
    except OSError:
        return True
    return bool(attrs & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))


def walk(path: Path, skip: Iterable[str] = ()) -> tuple[int, int]:
    """(bytes, files) under ``path`` (a file: its own size); top-level names in ``skip`` left out; (0, 0) when absent."""
    path = Path(path)
    try:
        if path.is_file():
            return path.stat().st_size, 1
    except OSError:
        return 0, 0
    skipped = set(skip)
    total = files = 0
    stack = [(path, True)]
    while stack:
        folder, top = stack.pop()
        try:
            entries = list(os.scandir(folder))
        except OSError:
            continue
        for entry in entries:
            if top and entry.name in skipped or _link(entry):
                continue
            try:
                if entry.is_dir(follow_symlinks=False):
                    stack.append((Path(entry.path), False))
                elif entry.is_file(follow_symlinks=False):
                    total += entry.stat(follow_symlinks=False).st_size
                    files += 1
            except OSError:
                continue
    return total, files


def _dirs(path: Path, skip: Iterable[str] = ()) -> list[Path]:
    skipped = set(skip)
    try:
        return sorted(Path(e.path) for e in os.scandir(path)
                      if e.name not in skipped and not _link(e) and e.is_dir(follow_symlinks=False))  # fmt: skip
    except OSError:
        return []


def _category(id_: str, label: str, purpose: str, size: tuple[int, int], count: int, unit: str,
              action: str | None = None, note: str | None = None) -> dict[str, Any]:  # fmt: skip
    return {"id": id_, "label": label, "purpose": purpose, "bytes": size[0], "files": size[1], "count": count,
            "unit": unit, "action": action, "note": note}  # fmt: skip


def _sum(*sizes: tuple[int, int]) -> tuple[int, int]:
    return sum(s[0] for s in sizes), sum(s[1] for s in sizes)


def measure(places: Places, *, scenes: int) -> list[dict[str, Any]]:
    """Every category with its size (bytes, files), its count in its own unit and its cleanup action (or None)."""
    p = places
    deleting = layout.pending_deletes(p.trained)  # W23: deleted on request, waiting for its files to be let go
    trained = [d for d in _dirs(p.trained, skip=(export.RETIRED, export.TRAINED_STAGING))
               if d.name.lower() not in deleting]  # fmt: skip
    sheets, remux = walk(p.sheets), walk(p.remux)
    return [
        _category("scenes", "Scenes", "The scenes' videos, images and end pictures.",
                  walk(p.media, skip=(EXPORT_DIR, PREVIEWS_DIR, SHEETS_DIR, REMUX_DIR)), scenes, "scenes",
                  note="Removed with the scenes (Delete all scenes below, or a scene's own Delete)."),
        _category("exports", "Exported videos", "The scene videos you exported.", walk(p.exports),
                  walk(p.exports)[1], "files", note="Removed with their scene."),
        _category("cast", "Cast", "The actors' photos, crops and reference sheets.", walk(p.cast),
                  len(_dirs(p.cast)), "actors", note="Removed with the actor."),
        _category(TRAINING_LEFTOVERS, "Training leftovers",
                  "What each LoRA training worked on: the photos copied for it, the prepared images and its "
                  "settings and progress.", walk(p.jobs), len(_dirs(p.jobs)), "trainings", TRAINING_LEFTOVERS),
        _category(RETIRED_LORAS, "Retired LoRA versions",
                  "Earlier LoRAs of an actor that a newer training replaced. Scenes use only the newest.",
                  walk(p.retired), len(_dirs(p.retired)), "versions", RETIRED_LORAS),
        _category("trained-loras", "Actors' LoRAs", "The LoRA each actor uses now, with its reference image.",
                  _sum(*(walk(d) for d in trained)), len(trained), "LoRAs",
                  note="Kept: scenes use them. Deleting an actor removes theirs."),
        _category("training-results", "Training results", "Each LoRA's sample pictures and loss curve (shown in "
                  "the Cast).", walk(p.results), len(_dirs(p.results)), "LoRAs",
                  note="A retired version's results go with it."),
        _category("lora-references", "LoRA reference images",
                  "Reference images saved for LoRAs the app did not train.", walk(p.lora_references),
                  len(_dirs(p.lora_references)), "LoRAs"),
        _category("previews", "Starting-image previews", "Pictures made by Fit or Generate that no scene started "
                  "from.", walk(p.previews), len(_dirs(p.previews)), "previews", PREVIEWS_CACHES),
        _category("caches", "Caches", "Reference sheets composed for identity hold, and stream files being "
                  "written.", _sum(sheets, remux), sheets[1] + remux[1], "files", PREVIEWS_CACHES),
        _category("logs", "Logs", "What the app and its helpers wrote while they ran.", walk(p.logs),
                  walk(p.logs)[1], "files"),
        _category("database", "Scene history and settings", "The scenes' history, the cast and the settings.",
                  walk(p.data), walk(p.data)[1], "files"),
    ]  # fmt: skip


# --- cleanups ---------------------------------------------------------------------------------------------------


@dataclass
class Item:
    label: str
    paths: tuple[Path, ...]
    bytes: int

    def to_json(self) -> dict[str, Any]:
        return {"label": self.label, "bytes": self.bytes}


@dataclass
class Plan:
    action: str
    items: list[Item] = field(default_factory=list)
    kept: list[tuple[str, str]] = field(default_factory=list)  # (what, why)
    blocked: str | None = None
    after: Callable[[], None] | None = None  # run after the removal (e.g. a runner forgets its preview)

    @property
    def bytes(self) -> int:
        return sum(i.bytes for i in self.items)

    def to_json(self) -> dict[str, Any]:
        return {"action": self.action, "title": TITLES[self.action], "items": [i.to_json() for i in self.items],
                "bytes": self.bytes, "kept": [{"label": w, "reason": r} for w, r in self.kept],
                "blocked": self.blocked}  # fmt: skip


@dataclass(frozen=True)
class Context:
    """What the cleanups must respect, read from the running app when a plan is made."""

    jobs: Mapping[str, Mapping[str, Any]]  # training job rows by id
    actors: Mapping[str, str]  # actor id -> name
    bound: frozenset[str]  # LoRA ids an actor is bound to
    training_running: str | None = None  # the job id a training runs now (None: none)
    preview_job_running: bool = False  # a Fit / Generate job runs now
    rendering: bool = False  # a render (and with it the reference-sheet cache) is in use now
    clear_previews: Callable[[], None] | None = None  # the starting-image runner forgets its preview


def _size(paths: Iterable[Path]) -> int:
    return sum(walk(p)[0] for p in paths)


def _when(row: Mapping[str, Any]) -> str:
    stamp = str(row.get("finished_at") or row.get("created_at") or "")
    return stamp[:16].replace("T", " ") if stamp else "an earlier launch"


def _training_leftovers(p: Places, ctx: Context) -> Plan:
    plan = Plan(TRAINING_LEFTOVERS)
    if ctx.training_running is not None:
        plan.blocked = "A LoRA is training now: remove the leftovers when it is done."
        return plan
    existing = {d.name for d in _dirs(p.trained, skip=(export.RETIRED, export.TRAINED_STAGING))}
    existing |= {d.name for d in _dirs(p.retired)}
    for folder in _dirs(p.jobs):
        row = ctx.jobs.get(folder.name)
        if not _job_name(folder.name):
            plan.kept.append((f"The folder {folder.name}", NOT_OURS))
            continue
        if row is not None and row.get("state") not in FINISHED:
            plan.kept.append((f"The training of {ctx.actors.get(str(row.get('actor_id')), 'an actor')}", "not finished"))
            continue
        who = ctx.actors.get(str(row.get("actor_id")), "a deleted actor") if row else "an unknown actor"
        keep = row is not None and row.get("lora_id") in existing
        try:
            parts = sorted(folder.iterdir()) if keep else [folder]
        except OSError:
            continue
        kept = [x for x in parts if keep and x.name in KEPT_PREPARED]
        parts = [x for x in parts if x not in kept]
        if not parts:
            continue
        what = f"{who}'s training ({_when(row) if row else 'no record'})"
        if kept:
            what += ": kept its prepared images (shown with its LoRA)"
        plan.items.append(Item(what, tuple(parts), _size(parts)))
    return plan


def _job_name(name: str) -> bool:
    from i_am_the_director_now.training.jobs import JOB_ID

    return bool(JOB_ID.match(name))


def _retired_loras(p: Places, ctx: Context) -> Plan:
    plan = Plan(RETIRED_LORAS)
    if ctx.training_running is not None:
        plan.blocked = "A LoRA is training now (it may retire one): remove retired versions when it is done."
        return plan
    for folder in _dirs(p.retired):
        lora_id = folder.name
        meta = export.header_metadata(folder / f"{lora_id}{export.LORA_SUFFIX}")
        job = meta.get("iatdn.job_id")
        who = ctx.actors.get(meta.get("iatdn.actor_id", ""), meta.get("iatdn.actor_name") or "a deleted actor")
        if lora_id in ctx.bound:
            plan.kept.append((f"LoRA {lora_id}", "an actor is bound to it"))
            continue
        if not job or job not in ctx.jobs:
            plan.kept.append((f"LoRA {lora_id}", NOT_OURS))
            continue
        parts = [folder] + ([p.results / lora_id] if (p.results / lora_id).is_dir() else [])
        plan.items.append(Item(f"{who}'s earlier LoRA {lora_id}", tuple(parts), _size(parts)))
    return plan


def _previews_caches(p: Places, ctx: Context) -> Plan:
    plan = Plan(PREVIEWS_CACHES)
    if ctx.preview_job_running:
        plan.kept.append(("Starting-image previews", "a starting image is being made now"))
    else:
        previews = _dirs(p.previews)
        if previews:
            plan.items.append(Item(f"Starting-image previews ({len(previews)})", tuple(previews), _size(previews)))
            plan.after = ctx.clear_previews
    sheets = sorted(x for x in (p.sheets.glob("*.png") if p.sheets.is_dir() else ()) if x.is_file())
    if sheets and ctx.rendering:
        plan.kept.append(("Reference-sheet cache", "a render is using it now"))
    elif sheets:
        plan.items.append(Item(f"Reference-sheet cache ({len(sheets)} sheets)", tuple(sheets), _size(sheets)))
    return plan


PLANNERS: dict[str, Callable[[Places, Context], Plan]] = {
    TRAINING_LEFTOVERS: _training_leftovers, RETIRED_LORAS: _retired_loras, PREVIEWS_CACHES: _previews_caches}


def plan(action: str, places: Places, ctx: Context) -> Plan:
    """What ``action`` would remove now (raises ``KeyError`` for an unknown action)."""
    return PLANNERS[action](places, ctx)


def _remove(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)


def run(action: str, places: Places, ctx: Context) -> dict[str, Any]:
    """Plan ``action`` again and remove exactly that; the report says what went, the space freed and what failed."""
    current = plan(action, places, ctx)
    if current.blocked:
        return {**current.to_json(), "removed": 0, "freed": 0, "failed": []}
    removed, freed, failed = 0, 0, []
    for item in current.items:
        ok = True
        for path in item.paths:
            try:
                _remove(path)
            except OSError:
                ok = False
        if ok:
            removed += 1
            freed += item.bytes
        else:
            failed.append(item.label)
    if current.after is not None:
        current.after()
    return {**current.to_json(), "removed": removed, "freed": freed, "failed": failed}
