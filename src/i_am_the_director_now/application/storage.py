"""Settings > Storage (W7): every kind of file the app writes, its size and count, and the cleanups the user can run.

**Tabs** (post-S13 W26, the Owner: "Storage might need sub tabs."): one per kind of file (:data:`TABS`), each with its
categories, its size and its clean-ups: Actors & LoRAs, Scenes & history, Logs, Caches & leftovers. The models folder's
overrides (``.local\\models\\overrides\\...``: the user's own model files and LoRAs) are never measured, offered or
touched by any clean-up (the Owner: "Override directory contents don't need to be cleaned up in settings."); the
folders under it the app writes itself are the trained-LoRA folders (``overrides\\video\\<model>\\trained\\``,
:attr:`Places.trained`; W87, #27: the picture LoRAs' ``overrides\\image\\<model>\\trained\\``,
:attr:`Places.trained_pictures`), and only the LoRAs the app trained there are deleted.

Sizes are measured on demand (when the Storage tab asks), never in the scene's hot path: one walk of each folder
(``os.scandir``, links and junctions are never followed). Every category says what it is for in plain words.

**Categories** (:func:`measure`), from :class:`Places` (the state folders of ``Settings`` and the scene media root):

* ``scenes``: the scenes' videos, images and end stills (the media folder without its uploads, exports, previews and
  caches); counted in scenes. Removed with the scenes (:data:`DELETE_HISTORY`, or each scene's own Delete).
* ``uploads`` (W28): the uploaded pictures (starting images, reference pictures and the crops cut from them), used by a
  scene or not; counted in files. Removed by :data:`DELETE_HISTORY` (a scene's own Delete removes its own).
* ``exports``: the exported scene videos; counted in files. Removed with their scene.
* ``history-records`` (W28): the scenes' history in the database (directions, prompts, descriptions): its share of the
  file (``SqliteSceneStore.usage``) with the space deleted records left; counted in entries. Removed, and the space
  given back, by :data:`DELETE_HISTORY`.
* ``database-backups`` (W28): the copies of the database the app made before an update changed it (each holds the
  history and the Cast as they were then); counted in files. W28b: a backup is the safety net of the start that made
  it, and the app deletes every backup by itself once a start's database passed its checks
  (``SqliteSceneStore.settle_backups``), so one is shown only while a start has not got that far; removed by
  :data:`DELETE_HISTORY`.
* ``cast``: the actors' photos and crops; counted in actors. Removed with the actor
  (:data:`DELETE_ACTORS`, or the Cast's Delete actor).
* ``actor-records`` (W28): the actors' records in the database (names, photo details; W28b: their
  trainings and caption drafts), their share of the file; counted in actors. Removed, and the space given back, by :data:`DELETE_ACTORS`.
* ``training-leftovers``: training job folders (the photos copied for the training, the prepared images, the trainer's
  recipe and progress; a picture LoRA's job: its cut and prepared pictures and its with/without pair); counted in
  jobs. Cleanup :data:`TRAINING_LEFTOVERS`.
* ``retired-loras``: earlier LoRA versions, video and picture, a newer training of the same actor replaced; counted in
  versions. Cleanup :data:`RETIRED_LORAS`.
* ``trained-loras``: the LoRAs actors have now, video and picture (with the video LoRAs' reference images); counted in
  LoRAs. Removed with their actor.
* ``orphan-loras``: the trained LoRAs, video and picture, no actor has (the Cast's "LoRAs without an actor"); counted
  in LoRAs. Removed by :data:`DELETE_ACTORS` (or the Cast's Delete beside Restore).
* ``training-results``: each LoRA's samples and loss curve, shown in the Cast; counted in LoRAs. A retired version's
  goes with it.
* ``lora-references``: the reference images saved for LoRAs the app did not train; counted in LoRAs.
* ``previews``: starting images made by Fit or Generate and not used for a scene. Cleanup :data:`PREVIEWS_CACHES`.
* ``caches``: half-written stream files; counted in files. They are removed at every start. (W49: the face sheets
  identity hold composed went with it.)
* ``logs``: the app's and its helpers' log files; counted in files. Cleanup :data:`DELETE_LOGS`.

Not storage (W28; the Owner: "Settings are part of the app and don't reflect personal work or byproducts of work."):
the settings and the app's own records in the database (preferences, model picks and LoRA strengths, launches, the
media journal), the prompt edits and the models folder are configuration: never a category, a size or a kept note.

**Cleanups** (:func:`plan` lists what goes and the space it frees; :func:`run` plans again and removes exactly that).
Never removed: an actor's current trained LoRA, a LoRA an actor is bound to, anything a running training or
starting-image job uses, and anything a scene references (none of the
cleaned folders is referenced by a scene: a scene keeps its own copies of what it started from). A folder whose
ownership is unclear is never touched: a training job folder whose name is not the app's, and a retired LoRA that this
app's training did not make (no training job of this install in its header) are listed as kept, with the reason.
"Train again" needs nothing from earlier jobs (it copies the actor's current photos again); a job whose LoRA still
exists keeps its prepared images, which the Cast shows as the images that LoRA was trained on.

**Deleting** (W26; the same plan, confirm, run and report). :data:`DELETE_ACTORS` deletes every actor through the
Cast's own Delete actor (``cast/deletes.py``: their photos and the LoRAs the app trained for them, video and picture,
current and retired; a LoRA in use is
hidden at once and deleted when it is let go, never offered for Restore), then every LoRA without an actor, then
(W28b) what is left of actors no longer in the cast in the database: their finished trainings' rows and the caption
drafts of crops no photo has (``CastRows.forget_removed_actors``; the delete is refused while a LoRA trains); video
LoRAs the user installed and every other model file stay. :data:`DELETE_HISTORY` deletes every scene through the
app's own delete of all scenes (``SceneRuntime.delete_history``: rows deleted in one transaction, media removed by the
reclaimer, never while a player holds it), refused while anything renders, waits or is directed, or an export or
job reads scene media; W28: then every uploaded picture no scene has (``SceneRuntime.delete_loose_uploads``: none
while a submission writes uploads). Both deletes then give the database's freed space back
(``SceneRuntime.compact_database``: never while anything renders, waits or is directed; asked meanwhile, the timer
runs it once nothing does); W28b: it also deletes the database backups (they hold the history). Delete history's kept
notes name only what another clean-up removes (the Cast, previews). :data:`DELETE_LOGS` deletes the log files; one a helper process writes now is emptied in
place, not deleted.
"""

from __future__ import annotations

import logging
import os
import stat
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

from i_am_the_director_now import childproc, page_errors

from i_am_the_director_now.cast.lora_references import PICTURE_KIND
from i_am_the_director_now.imagegen.start_jobs import ROOT_DIR as PREVIEWS_DIR
from i_am_the_director_now.media.export import EXPORT_DIR
from i_am_the_director_now.media.keyframes import KEYFRAMES_DIR
from i_am_the_director_now.media.stream import REMUX_DIR
from i_am_the_director_now.models import layout
from i_am_the_director_now.training import backgrounds, export

_log = logging.getLogger("i_am_the_director_now.storage")

TRAINING_LEFTOVERS, RETIRED_LORAS, PREVIEWS_CACHES = "training-leftovers", "retired-loras", "previews-caches"
DELETE_ACTORS, DELETE_HISTORY, DELETE_LOGS = "delete-actors", "delete-history", "delete-logs"  # W26
ACTIONS = (TRAINING_LEFTOVERS, RETIRED_LORAS, PREVIEWS_CACHES, DELETE_ACTORS, DELETE_HISTORY, DELETE_LOGS)
TITLES = {
    TRAINING_LEFTOVERS: "Remove finished trainings' leftovers",
    RETIRED_LORAS: "Remove retired LoRA versions",
    PREVIEWS_CACHES: "Clear starting-image previews",
    DELETE_ACTORS: "Delete all actors",
    DELETE_HISTORY: "Delete history",
    DELETE_LOGS: "Delete logs",
}
CONFIRMS = {DELETE_ACTORS: "Delete all actors", DELETE_HISTORY: "Delete history", DELETE_LOGS: "Delete logs"}

# W26: the sub-tabs, one per kind of file, in order: what each holds and its clean-ups (each category names its tab).
ACTORS_TAB, HISTORY_TAB, LOGS_TAB, CACHES_TAB = "actors", "history", "logs", "caches"
TABS: tuple[dict[str, Any], ...] = (
    {"id": ACTORS_TAB, "label": "Actors & LoRAs", "actions": [DELETE_ACTORS, RETIRED_LORAS],
     "holds": "The actors and their photos, the LoRAs trained for them, and LoRAs without an actor."},
    {"id": HISTORY_TAB, "label": "Scenes & history", "actions": [DELETE_HISTORY],
     "holds": "The scenes: their renders, uploaded pictures, directions and history."},
    {"id": LOGS_TAB, "label": "Logs", "actions": [DELETE_LOGS], "holds": "The app's log files."},
    {"id": CACHES_TAB, "label": "Caches & leftovers", "actions": [PREVIEWS_CACHES, TRAINING_LEFTOVERS],
     "holds": "Pictures and files the app can make again, and what finished trainings left behind."},
)  # fmt: skip
UPLOADS_DIR = "uploads"  # the managed uploads under the media root (runtime_ports.LocalMediaStore.uploads_root)
COMPACT_MIN_BYTES = 1 << 20  # the database space it does not use counts as history (given back) from this much on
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
    trained_pictures: Path | None = None  # W87 (#27): the picture LoRAs' (models.layout.image_trained_dir); None: none

    @property
    def exports(self) -> Path:
        return self.media / EXPORT_DIR

    @property
    def uploads(self) -> Path:
        return self.media / UPLOADS_DIR

    def backups(self) -> list[Path]:
        """The database backups the app wrote before its migrations (``migrations.backup_files``), in name order."""
        from i_am_the_director_now.persistence.migrations import backup_files
        from i_am_the_director_now.persistence.store import DB_FILE_NAME

        return backup_files(self.data / DB_FILE_NAME)

    @property
    def previews(self) -> Path:
        return self.media / PREVIEWS_DIR

    @property
    def keyframes(self) -> Path:
        return self.media / KEYFRAMES_DIR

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

    @property
    def retired_pictures(self) -> Path | None:
        return None if self.trained_pictures is None else self.trained_pictures / export.RETIRED

    def trained_folders(self) -> tuple[Path, ...]:
        """The trained-LoRA folders: the video LoRAs', then the picture LoRAs' (W87, #27)."""
        return (self.trained,) if self.trained_pictures is None else (self.trained, self.trained_pictures)

    def retired_folders(self) -> list[Path]:
        """Every retired LoRA version's folder, the video ones first."""
        return [d for root in self.trained_folders() for d in _dirs(root / export.RETIRED)]

    @classmethod
    def of(cls, settings: Any, media_root: Path) -> Places:
        return cls(Path(media_root), Path(settings.cast_dir), Path(settings.training_dir),
                   Path(settings.trained_lora_dir), Path(settings.logs_dir), Path(settings.data_dir),
                   Path(settings.trained_picture_lora_dir))  # fmt: skip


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


def _unused(database: Mapping[str, int]) -> int:
    """The database's space it does not use now (deleted records' pages, its log) once it is worth giving back: a
    few pages of log are how the database works, not history."""
    free = int(database.get("free_bytes", 0))
    return free if free >= COMPACT_MIN_BYTES else 0


def _sum(*sizes: tuple[int, int]) -> tuple[int, int]:
    return sum(s[0] for s in sizes), sum(s[1] for s in sizes)


def _current(trained: Path) -> list[Path]:
    """The LoRA folders of a trained folder now (not ``retired`` or ``.staging``, nor one whose deletion is pending)."""
    deleting = layout.pending_deletes(trained)  # W23: deleted on request, waiting for its files to be let go
    return [d for d in _dirs(trained, skip=(export.RETIRED, export.TRAINED_STAGING)) if d.name.lower() not in deleting]


def measure(places: Places, *, scenes: int, bound: Iterable[str] | None = None,
            database: Mapping[str, int] | None = None,
            bound_pictures: Iterable[str] | None = None) -> list[dict[str, Any]]:  # fmt: skip
    """Every category with its size (bytes, files), its count in its own unit, its cleanup action (or None) and its
    tab, in tab order. ``bound``: the video LoRA ids actors have now (None: every trained LoRA counts as an actor's);
    ``bound_pictures``: their picture LoRA ids (W87, #27; None: every picture LoRA counts as an actor's).
    ``database``: the database's ``SqliteSceneStore.usage`` (None: its records count as nothing)."""
    p = places
    db = database or {}
    free = _unused(db)
    uploads, backups = walk(p.uploads), p.backups()
    records_note = "Delete history removes them and gives their space back."
    if free:
        records_note += (f" About {_bytes_text(free)} of it is space the database does not use now (what deleted "
                         "records left, and its log): Delete history gives it back.")  # fmt: skip
    trained: list[Path] = []
    orphans: list[Path] = []
    for root, ids in ((p.trained, bound), (p.trained_pictures, bound_pictures)):
        if root is None:
            continue
        taken = None if ids is None else set(ids)
        current = _current(root)
        orphans += [d for d in current if taken is not None and d.name not in taken]
        trained += [d for d in current if taken is None or d.name in taken]
    retired = p.retired_folders()
    remux = walk(p.remux)
    found = [
        _category("scenes", "Scenes", "The scenes' videos, images and end pictures.",
                  walk(p.media, skip=(UPLOADS_DIR, EXPORT_DIR, PREVIEWS_DIR, REMUX_DIR, KEYFRAMES_DIR)),
                  scenes, "scenes", DELETE_HISTORY,
                  note="Removed with the scenes (Delete history, or a scene's own Delete)."),
        # W41: the end keyframes the directions were sent with, the pictures made for them and the video previews.
        _category("keyframes", "End keyframes", "The pictures directions ended on, and the keyframes and video "
                  "previews being set for a direction.", walk(p.keyframes),
                  len(_dirs(p.keyframes, skip=("drafts", "previews", "work"))), "segments", DELETE_HISTORY,
                  note="Each goes with its segment; Delete history removes them all."),
        _category("uploads", "Uploaded pictures", "The starting images and reference pictures you uploaded, and the "
                  "parts cut from them.", uploads, uploads[1], "pictures", DELETE_HISTORY,
                  note="Delete history removes them all, used by a scene or not."),
        _category("exports", "Exported videos", "The scene videos you exported.", walk(p.exports),
                  walk(p.exports)[1], "files", DELETE_HISTORY, note="Removed with their scene."),
        _category("history-records", "History records", "The scenes' directions, prompts and descriptions, kept in "
                  "the app's database.", (int(db.get("history_bytes", 0)) + free, 0),
                  int(db.get("history_entries", 0)), "entries", DELETE_HISTORY, note=records_note),
        _category("database-backups", "Database backups", "Copies of the database the app made before an update "
                  "changed it. Each holds the scenes' history and the Cast as they were then. The app deletes them by "
                  "itself once the updated database has started and passed its checks.",
                  _sum(*(walk(b) for b in backups)), len(backups), "backups", DELETE_HISTORY,
                  note="Delete history removes them."),
        _category("cast", "Actors", "The actors' photos and crops.", walk(p.cast),
                  len(_dirs(p.cast)), "actors", DELETE_ACTORS, note="Removed with the actor."),
        _category("actor-records", "Actor records", "The actors' names, photo details, trainings "
                  "and caption drafts, kept in the app's database.", (int(db.get("cast_bytes", 0)), 0), int(db.get("actors", 0)), "actors",
                  DELETE_ACTORS, note="Delete all actors removes them and gives their space back."),
        _category("trained-loras", "Actors' LoRAs", "The LoRAs each actor uses now (for videos and for pictures), "
                  "with the video LoRA's reference image.",
                  _sum(*(walk(d) for d in trained)), len(trained), "LoRAs", DELETE_ACTORS,
                  note="Deleting an actor removes theirs."),
        _category("orphan-loras", "LoRAs without an actor", "LoRAs the app trained that no actor has now (the Cast "
                  "lists them to restore or delete).", _sum(*(walk(d) for d in orphans)), len(orphans), "LoRAs",
                  DELETE_ACTORS),
        _category(RETIRED_LORAS, "Retired LoRA versions",
                  "Earlier LoRAs of an actor that a newer training replaced. Only the newest of each kind is used.",
                  _sum(*(walk(d) for d in retired)), len(retired), "versions", RETIRED_LORAS),
        _category("training-results", "Training results", "Each LoRA's sample pictures and loss curve (shown in "
                  "the Cast).", walk(p.results), len(_dirs(p.results)), "LoRAs",
                  note="A LoRA's results go with it."),
        _category("lora-references", "LoRA reference images",
                  "Reference images saved for LoRAs the app did not train.", walk(p.lora_references),
                  len(_dirs(p.lora_references)), "LoRAs", note="Kept: they belong to LoRAs you installed yourself."),
        _category("logs", "Logs", "What the app and its helpers wrote while they ran.", walk(p.logs),
                  walk(p.logs)[1], "files", DELETE_LOGS),
        _category(TRAINING_LEFTOVERS, "Training leftovers",
                  "What each LoRA training worked on: the photos copied for it, the prepared images (a picture "
                  "LoRA's pictures and its with/without pair) and the trainer's recipe and progress.", walk(p.jobs),
                  len(_dirs(p.jobs)), "trainings", TRAINING_LEFTOVERS),
        _category("previews", "Starting-image previews", "Pictures made by Fit or Generate that no scene started "
                  "from.", walk(p.previews), len(_dirs(p.previews)), "previews", PREVIEWS_CACHES),
        _category("caches", "Caches", "Stream files being written.", remux, remux[1], "files"),
    ]  # fmt: skip
    for category in found:
        category["tab"] = CATEGORY_TABS[category["id"]]
    return found


CATEGORY_TABS = {
    "scenes": HISTORY_TAB, "keyframes": HISTORY_TAB, "uploads": HISTORY_TAB, "exports": HISTORY_TAB,
    "history-records": HISTORY_TAB,
    "database-backups": HISTORY_TAB,
    "cast": ACTORS_TAB, "actor-records": ACTORS_TAB, "trained-loras": ACTORS_TAB, "orphan-loras": ACTORS_TAB,
    RETIRED_LORAS: ACTORS_TAB, "training-results": ACTORS_TAB, "lora-references": ACTORS_TAB,
    "logs": LOGS_TAB,
    TRAINING_LEFTOVERS: CACHES_TAB, "previews": CACHES_TAB, "caches": CACHES_TAB,
}  # fmt: skip


def tabs(categories: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The sub-tabs in order, each with its size and file count (the sum of its categories) and its clean-ups."""
    out = []
    for tab in TABS:
        mine = [c for c in categories if c.get("tab") == tab["id"]]
        out.append({**tab, "actions": [{"id": a, "title": TITLES[a]} for a in tab["actions"]],
                    "bytes": sum(int(c["bytes"]) for c in mine), "files": sum(int(c["files"]) for c in mine)})  # fmt: skip
    return out


# --- cleanups ---------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Outcome:
    """What an item's own removal did (W26): the space it freed now, a note for the report, and data for the page."""

    freed: int
    note: str | None = None
    data: Mapping[str, Any] | None = None


@dataclass
class Item:
    label: str
    paths: tuple[Path, ...]
    bytes: int
    apply: Callable[[], Outcome] | None = None  # W26: removed through the app's own path (else: ``paths`` removed)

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
        return {"action": self.action, "title": TITLES[self.action], "confirm": CONFIRMS.get(self.action, "Remove"),
                "items": [i.to_json() for i in self.items], "bytes": self.bytes,
                "kept": [{"label": w, "reason": r} for w, r in self.kept], "blocked": self.blocked}  # fmt: skip


@dataclass(frozen=True)
class Context:
    """What the cleanups must respect, read from the running app when a plan is made."""

    jobs: Mapping[str, Mapping[str, Any]]  # training job rows by id
    actors: Mapping[str, str]  # actor id -> name
    bound: frozenset[str]  # LoRA ids an actor is bound to
    training_running: str | None = None  # the job id a training runs now (None: none)
    preview_job_running: bool = False  # a Fit / Generate job runs now
    clear_previews: Callable[[], None] | None = None  # the starting-image runner forgets its preview
    # W26 Delete all actors: the cast's actor rows (actor_id, name, lora_id) and photo counts, its LoRAs without an
    # actor (``CastLibrary.orphan_loras``), why it cannot run now, and the Cast's own deletes.
    cast_actors: tuple[Mapping[str, Any], ...] = ()
    photos: Mapping[str, int] = field(default_factory=dict)
    orphans: tuple[Mapping[str, Any], ...] = ()
    cast_busy: str | None = None
    delete_actor: Callable[[str], tuple[list[str], list[str]]] | None = None  # (removed, pending) LoRA folders
    delete_orphan: Callable[[str], tuple[list[str], list[str]]] | None = None
    actors_deleted: Callable[[], None] | None = None  # the models are selected again
    # W28b: the removed actors' finished trainings' rows and caption drafts go too (CastRows.forget_removed_actors)
    forget_actors: Callable[[], Mapping[str, int]] | None = None
    # W26 Delete history: what deleting every scene would remove (``SceneRuntime.delete_preview("all")`` with the
    # exports; None: no scene), why it waits now, and the delete itself (its report).
    history: Mapping[str, Any] | None = None
    history_busy: str | None = None
    delete_history: Callable[[], Mapping[str, Any]] | None = None
    # W28: the uploaded pictures no scene has (``SceneRuntime.loose_uploads``: files, bytes) and their removal, the
    # database's usage (``SqliteSceneStore.usage``) and the compaction that gives its free space back.
    loose_uploads: Mapping[str, int] | None = None
    delete_uploads: Callable[[], Mapping[str, int]] | None = None
    database: Mapping[str, int] | None = None
    compact_database: Callable[[], Mapping[str, Any] | None] | None = None
    bound_pictures: frozenset[str] = frozenset()  # W87 (#27): the picture LoRA ids an actor is bound to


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
    # The video LoRAs only: the Cast shows the prepared images a video LoRA was trained on. A picture LoRA's job keeps
    # nothing the Cast shows (its pair is copied into its result), so its whole folder goes (W87, #27).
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
    for folder in p.retired_folders():
        lora_id = folder.name
        meta = export.header_metadata(folder / f"{lora_id}{export.LORA_SUFFIX}")
        job = meta.get("iatdn.job_id")
        who = ctx.actors.get(meta.get("iatdn.actor_id", ""), meta.get("iatdn.actor_name") or "a deleted actor")
        if lora_id in ctx.bound or lora_id in ctx.bound_pictures:
            plan.kept.append((f"LoRA {lora_id}", "an actor is bound to it"))
            continue
        if not job or job not in ctx.jobs:
            plan.kept.append((f"LoRA {lora_id}", NOT_OURS))
            continue
        parts = [folder] + ([p.results / lora_id] if (p.results / lora_id).is_dir() else [])
        kind = "picture LoRA" if folder.parent == p.retired_pictures else "LoRA"
        plan.items.append(Item(f"{who}'s earlier {kind} {lora_id}", tuple(parts), _size(parts)))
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
    return plan


# --- W26: deleting the actors, the history and the logs ------------------------------------------------------


def _plural(n: int, word: str, words: str | None = None) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {words or word + 's'}"


def _bytes_text(n: float) -> str:
    """Bytes in the page's words (``timelineRules.bytesText``: 1 KB = 1024 bytes)."""
    if n < 1024:
        return f"{int(n)} bytes"
    for unit in ("KB", "MB", "GB"):
        n /= 1024
        if n < 1024 or unit == "GB":
            break
    return f"{n:.0f} {unit}" if n >= 10 else f"{n:.1f} {unit}"


def _compact_outcome(compact: Callable[[], Mapping[str, Any] | None]) -> Outcome:
    """W28: the database gives back the space its deleted records left (the file shrinks)."""
    done = compact() or {}
    if done.get("deferred"):
        return Outcome(0, "The database gives the deleted records' space back as soon as nothing renders.")
    before, after = int(done.get("before") or 0), int(done.get("after") or 0)
    note = None if done.get("complete", True) else ("Another program was reading the database: the last of its "
                                                   "space is given back at its next checkpoint.")  # fmt: skip
    return Outcome(max(0, before - after), note, {"database": {"before": before, "after": after}})


def _database_item(label: str, part: str, ctx: Context) -> Item | None:
    """The database's share a delete empties and the space deleted records left, given back by compacting it."""
    if ctx.database is None or ctx.compact_database is None:
        return None
    size = int(ctx.database.get(part, 0)) + _unused(ctx.database)
    return Item(label, (), size, partial(_compact_outcome, ctx.compact_database))


def _actor_records_outcome(forget: Callable[[], Mapping[str, int]] | None,
                           compact: Callable[[], Mapping[str, Any] | None] | None) -> Outcome:  # fmt: skip
    """W28b: what is left of the removed actors in the database (their trainings' rows, caption drafts) goes, then
    the database gives the space back."""
    if forget is not None:
        forget()
    return _compact_outcome(compact) if compact is not None else Outcome(0)


def _uploads_outcome(delete: Callable[[], Mapping[str, int]]) -> Outcome:
    done = delete()
    kept = int(done.get("kept") or 0)
    note = None if not kept else (f"{_plural(kept, 'uploaded picture')} being added now or held open stayed: they go "
                                  "with the next Delete history, or when the app starts again.")  # fmt: skip
    return Outcome(int(done.get("bytes") or 0), note)


def _actor_outcome(delete: Callable[[str], tuple[list[str], list[str]]], actor_id: str, sizes: Mapping[str, int],
                   total: int) -> Outcome:  # fmt: skip
    _, pending = delete(actor_id)
    pending = [name for name in pending if name in sizes]  # an earlier item's LoRA still in use is that item's note
    if not pending:
        return Outcome(total)
    held = sum(sizes.get(name, 0) for name in pending)
    return Outcome(total - held, f"LoRA {', '.join(pending)} is in use by a render: it is hidden now and deleted as "
                                 "soon as the render lets go of it (never offered for Restore).")  # fmt: skip


def _orphan_outcome(delete: Callable[[str], tuple[list[str], list[str]]], lora_id: str, sizes: Mapping[str, int],
                    total: int) -> Outcome:  # fmt: skip
    try:
        return _actor_outcome(delete, lora_id, sizes, total)
    except KeyError:  # no longer without an actor's: it went with an actor deleted before it
        return Outcome(0)


def _delete_actors(p: Places, ctx: Context) -> Plan:
    plan = Plan(DELETE_ACTORS)
    if not ctx.cast_actors and not ctx.orphans:
        return plan
    if ctx.cast_busy:
        plan.blocked = ctx.cast_busy
        return plan
    if (ctx.cast_actors and ctx.delete_actor is None) or (ctx.orphans and ctx.delete_orphan is None):
        plan.blocked = "The Cast is not available now."
        return plan
    seen: set[Path] = set()
    actors = sorted(ctx.cast_actors, key=lambda a: (str(a.get("name") or "").casefold(), str(a["actor_id"])))
    remaining = list(actors)
    for actor in actors:  # in the order they are deleted: each actor's folders as the Cast's Delete actor finds them
        actor_id = str(actor["actor_id"])
        remaining = [a for a in remaining if a["actor_id"] != actor_id]
        pictures = None if p.trained_pictures is None else (p.trained_pictures, actor.get("image_lora_id") or None)
        folders = [f for f in export.actor_deletion_folders(p.trained, remaining, actor_id, actor.get("lora_id"),
                                                            pictures=pictures) if f not in seen]  # fmt: skip
        seen.update(folders)
        jobs = [p.jobs / job for job, row in ctx.jobs.items() if row.get("actor_id") == actor_id and _job_name(job)]
        sizes = {f.name: walk(f)[0] + walk(p.results / f.name)[0] for f in folders}
        total = walk(p.cast / actor_id)[0] + sum(sizes.values()) + _size(jobs)
        what = [_plural(int(ctx.photos.get(actor_id, 0)), "photo")]
        current = [f.name for f in folders if f.parent == p.trained]
        drawn = [f.name for f in folders if p.trained_pictures is not None and f.parent == p.trained_pictures]
        if current:
            what.append(f"LoRA {', '.join(current)}")
        if drawn:
            what.append(f"picture LoRA {', '.join(drawn)}")
        if len(folders) > len(current) + len(drawn):
            what.append(_plural(len(folders) - len(current) - len(drawn), "earlier LoRA version"))
        plan.items.append(Item(f"{actor.get('name') or actor_id}: {', '.join(what)}",
                               (p.cast / actor_id, *folders, *jobs), total,
                               partial(_actor_outcome, ctx.delete_actor, actor_id, sizes, total)))  # fmt: skip
    for entry in ctx.orphans:
        lora_id = str(entry["lora_id"])
        owner = entry.get("actor_id")
        picture = entry.get("kind") == PICTURE_KIND  # W87 (#27): in the picture LoRAs' trained folder
        root = p.trained_pictures if picture else p.trained
        if root is None:
            continue
        folders = [root / lora_id, *(export.actor_loras(root / export.RETIRED, str(owner)) if owner else [])]
        folders = [f for f in folders if f not in seen]
        if root / lora_id not in folders:
            continue  # it goes with its actor
        seen.update(folders)
        sizes = {f.name: walk(f)[0] + walk(p.results / f.name)[0] for f in folders}
        total = sum(sizes.values())
        name = f" ({entry['name']})" if entry.get("name") else ""
        kind = "Picture LoRA" if picture else "LoRA"
        plan.items.append(Item(f"{kind} {lora_id}{name}, without an actor", tuple(folders), total,
                               partial(_orphan_outcome, ctx.delete_orphan, lora_id, sizes, total)))  # fmt: skip
    if plan.items:  # W28b: with their trainings' rows and caption drafts, so nothing personal of theirs stays
        compact = ctx.compact_database if ctx.database is not None else None
        if compact is not None or ctx.forget_actors is not None:
            size = 0 if compact is None else int((ctx.database or {}).get("cast_bytes", 0)) + _unused(ctx.database or {})
            plan.items.append(Item("The actors' records in the database (their space is given back)", (), size,
                                   partial(_actor_records_outcome, ctx.forget_actors, compact)))  # fmt: skip
    plan.after = ctx.actors_deleted if plan.items else None
    return plan


def _history_outcome(delete: Callable[[], Mapping[str, Any]]) -> Outcome:
    report = delete()
    notes = []
    deferred = report.get("deferred") or {}
    if deferred.get("files"):
        notes.append(f"{_plural(int(deferred['files']), 'file')} a player still holds go as soon as it lets go "
                     "of them.")  # fmt: skip
    if report.get("ended_scene"):
        notes.append("The scene on screen ended: the page starts fresh.")
    return Outcome(int((report.get("freed") or {}).get("bytes") or 0), " ".join(notes) or None, {"history": report})


def _history_kept(p: Places, ctx: Context) -> list[tuple[str, str]]:
    """What Delete history leaves (W28): only what another clean-up removes (W28b: the database backups go with it)."""
    kept = []
    if ctx.cast_actors or ctx.orphans or _dirs(p.cast) or int((ctx.database or {}).get("actors", 0)):
        kept.append(("The Cast: the actors, their photos and LoRAs", "Delete all actors removes them"))
    if _dirs(p.previews):
        kept.append(("Starting-image previews", "Clear starting-image previews removes them"))
    return kept


def _delete_history(p: Places, ctx: Context) -> Plan:
    plan = Plan(DELETE_HISTORY, kept=_history_kept(p, ctx))
    view = ctx.history
    scenes = view is not None and bool(view.get("scenes"))
    loose = ctx.loose_uploads or {}
    uploads = int(loose.get("files") or 0) > 0 and ctx.delete_uploads is not None
    db = ctx.database or {}
    space = int(db.get("history_bytes", 0)) + _unused(db) >= COMPACT_MIN_BYTES
    backups = p.backups()
    if not (scenes or uploads or space or backups):
        return plan
    if ctx.history_busy:
        plan.blocked = ctx.history_busy
        return plan
    if scenes and ctx.delete_history is None:
        plan.blocked = "The scenes cannot be deleted now."
        return plan
    if scenes:
        assert view is not None
        plan.items.append(_scenes_item(view, ctx))
    if uploads:
        assert ctx.delete_uploads is not None
        plan.items.append(Item(f"{_plural(int(loose['files']), 'uploaded picture')} no scene has", (),
                               int(loose.get("bytes") or 0), partial(_uploads_outcome, ctx.delete_uploads)))  # fmt: skip
    records = _database_item("The history's records in the database (their space is given back)", "history_bytes", ctx)
    plan.items += [records] if records is not None else []
    if backups:  # W28b: they hold the history as it was
        plan.items.append(Item(_plural(len(backups), "database backup") + " made before an update", tuple(backups),
                               _size(backups)))  # fmt: skip
    return plan


def _scenes_item(view: Mapping[str, Any], ctx: Context) -> Item:
    assert ctx.delete_history is not None
    counts = [_plural(int(view.get("segments") or 0), "segment")]
    if view.get("takes"):
        counts.append(_plural(int(view["takes"]), "other take"))
    if view.get("entries"):
        counts.append(_plural(int(view["entries"]), "history entry", "history entries"))
    exports = int((view.get("exports") or {}).get("files") or 0)
    if exports:
        counts.append(_plural(exports, "exported video"))
    label = (f"{_plural(int(view['scenes']), 'scene')} with their uploaded pictures, directions, renders and history "
             f"({', '.join(counts)})")  # fmt: skip
    if view.get("ends_scene"):
        label += "; the scene on screen ends"
    return Item(label, (), int(view.get("bytes") or 0), partial(_history_outcome, ctx.delete_history))


def _log_files(folder: Path) -> list[Path]:
    """Every file under the logs folder (links and junctions never followed), path order."""
    found: list[Path] = []
    stack = [Path(folder)]
    while stack:
        try:
            entries = list(os.scandir(stack.pop()))
        except OSError:
            continue
        for entry in entries:
            if _link(entry):
                continue
            if entry.is_dir(follow_symlinks=False):
                stack.append(Path(entry.path))
            elif entry.is_file(follow_symlinks=False):
                found.append(Path(entry.path))
    return sorted(found)


def _clear_log(path: Path, name: str, size: int) -> Outcome:
    """Delete one log file; one a helper writes now (or another program holds open) is emptied in place instead."""
    if childproc.empty_log(path):
        return Outcome(size, f"{name} is being written now: it was emptied, not deleted.")
    try:
        path.unlink(missing_ok=True)
        return Outcome(size)
    except PermissionError:
        with open(path, "r+b") as handle:  # raises OSError when it cannot be opened either: reported as failed
            handle.truncate(0)
        return Outcome(size, f"{name} is open in another program: it was emptied, not deleted.")


def _delete_logs(p: Places, ctx: Context) -> Plan:
    plan = Plan(DELETE_LOGS)
    for path in _log_files(p.logs):
        name = path.relative_to(p.logs).as_posix()
        size = walk(path)[0]
        label = f"{name} (being written now: emptied, not deleted)" if childproc.log_in_use(path) else name
        plan.items.append(Item(label, (path,), size, partial(_clear_log, path, name, size)))
    return plan


PLANNERS: dict[str, Callable[[Places, Context], Plan]] = {
    TRAINING_LEFTOVERS: _training_leftovers, RETIRED_LORAS: _retired_loras, PREVIEWS_CACHES: _previews_caches,
    DELETE_ACTORS: _delete_actors, DELETE_HISTORY: _delete_history, DELETE_LOGS: _delete_logs}  # fmt: skip


def plan(action: str, places: Places, ctx: Context) -> Plan:
    """What ``action`` would remove now (raises ``KeyError`` for an unknown action)."""
    return PLANNERS[action](places, ctx)


def _remove(path: Path, places: Places) -> None:
    """Remove one planned path (W46b: ``media.trees.remove_tree``, inside the app folder it belongs to, never following
    a link); raises ``OSError`` when something of it stays."""
    from i_am_the_director_now.media.trees import remove_tree

    roots = (places.media, places.training, *places.trained_folders(), places.cast, places.logs, places.data)
    root = next((r for r in roots if Path(path).is_relative_to(r) and Path(path) != Path(r)), None)
    if root is None:
        raise OSError(f"{path} is not inside a folder the app writes")
    errors = remove_tree(path, root=root)
    if errors:
        raise OSError(f"{path} was not removed completely: {'; '.join(errors[:3])}")


def run(action: str, places: Places, ctx: Context) -> dict[str, Any]:
    """Plan ``action`` again and remove exactly that; the report says what went, the space freed and what failed."""
    current = plan(action, places, ctx)
    if current.blocked:
        return {**current.to_json(), "removed": 0, "freed": 0, "failed": [], "notes": []}
    removed, freed, failed, notes, data = 0, 0, [], [], {}
    for item in current.items:
        if item.apply is not None:
            try:
                outcome = item.apply()
            except Exception as exc:  # noqa: BLE001 - one item that cannot go is reported; the others still go
                failed.append(item.label)
                page_errors.log_failure(_log, "a clean-up's item was not removed", exc)
                notes += [said] if (said := page_errors.words(exc)) else []
                continue
            removed += 1
            freed += outcome.freed
            notes += [outcome.note] if outcome.note else []
            data.update(outcome.data or {})
            continue
        ok = True
        for path in item.paths:
            try:
                _remove(path, places)
            except OSError as exc:
                page_errors.log_failure(_log, "a clean-up's file was not removed", exc)
                ok = False
        if ok:
            removed += 1
            freed += item.bytes
        else:
            failed.append(item.label)
    if current.after is not None:
        current.after()
    return {**current.to_json(), **data, "removed": removed, "freed": freed, "failed": failed, "notes": notes}
