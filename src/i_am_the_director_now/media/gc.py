"""Lease-aware reclaimer for the managed media tree (S12).

The managed media tree is ``.local\\media`` (``published/``, ``staging/``, ``uploads/`` and the
reclaimer's own ``trash/``). It is bounded by an internal ceiling (:data:`CEILING_BYTES`,
2 GiB): each run reclaims down to the ceiling minus a headroom for the next in-flight job.
The model store (``.local\\models``), the database (``.local\\data``), configuration
and logs are outside this tree, and this module cannot reach them: every removal resolves its
path and verifies that it is a direct, non-link child of one managed area before anything is
renamed or deleted (:meth:`MediaReclaimer.checked`).

One run (:meth:`MediaReclaimer.run`) is executed by the scene runtime inside its single-writer
critical section - after each publish or epoch change, at startup and on a modest timer - with
the current *holds*: browser leases and server holds (every segment of the current scene, its
upload, the anchors the director and GPU are using, in-flight jobs' staging). A current scene
larger than the ceiling is kept whole; the runtime reports it instead of reclaiming from it.

Eligibility comes from references, never from age (architecture "Storage" contract):

* **kept** - anything held (leased or a server hold) and the staging of an in-flight job; at
  run time also uploads without a row and upload temp files (a submission may be writing them)
  and a published bundle without a row (a failed commit: startup recovery adopts or reports it);
* **always reclaimed** - superseded staging (no job writes it), orphan bundles/uploads (S10
  rules: no scene record / no epoch refers to them), rows already ``retiring`` (a deferred
  removal is retried), and ``trash/``; at startup also upload temp files of a stopped process;
* **reclaimed under pressure** - committed history (older bundles, earlier epochs' uploads),
  oldest revision first, only while the tree is above the ceiling. History rows (instructions,
  prompts) stay in SQLite without their video files.

Media the user deleted is a ``retiring`` row whose note starts with :data:`USER_DELETED_NOTE` (the
delete's own transaction marks it, with its scene rows already gone): like any retiring row it is removed by the next
run, which the runtime starts right after the delete - unless a browser lease (playing, exporting) or a running job's
server hold keeps it, exactly as above; then it stays (never served again) and goes in the first run after that hold
ends (a released lease starts one; an expired one, the timer's). The note is kept through deferred retries.

Removal is journaled in ``assets``: the row becomes ``retiring`` first, the entry is renamed
into ``trash/`` (one same-volume rename, so the media id stops resolving at once) and then
deleted; the row becomes ``deleted``. A Windows sharing violation (an open handle: errors 5,
32, 33) never blocks: the entry stays ``retiring`` and the next run retries it. A crash at any
point leaves a ``retiring`` row and/or a ``trash/`` entry, which the next run (at the latest
the startup run) completes.
"""

from __future__ import annotations

import os
import re
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from i_am_the_director_now.media.bundle import is_transient_lock

CEILING_BYTES = 2 * 1024**3
# Committed media is reclaimed down to ``ceiling - headroom`` so that the job rendering next
# (its staging grows between runs) still fits under the ceiling: 1/32 of it, 64 MiB at 2 GiB,
# where a real 12 s segment is a few MB and the synthetic stress bundles are <= 40 MiB.
HEADROOM_DIVISOR = 32
AREAS = ("published", "staging", "uploads")
TRASH = "trash"
REPORT_LIMIT = 16
_UPLOAD_FILE_RE = re.compile(r"^(upload_[0-9a-f]{16})\.png$")
_JOB_RE = re.compile(r"^e(\d+)-r(\d+)-")
_LIVE_STATES = ("active", "published", "orphan")
# The note a user delete marks its rows with (the store's delete transaction writes it; W46b: one definition).
USER_DELETED_NOTE = "deleted by the user"


class UnsafePath(RuntimeError):
    """A path the reclaimer must not touch (outside a managed area, or a link)."""


@dataclass(frozen=True)
class Holds:
    """What must survive this run: asset id -> holders, and staging written by in-flight jobs."""

    assets: Mapping[str, Sequence[str]] = field(default_factory=dict)
    inflight_staging: frozenset[str] = frozenset()


@dataclass
class _Entry:
    asset_id: str | None  # None: a stray file (upload temp) or a trash entry, no asset row
    kind: str  # bundle | staging | upload | stray | trash
    area: str
    name: str
    path: Path
    bytes: int
    order: int  # revision for ordering (oldest first); never an eligibility criterion
    row: dict[str, Any] | None = None
    link: bool = False


def _order_of(name: str, row: dict[str, Any] | None) -> int:
    if row is not None and row.get("revision") is not None:
        return int(row["revision"])
    match = _JOB_RE.match(name)
    return int(match.group(2)) if match else 0


def _media_id(asset_id: str) -> str:
    return asset_id.partition(":")[2]


def tree_bytes(path: Path) -> int:
    """Bytes of the files under ``path`` (links are not followed and count as 0)."""
    try:
        if os.path.islink(path) or Path(path).is_junction():
            return 0
        if not os.path.isdir(path):
            return os.stat(path).st_size
    except OSError:
        return 0
    total = 0
    stack = [str(path)]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as entries:
                for entry in entries:
                    try:
                        if entry.is_symlink() or entry.is_junction():
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(entry.path)
                        else:
                            total += entry.stat(follow_symlinks=False).st_size
                    except OSError:
                        continue
        except OSError:
            continue
    return total


class MediaReclaimer:
    def __init__(
        self, media_root: Path, store: Any, *, ceiling_bytes: int = CEILING_BYTES, headroom_bytes: int | None = None
    ) -> None:
        self.root = Path(os.path.realpath(media_root))
        self.store = store
        self.ceiling_bytes = int(ceiling_bytes)
        self.headroom_bytes = None if headroom_bytes is None else int(headroom_bytes)
        self.dirs = {name: self.root / name for name in (*AREAS, TRASH)}
        self.dirs[TRASH].mkdir(parents=True, exist_ok=True)
        for name, directory in self.dirs.items():
            # A managed area must be a real directory exactly where it is expected: a junction or
            # symlink here would redirect removals outside the tree, so the reclaimer refuses it.
            if not directory.is_dir() or Path(os.path.realpath(directory)) != directory:
                raise UnsafePath(f"managed media area {name!r} is not a plain directory under {self.root}")
        self.hidden: frozenset[str] = frozenset()  # media ids no longer served (retiring/deleted)
        self.runs = 0
        self.reclaimed_total = {"count": 0, "bytes": 0}

    @property
    def target_bytes(self) -> int:
        headroom = self.ceiling_bytes // HEADROOM_DIVISOR if self.headroom_bytes is None else self.headroom_bytes
        return max(0, self.ceiling_bytes - headroom)

    # -- path safety -------------------------------------------------------------------------

    def checked(self, path: Path, area: str) -> Path:
        """``path`` if it is a direct, non-link child of the managed ``area``; else UnsafePath."""
        base = self.dirs.get(area)
        p = Path(path)
        if base is None:
            raise UnsafePath(f"{area!r} is not a managed media area")
        if p.parent != base or p.name in ("", ".", "..") or not p.name.strip("."):
            raise UnsafePath(f"{p} is not a direct child of {base}")
        if os.path.islink(p) or p.is_junction():
            raise UnsafePath(f"{p} is a link; the reclaimer never follows or removes links' targets")
        real = Path(os.path.realpath(p))
        if real.parent != base or real.name != p.name:
            raise UnsafePath(f"{p} resolves outside {base}")
        return real

    def asset_of(self, path: str | Path) -> str | None:
        """The asset a managed file belongs to (``bundle:``, ``upload:``, ``staging:``), else ``None``."""
        real = Path(os.path.realpath(path))
        for area, kind in (("published", "bundle"), ("staging", "staging")):
            base = self.dirs[area]
            if real != base and real.is_relative_to(base):
                return f"{kind}:{real.relative_to(base).parts[0]}"
        match = _UPLOAD_FILE_RE.match(real.name)
        if real.parent == self.dirs["uploads"] and match:
            return f"upload:{match.group(1)}"
        return None

    def _delete_tree(self, top: Path) -> list[str]:
        """Delete a trash entry; links inside are removed as links, never followed."""
        top = self.checked(top, TRASH)
        errors: list[str] = []

        def note(exc: OSError) -> None:
            errors.append(f"{type(exc).__name__} (WinError {getattr(exc, 'winerror', None)})")

        if not top.is_dir():
            try:
                top.unlink()
            except FileNotFoundError:
                pass
            except OSError as exc:
                note(exc)
            return errors

        def remove_dir(directory: str) -> None:
            try:
                with os.scandir(directory) as entries:
                    children = list(entries)
            except OSError as exc:
                note(exc)
                return
            for entry in children:
                try:
                    if entry.is_junction() or (entry.is_symlink() and entry.is_dir()):
                        os.rmdir(entry.path)  # removes the link itself
                    elif entry.is_symlink():
                        os.unlink(entry.path)
                    elif entry.is_dir(follow_symlinks=False):
                        remove_dir(entry.path)
                    else:
                        os.unlink(entry.path)
                except FileNotFoundError:
                    continue
                except OSError as exc:
                    note(exc)
            try:
                os.rmdir(directory)
            except FileNotFoundError:
                pass
            except OSError as exc:
                note(exc)

        remove_dir(str(top))
        return errors

    def remove(self, entry_path: Path, area: str, *, label: str) -> tuple[str, str | None, str | None]:
        """Retire one direct child of ``area``: ``(outcome, trash name, detail)``.

        ``outcome`` is ``deleted`` (gone), ``trashed`` (renamed into trash/, its deletion is
        incomplete and will be retried) or ``deferred`` (still in place: an open handle).
        """
        safe = self.checked(entry_path, area)
        if area == TRASH:
            target = safe
        else:
            target = self.dirs[TRASH] / f"{label}-{uuid.uuid4().hex[:8]}"
            try:
                os.rename(safe, target)
            except FileNotFoundError:
                return "deleted", None, "already gone"
            except OSError as exc:
                if is_transient_lock(exc):
                    return "deferred", None, f"open handle (WinError {exc.winerror}); retried later"
                return "deferred", None, f"{type(exc).__name__}: {exc}"[:300]
        errors = self._delete_tree(target)
        if errors and target.exists():
            return "trashed", target.name, f"deletion incomplete: {'; '.join(errors[:3])}; retried later"
        return "deleted", None, None

    # -- inventory -----------------------------------------------------------------------------

    def _scan(self, rows: Mapping[str, dict[str, Any]]) -> list[_Entry]:
        entries: list[_Entry] = []
        for area in (*AREAS, TRASH):
            base = self.dirs[area]
            try:
                with os.scandir(base) as found:
                    children = sorted(found, key=lambda e: e.name)
            except FileNotFoundError:
                continue
            for child in children:
                path = base / child.name
                link = child.is_symlink() or child.is_junction()
                if area == TRASH:
                    asset_id, kind = None, "trash"
                elif area == "uploads":
                    match = _UPLOAD_FILE_RE.match(child.name)
                    asset_id, kind = (f"upload:{match.group(1)}", "upload") if match else (None, "stray")
                else:
                    kind = "bundle" if area == "published" else "staging"
                    asset_id = f"{kind}:{child.name}"
                row = rows.get(asset_id) if asset_id else None
                size = 0 if link else tree_bytes(path)
                entries.append(_Entry(asset_id, kind, area, child.name, path, size, _order_of(child.name, row),
                                      row, link))  # fmt: skip
        return entries

    # -- one run ---------------------------------------------------------------------------------

    def run(self, holds: Holds, *, trigger: str, startup: bool = False) -> dict[str, Any]:
        started = time.perf_counter()
        rows = {row["id"]: row for row in self.store.assets()}
        entries = self._scan(rows)
        before = sum(e.bytes for e in entries)
        on_disk = {e.asset_id for e in entries if e.asset_id}
        changes: list[dict[str, Any]] = []

        # Journal consistency: rows that say "on disk" but are not (assets <-> disk).
        missing = []
        trash_names = {e.name for e in entries if e.kind == "trash"}
        in_trash: dict[str, dict[str, Any]] = {}  # trash entry name -> the retiring row it belongs to
        for asset_id, row in rows.items():
            state, path = row["state"], row["path"]
            trashed = path.startswith(f"{TRASH}/")
            if state in _LIVE_STATES and asset_id not in on_disk:
                missing.append(asset_id)
                changes.append({**row, "state": "deleted", "note": "missing on disk at reconciliation"})
            elif state == "retiring" and trashed and path[len(TRASH) + 1 :] in trash_names:
                in_trash[path[len(TRASH) + 1 :]] = row
            elif state == "retiring" and (trashed or asset_id not in on_disk):
                changes.append({**row, "state": "deleted"})  # its removal completed before a stop
        for e in entries:
            if e.kind == "trash":
                e.row = in_trash.get(e.name)
        untracked = sorted(e.asset_id for e in entries if e.asset_id and e.row is None and e.kind != "upload")
        self.store.update_assets(changes)
        changes = []

        protected: dict[str, list[str]] = {}
        always: list[_Entry] = []
        candidates: list[_Entry] = []
        refused: list[dict[str, str]] = []
        for e in entries:
            reasons = list(holds.assets.get(e.asset_id, ())) if e.asset_id else []
            if e.kind == "staging" and e.name in holds.inflight_staging:
                reasons.append("in-flight job")
            if not startup and e.kind == "stray":
                reasons.append("upload in progress")
            if not startup and e.kind == "upload" and e.row is None:
                reasons.append("upload in progress (no epoch yet)")
            if not startup and e.kind == "bundle" and e.row is None:
                reasons.append("published but not committed (startup recovery adopts or reports it)")
            if e.link:
                refused.append({"entry": f"{e.area}/{e.name}", "reason": "a link; never followed or removed"})
                continue
            if reasons:
                protected[e.asset_id or f"{e.area}/{e.name}"] = reasons
                continue
            state = None if e.row is None else e.row["state"]
            if e.kind in ("trash", "staging", "stray") or state in (None, "orphan", "retiring", "deleted"):
                always.append(e)
            else:
                candidates.append(e)  # committed history: a published bundle or an earlier epoch's upload

        reclaimed: list[str] = []
        reclaimed_bytes = 0
        deferred: list[dict[str, str]] = []
        current = before

        def retire(e: _Entry, why: str) -> bool:
            nonlocal current, reclaimed_bytes
            label = f"{e.area}-{e.name}"[:120]
            if e.asset_id is not None:
                self.hidden = self.hidden | {_media_id(e.asset_id)}
                self.store.update_assets([{"id": e.asset_id, "kind": e.kind, "path": f"{e.area}/{e.name}",
                                           "state": "retiring", "bytes": e.bytes, "note": why}])  # fmt: skip
            try:
                outcome, trash_name, detail = self.remove(e.path, e.area, label=label)
            except UnsafePath as exc:
                refused.append({"entry": f"{e.area}/{e.name}", "reason": str(exc)[:300]})
                return False
            if e.kind == "trash" and e.row is not None and outcome == "deleted":
                changes.append({**e.row, "state": "deleted"})
            if e.asset_id is not None:
                if outcome == "deleted":
                    changes.append({"id": e.asset_id, "kind": e.kind, "path": f"{e.area}/{e.name}", "state": "deleted",
                                    "bytes": e.bytes, "note": why})  # fmt: skip
                else:
                    path = f"{TRASH}/{trash_name}" if trash_name else f"{e.area}/{e.name}"
                    changes.append({"id": e.asset_id, "kind": e.kind, "path": path, "state": "retiring",
                                    "bytes": e.bytes, "note": f"{why}; {detail}"})  # fmt: skip
            if outcome == "deleted":
                current -= e.bytes
                reclaimed_bytes += e.bytes
                reclaimed.append(e.asset_id or f"{e.area}/{e.name}")
                return True
            if outcome == "trashed":
                left = tree_bytes(self.dirs[TRASH] / trash_name) if trash_name else e.bytes
                current -= e.bytes - left
                reclaimed_bytes += e.bytes - left
            deferred.append({"entry": e.asset_id or f"{e.area}/{e.name}", "reason": detail or outcome})
            return False

        for e in always:
            if e.kind == "trash":
                why = "trash"
            elif e.kind == "staging":
                why = "superseded staging (no in-flight job writes it)"
            elif e.kind == "stray":
                why = "upload temp file of a stopped process"
            elif e.row is not None and e.row["state"] == "retiring":
                user = str(e.row.get("note") or "").startswith(USER_DELETED_NOTE)
                why = USER_DELETED_NOTE if user else "retry of a deferred removal"
            else:
                why = "orphan (no scene record or epoch refers to it)"
            retire(e, why)
        target = self.target_bytes
        for e in sorted(candidates, key=lambda c: (c.order, c.name)):
            if current <= target:
                break
            retire(e, f"above {target} B (ceiling {self.ceiling_bytes} B minus headroom); oldest unreferenced first")
        self.store.update_assets(changes)

        final_rows = self.store.assets()
        self.hidden = frozenset(_media_id(r["id"]) for r in final_rows if r["state"] in ("retiring", "deleted"))
        self.runs += 1
        self.reclaimed_total["count"] += len(reclaimed)
        self.reclaimed_total["bytes"] += reclaimed_bytes
        areas = {area: {"count": 0, "bytes": 0} for area in (*AREAS, TRASH)}
        for e in entries:
            areas[e.area]["count"] += 1
            areas[e.area]["bytes"] += e.bytes
        return {
            "trigger": trigger,
            "startup": startup,
            "ceiling_bytes": self.ceiling_bytes,
            "target_bytes": target,
            "managed_bytes_before": before,
            "managed_bytes": current,
            "over_ceiling": current > self.ceiling_bytes,
            "areas_before": areas,
            "reclaimed": {"count": len(reclaimed), "bytes": reclaimed_bytes, "first": reclaimed[:REPORT_LIMIT]},
            "deferred": deferred[:REPORT_LIMIT],
            "deferred_count": len(deferred),
            "refused": refused[:REPORT_LIMIT],
            "protected": {k: v for k, v in list(sorted(protected.items()))[:REPORT_LIMIT]},
            "protected_count": len(protected),
            "journal": {
                "rows": len(final_rows),
                "states": {s: sum(1 for r in final_rows if r["state"] == s)
                           for s in ("active", "published", "orphan", "retiring", "deleted")},
                "missing_on_disk_repaired": missing[:REPORT_LIMIT],
                "missing_on_disk_count": len(missing),
                "untracked_on_disk": untracked[:REPORT_LIMIT],
            },  # fmt: skip
            "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 1),
        }
