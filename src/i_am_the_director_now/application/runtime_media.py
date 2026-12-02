"""Media in use and reclaimed: playback leases, the media reclaimer and its holds.

W46b (F4): a reclaimer run is planned inside the runtime's lock and carried out after it. The plan (the holds, the
journal's reconciliation, the choice, every chosen entry marked ``retiring`` and hidden) is made where the run is due,
inside the critical section, so it sees the step just committed; the renames and deletes run on the ``scene-gc`` thread
with the lock released, so a reader (``snapshot()``, ``GET /api/state``) never waits on them. One run is outstanding at
a time: a run due meanwhile is planned again, with the holds of that moment, when the outstanding one ends. The plan's
mark is the journal the removal needs: a crash between the mark and the removal leaves ``retiring`` rows, which the
next run (at the latest the startup run) removes, exactly as it retries a deferred removal. Nothing held when the plan
is made is in it, and nothing can newly hold what it marked: the scene's holds leave out what a plan marked (W83, ADR
0032: a continued scene may own marked media, which counts as gone and goes), and a browser lease is not taken on hidden
media (a holder keeps renewing what it already held).
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import i_am_the_director_now.domain.references as refs
from i_am_the_director_now.media.gc import USER_DELETED_NOTE, Holds, ReclaimPlan, tree_bytes
from i_am_the_director_now.media.leases import Lease, asset_for_media, iso_utc


# The holds of the current scene's own media (W83: none of them keeps what a plan marked).
_SCENE_ROLES = frozenset({"head", "scene", "take", "head-anchor", "reference", "epoch-upload", "reference-image",
                          "a0"})


class MediaMixin:
    """Leases and reclaims media for :class:`~.runtime_core.SceneRuntime`."""

    # -- playback leases and media reclaim (S12; persisted through the single writer) -------

    def playback_heartbeat(self, holder: str, media: Sequence[str], ttl_s: float) -> list[Lease]:
        """Renew ``holder``'s browser leases (journaled; raises ValueError over the limits)."""
        with self._lock:
            self._check_open()
            # W46b (F4): no new lease on media the reclaimer retired (never served again; a planned removal may be
            # under way); a holder that already held it renews it, and keeps it.
            held = self.leases.heartbeat(holder, media, ttl_s, refuse=lambda m: self.media_hidden(m.partition("/")[0]))
            # W45 (F4): an unchanged set whose stored deadlines are still more than half a TTL away is not written
            # again (a heartbeat comes every 10 s per tab; the journal only has to outlive a crash).
            last = self._lease_journal.get(holder)
            ids = frozenset(lease.media_id for lease in held)
            if last is not None and last[0] == ids and last[1] - self.leases.now() > ttl_s / 2:
                return held
            self._journal_leases(holder, held)
            return held

    def playback_release(self, holder: str, media: Sequence[str] | None = None) -> list[Lease]:
        with self._lock:
            self._check_open()
            held = self.leases.release(holder, media)
            self._journal_leases(holder, held)
            due = bool(self._deleted_pending)
            if due:  # deleted media a lease kept goes as soon as the lease ends
                self._collect("lease released")
        if due:
            self.wait_reclaimed()
        return held

    def scene_media_ids(self) -> set[str]:
        """W45 (F7): the current scene's bundle ids (every take of every segment) and upload ids (its starting image,
        its references): what the media library's caches never evict."""
        snap = self.snapshot()
        if not snap.epoch:
            return set()
        ids = set(self.store.epoch_take_bundles(snap.epoch))
        uploads = [snap.preview.path] if snap.preview is not None else []
        uploads += [r.path for r in snap.references]
        ids |= {Path(p).stem for p in uploads if p}
        return ids

    def _journal_leases(self, holder: str, held: Sequence[Lease]) -> None:
        rows = [(lease.media_id, asset_for_media(lease.media_id) or "", iso_utc(lease.deadline)) for lease in held]
        self.store.save_browser_leases(holder, rows, iso_utc(self.leases.now()))
        if held:
            self._lease_journal[holder] = (frozenset(lease.media_id for lease in held),
                                           min(lease.deadline for lease in held))  # fmt: skip
        else:
            self._lease_journal.pop(holder, None)

    def media_hidden(self, media_id: str) -> bool:
        """True for media the reclaimer retired (never served, even while a removal is deferred)."""
        return media_id in self.reclaimer.hidden

    def collect_media(self, trigger: str = "manual") -> dict[str, Any] | None:
        """Run the reclaimer now (normally it runs after publishes/epoch changes and on a timer) and wait for it; its
        report (None: closed, or the run failed: see ``faults``)."""
        with self._lock:
            if self._closed:
                return None
            ran = self.reclaimer.runs
            self._collect(trigger)
        if not self.wait_reclaimed():
            return None
        with self._lock:
            return self.gc_last if self.reclaimer.runs > ran else None

    def wait_reclaimed(self, timeout_s: float = 120.0) -> bool:
        """Block until no reclaimer run is outstanding (the completion signal of the removals the last plans chose);
        False on timeout. It waits on the runtime's condition, which releases the lock meanwhile (also when the
        caller holds it)."""
        with self._changed:
            return self._changed.wait_for(lambda: self._reclaim is None and self._reclaim_due is None, timeout_s)

    def media_status(self) -> dict[str, Any]:
        """Diagnostics: the managed media tree, the startup reconciliation and the last run."""
        return {
            "ceiling_bytes": self.reclaimer.ceiling_bytes,
            "target_bytes": self.reclaimer.target_bytes,
            "runs": self.reclaimer.runs,
            "reclaimed_total": dict(self.reclaimer.reclaimed_total),
            "leases": {"browser_assets": len(self.leases.leased_assets()), "startup": self.lease_reconciliation},
            "startup": _shown(self.gc_startup),
            "last": _shown(self.gc_last),
            "scene": None if self.gc_last is None else self.gc_last.get("scene"),
        }

    def _still_retiring(self, assets: set[str]) -> set[str]:
        return {row["id"] for row in self.store.assets("retiring") if row["id"] in assets
                and str(row.get("note") or "").startswith(USER_DELETED_NOTE)}  # fmt: skip

    def _holds(self) -> tuple[dict[str, list[str]], set[str], list[tuple[str, str]]]:
        """Browser leases + server holds: (asset -> holders, in-flight staging, server rows)."""
        snap = self.snapshot()
        server: list[tuple[str, str]] = []
        staging: set[str] = set()
        # W83: what a plan marked counts as gone for the scene's own holds (a continued scene may own it; held, it would
        # stay hidden and never served); a running job's inputs and a lease keep theirs.
        marked = {row["id"] for row in self.store.assets() if row["state"] in ("retiring", "deleted")}

        def hold(role: str, path_or_asset: str | None, *, asset: bool = False) -> None:
            if not path_or_asset:
                return
            asset_id = path_or_asset if asset else self.reclaimer.asset_of(path_or_asset)
            if asset_id is None:
                return
            if role in _SCENE_ROLES and asset_id in marked:
                return
            if asset_id.startswith("staging:"):
                staging.add(asset_id.partition(":")[2])
            server.append((f"server:{role}", asset_id))

        if snap.head_bundle_id:
            hold("head", f"bundle:{snap.head_bundle_id}", asset=True)
        if snap.epoch:
            # Every segment of the current scene stays, whatever it adds up to, so that
            # the scene can be replayed from its first segment (Repeat scene). So does every other take
            # of its segments (the history lists them and can switch back to any of them).
            active = set(self.store.epoch_bundles(snap.epoch))
            for bundle_id in self.store.epoch_take_bundles(snap.epoch):
                hold("scene" if bundle_id in active else "take", f"bundle:{bundle_id}", asset=True)
        if snap.head_anchor is not None:
            hold("head-anchor", snap.head_anchor.path)
        if snap.reference_anchor is not None:
            hold("reference", snap.reference_anchor.path)  # the scene's reference frame
        if snap.preview is not None:
            hold("epoch-upload", snap.preview.path)  # the current epoch's starting image (preview / literal A0)
        for reference in snap.references:  # the scene's reference images, for the scene's life
            if reference.status != refs.STATUS_MISSING:
                hold("reference-image", reference.path)
            for crop in reference.person.crops() if reference.person is not None else ():
                hold("reference-image", crop.path)  # the person and face crops of its pick
        if snap.epoch:
            opening = self.store.epoch_opening_bundle(snap.epoch)
            if opening:
                hold("a0", f"bundle:{opening}", asset=True)  # the current epoch's canonical A0 bundle
        if snap.active is not None:
            hold("job", f"staging:{snap.active.job_id}", asset=True)
        for role, paths in self._effect_inputs.values():
            for path in paths:
                hold(role, path)
        holders: dict[str, list[str]] = {}
        for asset_id, browsers in self.leases.leased_assets().items():
            holders.setdefault(asset_id, []).extend(browsers)
        for holder, asset_id in server:
            if holder not in holders.setdefault(asset_id, []):
                holders[asset_id].append(holder)
        return holders, staging, sorted(set(server))

    def _collect(self, trigger: str) -> None:
        """A reclaimer run is due (the caller holds the lock): plan it now and wake the ``scene-gc`` thread, which
        removes what it chose after the lock is released; while a run is outstanding, plan this one when it ends."""
        if self._reclaim is not None:
            self._reclaim_due = trigger
            return
        self._reclaim = self._plan_reclaim(trigger)
        if self._reclaim is not None:
            self._gc_wake.set()

    def _plan_reclaim(self, trigger: str, *, startup: bool = False) -> _Reclaim | None:
        """Plan one reclaimer run inside the critical section (the caller holds the lock): the holds, the plan and
        its mark (``MediaReclaimer.plan``)."""
        try:
            holders, staging, server = self._holds()
            if tuple(server) != self._server_holds:
                self.store.save_server_holds(server)
                self._server_holds = tuple(server)
            plan = self.reclaimer.plan(Holds(holders, frozenset(staging)), trigger=trigger, startup=startup,
                                       floors=self.store.id_floors())  # fmt: skip
            return _Reclaim(plan, self.scene_bundle_ids())
        except Exception as exc:  # noqa: BLE001 - a reclaimer defect never stops the scene; surfaced
            self.faults.append(f"media reclaimer ({trigger}): {type(exc).__name__}: {exc}"[:1000])
            return None

    def _act_reclaim(self, run: _Reclaim) -> dict[str, Any] | None:
        """Carry out a planned run with the lock released (on ``scene-gc``, or the startup run in the constructor)."""
        try:
            report = self.reclaimer.act(run.plan)
            report["scene"] = self._scene_media(run.scene_bundles)
            return report
        except Exception as exc:  # noqa: BLE001 - the plan's rows stay retiring: the next run retries them
            self._fault(f"media reclaimer ({run.plan.trigger}): {type(exc).__name__}: {exc}"[:1000])
            return None

    def _end_reclaim(self, report: dict[str, Any] | None) -> None:
        """A run's removals are done (the caller holds the lock): record its report, and prune what lives as long as
        the media it belongs to, as the run left it: a segment's keyframe stays while its bundle or staging is there
        or its job runs; W41's drafts, previews and work folders by their own rules."""
        try:
            _, staging, _ = self._holds()
            active = self.snapshot().active
            live = {*staging, *([] if active is None else [active.job_id])}
            pruned = {"keyframes_removed": self._prune_keyframes(live)}
        except Exception as exc:  # noqa: BLE001 - a reclaimer defect never stops the scene; surfaced
            self.faults.append(f"media reclaimer (prune): {type(exc).__name__}: {exc}"[:1000])
            pruned = {}
        if report is not None:
            report.update(pruned)
            self.gc_last = report
            self._scene_over_ceiling = report["scene"]["over_ceiling"]
        if self._deleted_pending:
            self._deleted_pending = self._still_retiring(self._deleted_pending)

    def _reclaim_pending(self) -> None:
        """On ``scene-gc``: carry out the outstanding run, then (inside the lock) record it and plan the one due
        meanwhile, until none is left."""
        while True:
            with self._lock:
                run = self._reclaim
            if run is None:
                return
            report = self._act_reclaim(run)
            with self._changed:
                self._end_reclaim(report)
                due, self._reclaim_due = self._reclaim_due, None
                self._reclaim = None if due is None or self._closed else self._plan_reclaim(due)
                self._changed.notify_all()

    def _scene_media(self, bundles: Sequence[str]) -> dict[str, Any]:
        """How much the current scene holds (``bundles``: its segments when the run was planned); one above the cap
        stays complete and is reported."""
        scene_bytes = sum(tree_bytes(self.media.published_root / bundle_id) for bundle_id in bundles)
        over = scene_bytes > self.reclaimer.ceiling_bytes
        if over and not self._scene_over_ceiling:
            logging.getLogger("i_am_the_director_now.media").warning(
                "the current scene holds %d bytes in %d segments, above the %d byte media cap; "
                "every segment is kept so that the whole scene stays playable",
                scene_bytes, len(bundles), self.reclaimer.ceiling_bytes,
            )  # fmt: skip
        return {"bundles": len(bundles), "bytes": scene_bytes, "ceiling_bytes": self.reclaimer.ceiling_bytes,
                "over_ceiling": over}  # fmt: skip

    def _gc_loop(self, interval_s: float | None) -> None:
        """The ``scene-gc`` thread: the removals of each planned reclaimer run (woken by the plan), and every
        ``interval_s`` (None: no timer) a timer run, the trained LoRAs let go and a compaction asked for earlier. At
        close it finishes the outstanding run and stops."""
        while True:
            woken = self._gc_wake.wait(interval_s)
            self._gc_wake.clear()
            if self._gc_stop.is_set():
                self._reclaim_pending()
                return
            if not woken:
                with self._lock:
                    if self._closed:
                        continue
                    self._collect("timer")
            self._reclaim_pending()
            if not woken:
                self._finish_lora_deletes()
                if self._compact_pending:  # W28: a delete asked for it while something rendered
                    self._compact_later()

    def _compact_later(self) -> None:
        """The database compaction a delete asked for while something rendered, once nothing does (W28). A failure is
        reported, never fatal (retried at the next tick)."""
        try:
            self.compact_database()
        except Exception as exc:  # noqa: BLE001 - the scene goes on; the file only keeps its size
            self.faults.append(f"compacting the database: {type(exc).__name__}: {exc}"[:1000])

    def _finish_lora_deletes(self) -> None:
        """W23: the trained LoRAs deleted while their files were in use go as soon as the files are let go (a render
        or the GPU worker held them); they stay hidden meanwhile. A failure is reported, never fatal."""
        if self.training is None:
            return
        try:
            removed, _ = self.training.finish_deletes()
        except Exception as exc:  # noqa: BLE001 - retried at the next tick and at the next start
            self.faults.append(f"deleting trained LoRAs: {type(exc).__name__}: {exc}"[:1000])
            return
        if removed:
            logging.getLogger("i_am_the_director_now.media").info("deleted %d trained LoRA folder(s) let go",
                                                                   len(removed))  # fmt: skip


def _shown(report: dict[str, Any] | None) -> dict[str, Any] | None:
    """A reclaimer run's report as a response has it: what stays, without the computer's own words for why (the log has
    them)."""
    if report is None:
        return None
    return {**report, **{key: [{"entry": item["entry"]} for item in report.get(key) or ()]
                         for key in ("deferred", "refused")}}  # fmt: skip


class _Reclaim:
    """One planned reclaimer run waiting for its removals: the plan, and the current scene's segments when it was made
    (for the report's scene size)."""

    __slots__ = ("plan", "scene_bundles")

    def __init__(self, plan: ReclaimPlan, scene_bundles: Sequence[str]) -> None:
        self.plan, self.scene_bundles = plan, tuple(scene_bundles)
