"""Media in use and reclaimed: playback leases, the media reclaimer and its holds."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import i_am_the_director_now.domain.references as refs
from i_am_the_director_now.media.gc import Holds, tree_bytes
from i_am_the_director_now.media.leases import Lease, asset_for_media, iso_utc
from i_am_the_director_now.persistence.store import USER_DELETED_NOTE


class MediaMixin:
    """Leases and reclaims media for :class:`~.runtime_core.SceneRuntime`."""

    # -- playback leases and media reclaim (S12; persisted through the single writer) -------

    def playback_heartbeat(self, holder: str, media: Sequence[str], ttl_s: float) -> list[Lease]:
        """Renew ``holder``'s browser leases (journaled; raises ValueError over the limits)."""
        with self._lock:
            self._check_open()
            held = self.leases.heartbeat(holder, media, ttl_s)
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
            if self._deleted_pending:  # deleted media a lease kept goes as soon as the lease ends
                self._collect("lease released")
                self._deleted_pending = self._still_retiring(self._deleted_pending)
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
        """Run the reclaimer now (normally it runs after publishes/epoch changes and on a timer)."""
        with self._lock:
            if self._closed:
                return None
            return self._collect(trigger)

    def media_status(self) -> dict[str, Any]:
        """Diagnostics: the managed media tree, the startup reconciliation and the last run."""
        return {
            "ceiling_bytes": self.reclaimer.ceiling_bytes,
            "target_bytes": self.reclaimer.target_bytes,
            "runs": self.reclaimer.runs,
            "reclaimed_total": dict(self.reclaimer.reclaimed_total),
            "leases": {"browser_assets": len(self.leases.leased_assets()), "startup": self.lease_reconciliation},
            "startup": self.gc_startup,
            "last": self.gc_last,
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

        def hold(role: str, path_or_asset: str | None, *, asset: bool = False) -> None:
            if not path_or_asset:
                return
            asset_id = path_or_asset if asset else self.reclaimer.asset_of(path_or_asset)
            if asset_id is None:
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

    def _collect(self, trigger: str, *, startup: bool = False) -> dict[str, Any] | None:
        """One reclaimer run inside the critical section (the caller holds the lock)."""
        try:
            holders, staging, server = self._holds()
            if tuple(server) != self._server_holds:
                self.store.save_server_holds(server)
                self._server_holds = tuple(server)
            report = self.reclaimer.run(Holds(holders, frozenset(staging)), trigger=trigger, startup=startup)
            report["scene"] = self._scene_media()
            # A segment's end still (an earlier build's) and its keyframe live as long as its media (bundle or
            # staging), or its job runs; W41's drafts, previews and work folders by their own rules.
            active = self.snapshot().active
            live = {*staging, *([] if active is None else [active.job_id])}
            report["hold_stills_removed"] = len(self._hold_stills.prune(live))
            report["keyframes_removed"] = self._prune_keyframes(live)
        except Exception as exc:  # noqa: BLE001 - a reclaimer defect never stops the scene; surfaced
            self.faults.append(f"media reclaimer ({trigger}): {type(exc).__name__}: {exc}"[:1000])
            return None
        self.gc_last = report
        return report

    def _scene_media(self) -> dict[str, Any]:
        """How much the current scene holds; one above the cap stays complete and is reported."""
        bundles = self.scene_bundle_ids()
        scene_bytes = sum(tree_bytes(self.media.published_root / bundle_id) for bundle_id in bundles)
        over = scene_bytes > self.reclaimer.ceiling_bytes
        if over and not self._scene_over_ceiling:
            logging.getLogger("i_am_the_director_now.media").warning(
                "the current scene holds %d bytes in %d segments, above the %d byte media cap; "
                "every segment is kept so that the whole scene stays playable",
                scene_bytes, len(bundles), self.reclaimer.ceiling_bytes,
            )  # fmt: skip
        self._scene_over_ceiling = over
        return {"bundles": len(bundles), "bytes": scene_bytes, "ceiling_bytes": self.reclaimer.ceiling_bytes,
                "over_ceiling": over}  # fmt: skip

    def _gc_loop(self, interval_s: float) -> None:
        while not self._gc_stop.wait(interval_s):
            with self._lock:
                if self._closed:
                    return
                self._collect("timer")
                if self._deleted_pending:
                    self._deleted_pending = self._still_retiring(self._deleted_pending)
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
        finish = getattr(getattr(self, "training", None), "finish_deletes", None)
        if finish is None:
            return
        try:
            removed, _ = finish()
        except Exception as exc:  # noqa: BLE001 - retried at the next tick and at the next start
            self.faults.append(f"deleting trained LoRAs: {type(exc).__name__}: {exc}"[:1000])
            return
        if removed:
            logging.getLogger("i_am_the_director_now.media").info("deleted %d trained LoRA folder(s) let go",
                                                                   len(removed))  # fmt: skip
