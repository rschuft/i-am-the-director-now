---
status: accepted
date: 2026-11-18
decision-makers: the project owner
---

# Media is kept by references and leases, never by age

## Context and Problem Statement

Every segment adds files, and disk use must stay bounded. A player, the director, a render or an export may be
reading a file at any moment. What may be removed, and when?

## Decision Drivers

* Never remove a file something is using or the scene still needs.
* Generated media must not grow without bound.
* Removal must be safe against links, crashes and Windows open handles.

## Considered Options

* Eligibility from references: server holds, browser leases and committed history under a ceiling (chosen).
* Eligibility from age or a fixed count: excluded ("never infer file eligibility from age alone").

## Decision Outcome

Chosen: the managed media tree has an internal ceiling (2 GiB). The scene runtime runs one reclaimer inside its
critical section after publishes and scene changes, at startup and on a timer, with the current holds. Kept: anything
held or leased, in-flight staging, and every segment and take of the current scene, whatever it adds up to. Always
reclaimed: superseded staging, orphans, deferred removals. Reclaimed under pressure only: earlier scenes' media,
oldest first. The browser leases what it shows with a heartbeat; leases are journaled and expire on their own.
Removal is journaled, goes through a same-volume rename into `trash\`, never follows a link, never leaves the managed
areas, and retries when a handle is open. The model store, the database, configuration and logs are outside the tree.

Amended by X1 (2026-11-24): media the user deletes goes at once unless a lease or a running job holds it.

Amended by W46b (2026-11-29): a run is two steps. The plan runs inside the scene runtime's lock: it takes the holds,
reconciles the journal, chooses what goes and marks each chosen entry `retiring` and hidden (never served again). The
renames and deletes run after the lock is released, on the `scene-gc` thread, one run at a time (a run due meanwhile is
planned, with the holds of that moment, when the outstanding one ends). The mark is the journal the removal needs: a
crash between the mark and the removal leaves `retiring` rows, which the next run removes as it retries a deferred
removal. Nothing held when the plan is made is in it, and nothing can hold it afterwards: the scene holds only its own
media and new media, and a browser lease is not taken on hidden media (a holder renews what it already held). A
`deleted` row whose entry is gone and whose ids the database's id floors cover is purged, so the journal stays bounded.

### Consequences

* Good: a long session plateaus on disk while the scene on screen stays whole and replayable.
* Good: a crash mid-removal converges at the next run.
* Good (W46b): a reader never waits on the disk for a reclaim.
* Bad (W46b): right after a publish, its run's removals may still be under way; a test that looks at the disk waits for
  them (`SceneRuntime.wait_reclaimed`), as `collect_media`, `delete` and `playback_release` do.
* Bad: a current scene larger than the ceiling is kept whole; the page reports it instead of trimming it.
* Bad: every kind of work that reads media must register a hold; one that does not is unprotected.

### Confirmation

`tests/unit/test_media_gc.py`, `tests/contract/test_delete_media.py`, `tests/unit/test_delete.py`,
`tests/unit/test_reclaim_outside_lock.py` (the plan and its mark, a crash between the mark and the removal or inside
it, a lease asked after the plan, a reader during a blocked removal, the purge and the id floors).

## More Information

* Authority: `docs/architecture.html` "Non-negotiable contracts" (Storage), "Continuous playback and bounded storage",
  "Deleting scenes, segments and history (X1)", slice S12; `AGENTS.md` ("Never discard active or leased media").
* Code: `media/gc.py` (`MediaReclaimer.plan`, `act`), `media/leases.py`, `media/trees.py` (`remove_tree`),
  `application/runtime_media.py` (`_holds`, `_collect`, `_reclaim_pending`, `wait_reclaimed`),
  `web/src/playback/leases.ts`.
* Commits: `4eaa201` (leases, S07, 2026-11-18), `31abc1d` (S12, 2026-11-18), `e7edb40` (X1, 2026-11-24); `b1b46d6` (W46b,
  2026-11-29).
