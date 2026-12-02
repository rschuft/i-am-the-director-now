---
status: accepted
date: 2026-11-18
decision-makers: the project owner
---

# Media is kept by references and leases, never by age

## Context and Problem Statement

Every segment adds files. A player, the director, a render or an export may be reading a file at any moment. What may
be removed, and when? And what stops the files from filling the drive?

## Decision Drivers

* Never remove a file something is using or a scene still has. The project owner (W85, 2026-12-02): "When you are at
  the cap, stop creating new segments, do not remove the beginning of the movie." Asked what should bound the scenes:
  "Disk space only".
* Leftovers nobody has (a stopped render's files, half-written files, orphans) must not pile up.
* Removal must be safe against links, crashes and Windows open handles.
* The drive must not be filled by new segments.

## Considered Options

* Eligibility from references: server holds, browser leases and committed history under a ceiling (chosen first; the
  ceiling was removed by W85).
* Eligibility from age or a fixed count: excluded ("never infer file eligibility from age alone").
* W85: what bounds the scenes. (a) A size ceiling that removes other scenes' media, oldest first (until W85): it
  removed the beginning of a movie the user went back to. (b) A ceiling that stops new segments: the owner asked why a
  cap at all. (c) The drive's free space only (chosen).

## Decision Outcome

Chosen: eligibility from references, with no ceiling, and new work stopped at a free-space margin.

* **Kept until the user deletes it.** Committed history - every scene's segments and takes, its starting picture, its
  reference pictures and the end pictures its segments were made with - is never removed by the app, held or not,
  however much the scenes take. The current scene's holds and browser leases still protect what is in use. (An export
  stays what it was: a temporary file for its download, outside the reclaimer's areas.)
* **Removed automatically:** leftovers the user never had (superseded staging, orphans, deferred removals, a stopped
  render's files) and media the user deleted, which goes at once unless a lease or a running job holds it: then as
  soon as that ends.
* **One reclaimer.** The scene runtime runs it after publishes and scene changes, at startup and on a timer, with the
  current holds. Removal is journaled, goes through a same-volume rename into `trash\`, never follows a link, never
  leaves the managed areas, and retries when a handle is open. The model store, the database, configuration and logs
  are outside the tree. The browser leases what it shows with a heartbeat; leases are journaled and expire on their
  own.
* **New segments stop at a free-space margin** (`application/free_space.py`). Work that writes new media - a
  direction's render, a redo, a Retry, a scene start, the storyboard's video - is refused in plain words (the free
  space, and "Delete scenes in Settings > Storage to make room") while the drive that holds the media tree would keep
  less than 2.25 GiB: the largest segment the app can write (1.25 GiB: a 1536x896, 20 s segment whose noise-worst
  video at the encoder's settings measured 473.8 MiB, held twice while it is packaged, with its anchor and a redo's
  tail guides; the module states the derivation) plus a 1 GiB floor (the downloads' `DISK_MARGIN_BYTES`). It is
  checked at submission, again before each render starts (a direction that waited while the drive filled never reaches
  the GPU) and before each publish: a segment that would leave the drive below the floor is not kept, its revision
  fails with those words, the scene stays as it was and its staging is removed as a leftover. A free space that cannot
  be read stops nothing. Settings > Storage shows the drive's free space and where new segments stop.

Amended by X1 (2026-11-24): media the user deletes goes at once unless a lease or a running job holds it.

Amended by W46b (2026-11-29): a run is two steps. The plan runs inside the scene runtime's lock: it takes the holds,
reconciles the journal, chooses what goes and marks each chosen entry `retiring` and hidden (never served again). The
renames and deletes run after the lock is released, on the `scene-gc` thread, one run at a time (a run due meanwhile is
planned, with the holds of that moment, when the outstanding one ends). The mark is the journal the removal needs: a
crash between the mark and the removal leaves `retiring` rows, which the next run removes as it retries a deferred
removal. Nothing held when the plan is made is in it, and nothing can hold it afterwards: a plan marks only leftovers
and what the user deleted (whose scene rows went in the delete's transaction), and a browser lease is not taken on
hidden media (a holder renews what it already held). A `deleted` row whose entry is gone and whose ids the database's
id floors cover is purged, so the journal stays bounded.

Amended by ADR 0032 (W83, 2026-12-02): the holds follow the scene being edited, which the user can make an earlier
scene again.

Amended by W85 (2026-12-02, the project owner's decision above): the internal ceiling (2 GiB) and its removal of
earlier scenes' media "under pressure, oldest first" are gone, and with them what W83 added only because the ceiling
could remove part of a scene (a marked entry counting as gone for a continued scene, the notes and the count of
segments "removed to save space"); new work stops at the free-space margin instead.

Amended by W86 (2026-12-02, ADR 0033): the pictures a scene prepares (its end pictures not sent yet, an edit's result
not used yet, its storyboard's pictures, the next new scene's starting picture) are kept by their scene's storyboard row
until the user removes them, and the end picture of a direction not made into a segment (a failed, cleared or stopped
one) until its History entry or scene is deleted; the keyframe collector removes only drafts nothing holds. They need no
free-space rule: the margin is for segments.

### Consequences

* Good: the user's scenes are never shortened behind their back; a scene that is continued comes back whole.
* Good: a crash mid-removal converges at the next run.
* Good (W46b): a reader never waits on the disk for a reclaim.
* Good (W85): the drive is not filled by new segments: the app refuses them first, in plain words, before any GPU work.
* Bad (W85): the scenes grow until the user deletes some; on a nearly full drive nothing new is made until they do.
* Bad (W46b): right after a publish, its run's removals may still be under way; a test that looks at the disk waits for
  them (`SceneRuntime.wait_reclaimed`), as `collect_media`, `delete` and `playback_release` do.
* Bad: every kind of work that reads media must register a hold; one that does not is unprotected against a delete.
* Bad (W85): the margin is a bound for the largest segment, not a measure of the next one; a drive filled by another
  program between the checks is caught at the publish, after the render's GPU time.

### Confirmation

`tests/unit/test_media_gc.py` (committed history stays however large the tree is; every scene's media stays through
publishes, a continue, a collection and a restart), `tests/unit/test_free_space.py` (each refusal and its words, the
check before the render and before the publish, Settings > Storage's line, the doctor's headroom),
`tests/contract/test_browser_free_space.py` (the page at 1280 and 390 px), `tests/unit/test_storage_words.py` (no page
text, server text or user document speaks of a ceiling), `tests/contract/test_delete_media.py`,
`tests/unit/test_delete.py`, `tests/unit/test_reclaim_outside_lock.py` (the plan and its mark, a crash between the mark
and the removal or inside it, a lease asked after the plan, a reader during a blocked removal, the purge and the id
floors).

## More Information

* Authority: `docs/architecture.html` "Non-negotiable contracts" (Storage), "Continuous playback and kept storage",
  "Deleting scenes, segments and history", "Settings > Storage"; `AGENTS.md` ("Never discard active or leased media").
* Code: `media/gc.py` (`MediaReclaimer.plan`, `act`), `media/leases.py`, `media/trees.py` (`remove_tree`),
  `application/runtime_media.py` (`_holds`, `_collect`, `_reclaim_pending`, `wait_reclaimed`, `check_free_space`,
  `disk_space`), `application/free_space.py`, `application/runtime_jobs.py` (`_gpu_step`, `_publish`),
  `web/src/playback/leases.ts`, `web/src/Storage.tsx`.
* Commits: `ec50733` (leases, S07, 2026-11-18), `ca461e0` (S12, 2026-11-18), `9c5b2a5` (X1, 2026-11-24); `5d84878` (W46b,
  2026-11-29); W85 (2026-12-02).
