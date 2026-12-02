---
status: accepted
date: 2026-12-02
decision-makers: the project owner
---

# Another scene can be continued; one scene is edited at a time

## Context and Problem Statement

Until W83 only the newest scene could be directed: an earlier scene was view-only (watched and exported, never
continued), and a restart resumed the latest scene. The project owner approved letting the user go back to an earlier
scene and continue directing it. The coordinator owns one live scene (ADR 0006), a new starting picture stops the work
of the scene it replaces (ADR 0024), and recovery already restores one scene's committed state at a restart (S10). How
does the user continue another scene, what comes back with it, what happens to the scene that is left, and what does a
restart resume?

## Decision Drivers

* Still one live epoch, one GPU transaction and one director call at a time (ADR 0006); the coordinator stays pure.
* Continuing a scene restores exactly what a restart restores; nothing in flight is ever resumed.
* The user's explicit action decides which scene is edited; playback (watching another scene, play from here) never
  does.
* A refused continue changes nothing: the current scene, its models and the pending picks stay as they were.
* No schema change, no worker or protocol change.

## Considered Options

* (a) One coordinator step that ends the current scene's work and restores the chosen scene from the database, with
  the edited scene stored with the step that changes it (chosen).
* (b) A new coordinator object per scene: event numbers and effect ids would start again, so a late outcome could
  match the wrong effect.
* (c) Several live scenes at once: breaks ADR 0006 and the one-GPU-transaction rule.
* (d) "Continue" as a new scene from the old scene's last frame: not the same scene (no motion carried over, no
  director context, no takes, an export split in two).

## Decision Outcome

Chosen: (a).

* **One scene is edited at a time.** Any scene that opened can be made the edited one again by the user's explicit
  action (`SceneRuntime.continue_scene`; the page's *Continue Scene N*, `POST /api/scenes/{epoch}/continue`);
  playback never switches it. The scene on screen offers it; a confirmation appears only when something stops or
  changes (`GET /api/scenes/{epoch}/continue`: one sentence each), and every open page then shows that scene.
* **What comes back.** The scene's committed state as a restart restores it, by one shared function
  (`persistence/recovery.py` `restored_scene`): its head, active takes, scene description and director context, its
  reference frame (re-derived; none when its bundle does not verify), its reference pictures (re-verified; one missing
  or changed on disk keeps its slot and is left out), its starting picture, mode and size, its storyboard (scope
  `scene:<epoch>`) and its own newest records. W85 (ADR 0011 amended): the app never removes a scene's media by
  itself, so a scene comes back whole; only something outside the app can make a file go missing. Its queue comes back empty (leaving it cleared it); work in flight (an opening, a director call, a
  render) is never resumed.
* **Leaving a scene** ends its work in progress exactly as a new starting picture does (ADR 0024): the render in flight
  stops, its waiting directions are cleared (History keeps their words; the reason is "another scene"), its end pictures
  and previews stop, and its end pictures not sent and its previews go; what is published and what is planned stays
  (storyboard beats read "Planned" again). Work for the next new scene runs on, and its end picture and preview in the
  starting-image panel stay. The coordinator does it in the continue's one step (`SceneResumed`); a render or director
  call of the left scene stays stale, also once the user is back in that scene, so its outcome is discarded. Amended by
  W86 (2026-12-02, ADR 0033): the left scene's end pictures not sent stay in its storyboard row and are there when the
  user comes back (only its previews go), an image-model edit already running finishes and is kept there, and the
  confirmation no longer says that an end picture is let go.
* **Models.** Video-model picks apply when a scene starts, is continued, or is restored at launch: a continue plans the
  pending picks first and adopts them in its accepted step (W66), and a refused continue leaves them pending. The
  scene's opening record (`sessions.model_json`) is never rewritten; each segment records its own bundle. W85
  (Q51): the confirmation's sentence about other model files and History's segment note compare one thing, the model
  files (`scene_model.model_files`: the base model files plus the set of LoRA files; a strength is not a file).
* **Which scenes can be continued.** A scene that opened and whose last segment's bundle verifies on disk.
* **Stored with the step.** Which scene is edited is one `preferences` key (`edited_scene`), written in the transaction
  of the step that changes it (a scene start, a continue, a delete that ends the live scene: 0); a restart resumes it.
  A value naming a scene that no longer exists, or 0, restores none; without the value (an older database) the rule
  before holds (the latest scene, unless a delete ended it).
* **Counters.** Revisions, context revisions, effect ids and event numbers stay monotonic across scenes; nothing may
  assume that the edited scene is the newest (the next new scene is `Coordinator.next_epoch`).
* **Refusals, in plain words.** An exclusive GPU job (a starting image, a training), a storage fault, the app closing,
  a scene that never opened, the current scene, a last segment missing or changed on disk.

Not decided here: rendering for a scene that is not the edited one, and a per-scene queue kept across leaving.

Amended by W85 (2026-12-02): the media cap is gone (ADR 0011 amended: the scenes are kept until the user deletes them,
and new segments stop at a free-space margin), and with it what this record added only because the cap could remove
part of a scene: a reclaimer mark counting as gone for a continued scene (at the check, at a restart's restore and for
the scene's holds), the confirmation's sentences for reference pictures, a starting picture and segments that are
gone, the count of segments "removed to save space" (`GET /api/state` `removed_segments`), and the refusals of the
first segment's redo and of an end picture from a starting picture that was removed. A last segment missing or changed
on disk (only something outside the app can do that) still stops a continue, in those words.

### Consequences

* Good: going back to a scene is one action, with the same guarantees as a restart; the coordinator stays pure and
  single-writer.
* Good: a restart resumes the scene the user was directing, not the newest one.
* Bad: leaving a scene drops its waiting directions; the confirmation names what stops before the switch.
* Bad: one whose opening failed is stranded once left (Start again is offered for the current scene only).

### Confirmation

`tests/unit/test_edited_scene.py` (the stored edited scene and its restart), `tests/unit/test_continue_coordinator.py`
(the coordinator's one step: the stop, the cleared and saved queue, the models, a refused event, a scene that is the
current one again), `tests/unit/test_continue_scene.py` (the runtime: the first rule, "a restart continues the restored
scene on the launch's selection, with a pick made before it"; picks, refusals, the publish window, the GPU place, the
left scene's end pictures and previews, a scene continued whole after any collection, a last segment missing on disk,
a restart after a continue, the length model's "No"), `tests/unit/test_timeline.py` (the routes),
`tests/contract/test_browser_continue.py` (the page at 1280 and 390 px: continue, direct, switch back with the
confirmation, restart, a scene continued whole, one that cannot be), the page's
rules in `web/src/continueRules.test.ts` and `web/src/model.test.ts` (the player's reset, then its sync).

## More Information

* Authority: the project owner's approval (W83); `docs/architecture.html` "Timeline: scenes, pause, play from here and
  export", "Recovery". It amends ADR 0011, ADR 0013, ADR 0014, ADR 0022 and ADR 0024.
* Code: `domain/types.py` (`SceneResumed`, `Step.edited`), `domain/coordinator.py` (`_on_resumed`, `_check_restored`,
  `next_epoch`), `application/runtime_seed.py` (`continue_scene`, `_continuable`), `application/runtime_media.py`
  (`_holds`), `persistence/recovery.py` (`restored_scene`, `verified_head`), `persistence/store.py` (`save_step`,
  `live_epoch`, `EDITED_SCENE_KEY`).
* W83 (2026-12-02); W85 (2026-12-02).
