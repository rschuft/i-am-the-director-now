---
status: accepted
date: 2026-12-02
decision-makers: the project owner
---

# A scene's prepared pictures stay with it until the user removes them

## Context and Problem Statement

The project owner (W86): "It would be good to be able to keep the storyboard images or end images and resume where we
left off if the partial state is workable still, unless the user decides to clear the image/images/storyboard
contents." Until W86 an end picture made for the next direction, or for the next new scene's opening, was kept by the
page alone (a per-launch "the page holds it" set): leaving the scene, a restart, closing a panel or a new scene let it
go, and the page itself sent the deletes. An end picture of a direction that failed, or that was cleared by leaving its
scene or by Stop, was kept only while its scene was the live one, so a Retry after continuing away and back rendered
without it (a defect W83 exposed). A finished Fit or Generate picture of the starting-image panel was the runner's
preview, removed when the panel closed. Where are these pictures kept, until when, and who removes them?

## Decision Drivers

* The user's pictures are the user's: only the user's own action removes one.
* One durable home, already restored with its scene (ADR 0032): the scene's storyboard row; no schema change.
* A picture just made is never collected before its home is saved.
* No change to any request sent to the image model or the video worker: a kept picture builds the job a new one built.

## Considered Options

* (a) The storyboard row names every prepared picture: its starting picture, its beats' pictures, and one JSON key for
  the end picture being prepared for the next direction (in the next new scene's row: the opening's) (chosen).
* (b) Each draft's `keyframe.json` names its scene: the collector would read every draft's file on every run.
* (c) A `preferences` key, a new table or column, or a new row scope: more places for one fact, and a schema change.

## Decision Outcome

Chosen: (a).

* **Where.** A scene's prepared pictures are named by its storyboard row (`scene:<epoch>`, and `new` for the next new
  scene; `domain/storyboard.py`). The row gains one key, `end_picture` (`domain/storyboard.py` `PLACE`), shaped like a
  beat without words: the picture in use (`keyframe`), an image-model edit's result not used yet (`result`) and how the
  last edit was asked (`asked`). Unknown keys were always kept on read, and the row goes in its scene's delete, so no
  schema change is needed.
* **Every way of making a picture places it.** An upload or a picked frame becomes its place's picture in use at once;
  an edit's picture, and a Generate picture (kept by its job when it is made, `keep_generated`), is its place's unused
  result (Use makes it the one in use); a picture asked from a storyboard beat's card joins that beat's pictures
  instead (`beat`). A draft is released to the collector only once its row is saved (`application/runtime_keyframes.py`
  `_new_draft`). No route deletes a picture any more, and no picture is left as a job's result.
* **What the collector keeps.** Every draft a row names; every draft a direction record names that was not made into a
  segment, in any scene, read from the keyframe column alone (`persistence/store.py` `unmade_keyframe_drafts`): a
  failed direction keeps its end picture, and so does one cleared by Stop or by leaving its scene, until its History
  entry or its scene is deleted (ruling C3; a Retry renders toward it, as the first render would have); the base of a
  running edit; a draft just stored and not placed yet. The per-launch "the page holds it" set is gone. The collector
  reads them in that order, so a draft moving from one holder to the next is always seen in one.
* **What the user clears.** Remove; replacing a picture (Change, Use another, Redo replaces the unused result);
  deleting its beat once Undo is gone, clearing the storyboard (its beats and starting picture; the end-picture place
  stays), deleting its History entry, its segment or its scene; Delete history (the next new scene's pictures stay);
  sending it (the place empties: the direction's record holds the picture, and an unused result beside it goes with
  the send, ruling C6); starting the scene it was prepared for. **Not a clear:** leaving a scene, a new scene start,
  closing a panel or the page, a restart, a crash, Stop, a failed or stopped picture, changed model picks. A scene
  change lets no draft go; previews go as before. Amended by ADR 0034 (W87, 2026-12-03): a changed picture LoRA (an
  actor's picture LoRA retrained, another one bound, its strength changed, none any more) is not a clear either, as
  for changed model picks: a picture made before it changed stays workable, with no note, and nothing is made again
  by itself (Remake makes it with the LoRAs of now).
* **An edit already running when its scene is left** (ruling C2): it finishes and its picture is kept in its place
  (the left scene's end-picture place, or its beat), shown when the user comes back. An edit still waiting for the GPU
  lane is dropped, as before. ADR 0024's discard of such a picture is amended.
* **The page** reads each place from the server (`GET /api/keyframes/place`) when it shows it, after each change and
  whenever a place changed anywhere (the display-only event `pictures.changed` and `pictures_seq` in `GET /api/state`),
  makes every change on the server (`PUT /api/keyframes/place`), and deletes nothing by itself. The edit panel reopens
  with its last request and its unused result. A restart, another tab or a closed panel shows the same.
* **The next new scene's starting picture** (ruling C4): a finished Fit or Generate picture of the starting-image panel
  becomes the `new` row's `start` (the storyboard's starting picture) before its job says it is done; only the made
  picture is kept, with its record (the panel's other inputs stay the page's, except Generate's words and actors, read
  from that record). It survives closing the panel and a restart; Start scene starts from it (`POST /api/seed`
  `start_picture`; the scene's first frame is that picture, the same SHA-256); Remove clears it
  (`POST /api/storyboard/start/remove`).

* **Workable or undone, by lineage** (W86b, slice 3; `domain/storyboard.py` `undone`). Computed when a view is built,
  never stored (Undo of a beat delete brings pictures back). A picture is workable when its own file verifies at the
  scene's size and its source, if it has one, is still held by the storyboard and workable itself, down the chain. Its
  source is the picture its place started from when the storyboard's own request made it: an earlier beat's picture,
  the next new scene's starting picture, or a frame of the scene's last segment (that segment is recorded with the
  picture; older pictures without it stay untracked). An upload, a picked frame, a generated picture and an edit asked
  from a card have none. An earlier picture or the starting picture counts as deleted when no place of the storyboard
  holds it; a segment's frame when the scene no longer has that segment. A source only replaced (still in its beat's
  history) keeps W44's mark (Remake or Keep it). **Undone:** asked for and never finished (stopped when its scene was
  left, failed, cut off by a close or a crash), unless a usable picture stays in the place; its own file missing,
  changed or of another size; its source deleted. What a beat starts from skips undone pictures.
* **Made again, never resumed.** One action, Remake, on the card and on the bar: a beat's request again from what it
  starts from now (its words; its "Ends on" when that was written for those words, the user's own included, else the
  director writes it), the bar's recorded edit (its description and base, resolved now), each with a new seed, the
  image-model files chosen now and the scene's size. Nothing starts by itself: a continue, a restart or opening a
  panel starts no edit, no director call and no early image-model load.
* **Make the video with an undone end picture** (ruling C1, the project owner's decision): its confirmation names the
  beats whose end picture is undone, for every reason; the user goes back to remake them, or goes on, and those beats
  are made without an end picture, their request byte for byte what a beat that never had one sends
  (`without_undone`). Start again sends them without it too, and says so (`bare`). This replaces W66's hold-back of a
  beat whose end picture was gone or of another size (ADR 0022): only a picture still being made holds a beat back.

### Consequences

* Good: what the user prepared is there after a continue, a restart or in another tab, until the user removes it.
* Good: a Retry after leaving and coming back renders toward its end picture.
* Bad: pictures of failed, cleared or stopped directions take disk space until their History entry or scene is deleted.
* Good: an undone picture says why where it is, and one action makes it again; a video is never held back by one.
* Bad: the lineage is read on every view (each held picture's record once); a storyboard holds a few dozen at most.

### Confirmation

`tests/unit/test_kept_pictures.py` (the places, the keep rule, each clear, C2, C6, the order that keeps a new draft, the
API), `tests/unit/test_kept_start.py` (C4: a restart, Start scene's SHA-256, Remove, the worker's request byte for byte),
`tests/unit/test_keyframes.py::test_keyframes_live_as_long_as_their_direction_and_their_segment`,
`tests/unit/test_continue_scene.py::test_a_continue_keeps_the_next_new_scenes_drafts_and_previews_and_lets_the_left_scenes_go`,
`tests/unit/test_supersede_stop.py::test_a_running_end_picture_of_the_replaced_scene_finishes_and_its_picture_is_kept_in_its_place`,
`tests/contract/test_browser_kept_pictures.py` (the page at 1280 and 390 px: a picture and an unused edit across a
continue, a restart and a second tab, then sent; no delete request at any step),
`tests/unit/test_supersede_stop.py::test_the_replaced_scenes_storyboard_pictures_stop_and_the_new_scenes_storyboard_goes_on`,
`tests/contract/test_browser_start_image.py::test_a_made_starting_picture_is_kept_when_the_panel_closes_and_after_a_restart_and_remove_clears_it`,
`web/src/startRules.test.ts`; W86b: `tests/unit/test_undone_pictures.py` (the lineage rule, a deleted segment, Remake,
the user's "Ends on", nothing starts by itself, C1 and its request byte for byte, the event),
`tests/unit/test_start_again_storyboard.py::test_an_undone_end_picture_is_left_out_not_held_back`,
`tests/unit/test_start_images.py::test_a_generate_picture_for_a_storyboard_beat_joins_that_beats_pictures_when_it_is_made`,
`tests/contract/test_browser_undone_pictures.py` (the card's and the bar's Remake, the confirmation, an edit's result
in view, a second tab live, an ended job's first view), `web/src/storyboardRules.test.ts`, `web/src/keyframeRules.test.ts`;
W87: `tests/unit/test_undone_pictures.py::test_a_picture_made_before_its_actors_picture_lora_changed_stays_workable_without_a_note`.

## More Information

* Authority: the project owner's request (W86), his decision C1 and the supervisor's rulings C2, C3, C4 and C6;
  `docs/architecture.html`
  "Keyframe directions", "Storyboard". It amends ADR 0011, ADR 0021, ADR 0022, ADR 0024 and ADR 0032.
* Code: `domain/storyboard.py` (`PLACE`, `place_of`, `drafts_of`, `join_picture`), `application/runtime_keyframes.py`
  (`Place`, `_new_draft`, `_named_drafts`, `_prune_keyframes`, `_stop_replaced_keyframe_work`),
  `application/runtime_storyboard.py` (`_place_draft`, `_empty_place`, `end_picture_view`, `use_end_picture`,
  `keep_start_image`, `kept_start`, `_workable`, `_check_beats`), `imagegen/start_jobs.py` (`keep`, `kept`),
  `persistence/store.py` (`unmade_keyframe_drafts`), `web/src/usePlace.ts`, `web/src/storyboardRules.ts`
  (`UNDONE_LINES`, `undoneToSend`, `makeVideoConfirm`), `web/src/keyframeRules.ts` (`placeUndone`).
* W86 (2026-12-02); W86b, slice 3 and C1 (2026-12-02).
