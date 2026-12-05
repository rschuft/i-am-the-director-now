# HTTP API

The page talks to the app through this loopback HTTP API. It is documented for scripts and tools; the
contracts are in [the architecture](architecture.html).

A refusal is JSON with its reason as `detail`, in plain words. Two refusals always have the same words, and the app's
log has the details: `422` for a request that does not fit its route (for example broken JSON, an unknown or missing
field, or a value of the wrong type), and `500` for an unexpected error. A name in an address that cannot name a file
answers `404`, like a missing file.

| Route | Purpose |
|---|---|
| `POST /api/seed` | Multipart `image` plus an optional `seed_prompt` (and `direct=true` to send it to LTX as typed). Image only = the image is the first scene (literal anchor); with a seed prompt, an opening action renders from it first. Starts a new scene at the size chosen in Settings; returns `epoch` and `revision`. An optional `frame` JSON part `{"x", "y", "w", "h"}` (the image's pixels, the scene's shape) says where to cut the image; without it the cut is placed around the faces. W41: a `keyframe` part (a keyframe draft id) is the opening's end keyframe; a `start_image` part (a Fit or Generate job id) replaces `image`; W42: `storyboard=new` starts the next new scene's storyboard (its picture, beat 1's words and keyframe); W86b (ruling C1): with it, beats whose end picture is undone answer `409` naming them unless `without_undone=true`, the user's go-on: they are then sent without one. W86: a `start_picture` part (the kept starting picture's id, the next new scene's storyboard `start` made by Fit or Generate) replaces `image`: the scene's first frame is that picture, with its record, and it leaves the next new scene's row; a scene started from the panel empties the opening's end-picture place (`GET /api/keyframes/place?scope=new`). |
| `GET /api/page-rules` | The rules the page checks before it sends, from the code that enforces them: `references` (`max_references`, `max_subjects`, `label_chars`) and `cast` (`trigger_pattern`, `buckets`, `min_box_side`, `upscale_side`); the page starts with the same values until they load. W59: `director`: `default_on` (whether its switch starts on when the user never chose: `false` below 39.4 GiB of RAM) with `off_note` and `on_note` (the line beside it on such a PC, else `null`); the page has no default of its own and waits for this answer. |
| `GET /api/uploads/limits` | The size the page reduces each kind of image to before sending it (`start.cover`, `reference.long_side`, `cast.long_side`) and the server's per-image limits (`bytes`, `pixels`); see *Big images*. |
| `POST /api/seed/frame` | Multipart `image`: where it would be cut for the next scene (`box`, `axis`, `faces`, `reason`: `faces` or `center`, and `note`). Nothing is kept. |
| `/api/references` | The current scene's reference images: `GET`; `POST` multipart `image`, `label` (optional: blank is named "Person N" / "Background"; the same label is the same person), `role` (`subject` or `background`) and `face_only` (`true`/`false`, default off: a subject added with its Face & hair switch on; on for a background: `409`) adds one; `PATCH /api/references/{id}` JSON `{"label", "role"}`; `PUT /api/references/{id}/image` multipart `image` replaces the image; `DELETE /api/references/{id}`; `PUT /api/references/order` JSON `{"order": [ids]}`; `PUT /api/references/{id}/person` JSON `{"face": n}` (a face found in the picture) or `{"box": {x, y, w, h}}` (drawn, in the picture's pixels) chooses the person the picture is for (409 with the reason: no such face, a background, an actor); `PUT /api/references/{id}/lora` JSON `{"lora": <a loaded identity LoRA's id> | null}` binds (or unbinds) an identity LoRA; `PUT /api/references/{id}/face-only` JSON `{"on": true}` sets a subject's Face & hair switch (an actor's too; the page's name for `face_only`). Each slot carries `person`: the `faces` found, the `face` picked, the person `box`, the face crop's `head` box, `hint`, `face_only` and `uses` (`picture`, `person` or `face`: what the slot uses). `POST /api/seed` also takes up to five `reference` images with a `references` JSON part `[{"label": "Anna", "role": "subject", "face_only": true}]` (`face_only` optional: the scene starts with that subject's Face & hair switch on, as if switched on at once; a picture with no face found keeps it on, its `uses` then `picture` or `person`). A change applies from the next segment. |
| `/api/cast` | The cast: `GET` (actors, photos, boxes, crops, captions, caption progress); `POST /api/cast/actors` `{"name"}`; `PATCH /api/cast/actors/{id}` `{"name", "trigger", "lora", "lora_training"}`; `DELETE` it (and the LoRAs the app trained for it: removed at once, or hidden and removed when a render lets go of the file); `POST /api/cast/actors/{id}/photos` multipart `image`; `PUT /api/cast/photos/{id}/box` `{"face": n}` or `{"box": {x, y, w, h}}`, plus `framing` (`head`/`body`) and `orientation` (`landscape`/`portrait`); `PATCH /api/cast/photos/{id}` `{"caption", "view"}`; `POST .../caption` drafts again; `DELETE` a photo. `GET /cast/{actor}/{file}` serves a photo or crop. `POST /api/references/actor` `{"actor", "face_only"}` fills a subject of the current scene (`face_only` optional: with Face & hair on); `POST /api/seed` takes a `cast` part (a JSON list of actor ids) and a `cast_face_only` part (those of them that start with Face & hair on; an id not in `cast`: `422`). `POST /api/cast/actors/{id}/train` trains the actor's identity LoRAs, the video LoRA then the picture LoRA (W87; 202; 409 with the reason when it cannot start); with `{"picture_only": true}` it trains the picture LoRA alone, for an actor who has a video LoRA ("Train the picture LoRA"); `POST /api/cast/training/cancel` cancels it; `GET /api/cast` carries `training` (the running job, with `part` `video` or `picture` and `then`, the part the same press trains next; each actor's last video LoRA job in `last` and last picture LoRA job in `last_picture`; `picture`: whether Train trains the picture LoRA too) and each actor's `training_set` and `picture_training_result` (what their picture LoRA learned: the loss and the with/without pair, two pictures); `PUT /api/cast/training/backgrounds` `{"mode": "keep" | "grey" | "varied" | "mask" | "face"}` sets the photos' background setting for every training (`face`: Face and hair only; while it is set, `training.face_plans` gives each actor's photos it leaves out and why, and Train answers 409 when fewer than 8 are left); `GET /api/state` carries `renders_paused` while a LoRA trains. `PUT /api/cast/actors/{id}/lora-reference` `{"photo_id"}` makes a cropped photo the reference image of the actor's LoRA (each actor carries `lora_reference`, `scene_image`, `can_join`); `GET /api/cast` carries `orphan_loras` and `POST /api/cast/loras/{id}/restore` recreates the actor of one (`DELETE /api/cast/loras/{id}` with `{}` deletes one for good: removed at once, or hidden and removed when a render lets go of the file; 404 for a LoRA an actor has). W87 (#27): each of `orphan_loras` has a `kind` (`video`, or `picture` for a picture LoRA no actor's `image_lora_id` names) and `restores_with` (the one LoRA of the other kind without an actor trained for the same actor: restore binds both to the one new actor; `null`: none); restoring a picture LoRA whose actor is in the cast answers 409; deleting an actor deletes their picture LoRAs too, current and retired. `PUT /api/cast/generate-photos` `{"mode": "original" | "cutout"}`: whether Generate sends the actors' photos as they are or cut out (W37; the reference sheets and their routes were removed then). W87: each actor carries `image_lora_id` (their picture LoRA for the image model; `null`: none) and, with one, `picture_lora_strength` (its strength control, set with `PUT /api/settings/lora-strength`). |
| `POST /api/scene` | JSON `{"instruction": "...", "direct": false}`: the next direction (kept verbatim, at most 2000 characters; `"direct": true` = director off, sent as typed). Returns its `revision`. Sent before the scene's opening is committed, it waits. |
| `POST /api/scene/queue/remove`, `POST /api/scene/queue/clear` | JSON `{"revision": n}`: take a waiting direction out of the queue (it never renders); `{"reason": "stop"}`: clear every waiting direction (the segment being made still finishes). `POST /api/scene` returns `queue_place`; `GET /api/state` carries `queue` (the waiting entries, the count and cap of 8, the held direction, the last clear). |
| `POST /api/scene/retry` | JSON `{"revision": n}`: make a failed direction again as a new revision, first in line (same words and settings). W17: a directed one asks for the director's model when the launch has none (`409` `models_needed`; `"download": true | false`). |
| `POST /api/scene/start-again` | Open a new scene from the failed opening's image, words and settings (the failed scene stays failed), with its storyboard when it has one (`with_storyboard`): its beats that only went down with the opening are queued behind the new one. `GET /api/state` says which, as `start_again`: the numbers of the `beats` that are sent, those that stay `planned`, the one that is `blocked` (`beat`, `reason`: only a picture still being made holds a beat back) or `null` (`null`: no failed opening, or no storyboard), and W86b `bare`: the beats sent without their end picture, which is undone (ruling C1). |
| `/api/seed/start-image` | Fit and Generate: `POST` starts a picture job (`GET` its state, `GET .../{job_id}/image.png` the picture), `POST .../cancel`, `PUT .../fit-mode` `{"mode": "blurred"}` or `"outpaint"`. W41: a `for` part (`start`, `keyframe` or `opening-keyframe`) says what the picture is for. W86: a starting picture (`for` absent or `start`) is kept as the next new scene's storyboard `start` before its job says it is done (`result` is then `null`; `GET /api/storyboard?scope=new` shows it, `POST /api/storyboard/start/remove` removes it). W86b: a picture for an end picture (`for` `keyframe` or `opening-keyframe`) is kept by its job in that place when it is made, as its result not used yet, or with a `beat` part (a storyboard beat's id) in that beat's pictures; the job's view carries it as `kept` (a keyframe draft's view) and `result` stays `null`: no job leaves a picture behind. W51: while the image model makes the picture offloaded (a card too small for it whole, or too little of it free), the job's `label` says it takes longer. |
| `GET /api/scenes`, `GET /api/scenes/{epoch}`, `GET /api/history`, `POST /api/scenes/{epoch}/export`, `GET /api/exports/{id}` (`/file`) | The scene list (each other scene's `continue`: whether it can be continued, and why not), another scene (watched in the player), the history, and an MP4 export of a scene (a temporary file). W85: each revision carries `model_files` and its scene's `scene_model.files` (the base model files plus the set of LoRA files; `null`: not recorded); History notes a segment whose two differ. A published segment whose video file is no longer in the media folder is counted (`missing`) and skipped (the app never removes one by itself, ADR 0011). |
| `GET /api/scenes/{epoch}/continue`, `POST /api/scenes/{epoch}/continue` | W83 (ADR 0032). `GET`: what continuing the scene would do (`can`, `why`, and `notes`: one sentence for each thing that stops or changes; none: no confirmation is needed); nothing changes. `POST`: make it the scene being directed; the current scene's work in progress stops as a new starting picture stops it. `404` for no such scene, `409` with the reason in plain words (a scene that never opened, its last segment missing or changed on disk, the current scene, a starting image or a training using the GPU, a storage fault, the app closing). |
| `GET /api/settings/storage`, `GET /api/settings/storage/clean/{action}`, `POST /api/settings/storage/clean` | Settings → Storage: W85: `disk`, the media drive's free space (`drive`, `free_bytes`, null when it cannot be read; `margin_bytes`, what a new segment needs free; `low`, refused now; `text`, the page's words; #44: `room_tab`, the sub-tab where scenes are deleted to make room, which the page opens while `low`); what each kind of file takes (`categories`, each with its `tab`; `tabs`); what a clean-up (`training-leftovers`, `retired-loras`, `previews-caches`, `delete-actors`, `delete-history`, `delete-logs`) would remove (`items`, `bytes`, `kept`, `blocked`); and the clean-up itself (`POST` `{"action"}`; `409` with `detail` when it must wait). W28: no category is the settings; the database's history and actor records are `history-records` and `actor-records`, the uploads `uploads`, the migration backups `database-backups`; `delete-history` also removes uploads no scene has, and both deletes give the database's space back (the report's `database`: bytes `before` and `after`). W28b: the app deletes the migration backups itself at a start whose database passed its checks, and `delete-history` deletes any that remain; `delete-actors` also deletes the removed actors' finished training jobs' rows and caption drafts. W87 (#27): the LoRA categories (`trained-loras`, `orphan-loras`, `retired-loras`) and `delete-actors` and `retired-loras` count and remove the picture LoRAs with the video ones. |
| `GET /api/settings/models`, `PUT /api/settings/model-pick`, `POST /api/settings/models/download` | Settings → Models: every model in use, its files and state (W87: the Image group's `actor_pictures` (`title`, `note`) heads the actors' picture LoRAs, rows whose `role` is `actor picture`, each `in use` or `not used` with why, or `off` at strength 0, checked against the model each use loads (Generate's, the image-model pick; the keyframe edits', the first klein found): `used_by` the uses that take it, a note per use that does not, and its `strength_control`); a pick among several candidates or a LoRA switch (`{"key", "choice"}`: a key of up to three Windows names, at most 777 characters, a choice at most 255; W39: a video LoRA's switch is `lora-with:<video model>:<transformer file>:<LoRA>`); S14: `{"model", "download"}` downloads an optional video model file (the official NVFP4 transformer), asking first (`409` `models_needed`). W59: the Video group's `video.recommendation` (a PC with too little memory, else `null`): `text`, and `pick` (`key`, `choice`, `label`; `null`: the download comes first). |
| `PUT /api/settings/lora-strength` | A LoRA's strength set in the app (`{"key": "lora-strength:<model>:<name>", "actor-strength:<actor id>" or (W87) "actor-picture-strength:<actor id>", "value": number or null}`; null is Reset; an actor's picture LoRA strength is kept by actor and 0 fuses nothing): a number from -10 to 10, stored rounded to 3 decimals (0.097 stays 0.097); a value outside the range, or not a number, is refused with 422 (never clamped), a key that names no LoRA (or an actor without such a LoRA) with 409; a video LoRA's from the next segment, an image LoRA's and an actor's picture LoRA's from the next image job. |
| `PUT /api/settings/split-directions` | JSON `{"enabled": true}`: split a direction with several actions into parts (from the next direction). |
| `POST /api/scene/redo` | JSON `{"slot": <the segment's first revision>, "instruction": "...", "direct": false}` (and `download`, below): a new take of that segment of the current scene (the latest: a free new take; an earlier one: start and end kept). `202` with `revision` and `mode` (`latest` or `body`); `404` for no such segment; `409` with the reason when it cannot be made now. `GET /api/state` lists each segment's `takes`. |
| `PUT /api/scene/takes/{slot}` | JSON `{"revision": n}`: play that take of the segment (`409` when it cannot switch now, or for an earlier segment's take that ends elsewhere). |
| `GET /api/state` | The scene's segments in order, the current action and anchor media URLs, preview, rendering status, recent directions, preferences, `queue_wait` (why a queue restored at the launch does not go on: `text`, `action`, the button's words or `null`, and the `question` it asks, as `models_needed`, or `null`: `POST /api/downloads/length` answers either; `null` when the queue goes on), the startup recovery report, the read-only model selection (`diagnostics.models`) and media storage (`diagnostics.media`). W86b: `pictures_seq`, bumped whenever a prepared picture's place changes (the event `pictures.changed` with its `scope`: every open page reads its places again). W45: `storage_fault`, why nothing new can start after a failed database write (until a restart; such submissions answer `409` with it), else `null`. Keyframe edits, storyboard end pictures and previews answer `409` with the reason while another GPU job holds the GPU, and a starting image or a training answers `409` while one of them is in flight or waits. |
| `GET /api/downloads`, `POST /api/downloads/cancel`, `POST /api/downloads/retry`, `POST /api/downloads/detection`, `POST /api/downloads/director` | The app's one model download (W16): its state (`download`: running with the model, bytes, %, what it is for (`operation`, `subject`), still running after its models verified until that operation has started, or how the last one ended; also in `GET /api/state`), *Cancel* (or dismiss), *Retry* after a failure (downloads again, then runs what waited), and the face-detection question's answer `{"download": true | false}` (no: not asked again until the app restarts). Every operation that needs a model that is not on disk answers `409` with `models_needed` (each model with its size and its drive's free space, `text`, `no_text`, `enough_space`) and takes the user's answer as `download` (JSON) or a `download` part (multipart): `true` downloads it and runs the operation after the verification (`202` with `download`, `waiting`), `false` is the no (for a direction or a new scene: the longest segments; for the official transformer: `409`, the scene does not start). It applies to `POST /api/seed`, `POST /api/scene`, `POST /api/scene/redo`, `POST /api/scene/start-again`, `POST /api/scene/retry`, `POST /api/seed/start-image`, `POST /api/keyframes/edit`, `POST /api/storyboard/render` and `POST /api/cast/actors/{id}/train`; a Cast photo or a reference picture added without the face detector, and a crop proposal (`POST /api/seed/frame`, centred with `note` "no face detector is installed"), answer with `models_needed` beside the result (W16b). A queue restored after a restart in a scene that never answered the length question waits: `GET /api/state` carries `length_question` (the question) and `POST /api/downloads/length` `{"download": true | false}` answers it. W17, the director's model (`operation` `director`) when the launch has none: a directed `POST /api/scene`, `/api/scene/redo`, `/api/seed` (words with the director on), `/api/scene/start-again` and `/api/scene/retry` ask (`false`: `409` with a plain reason, nothing sent or started); `POST /api/cast/photos/{id}/caption` asks the same way (`{"download": ...}`); a Cast photo added (or a caption emptied) answers with `models_needed` beside the result, answered by `POST /api/downloads/director` `{"download": true | false}` (no: no caption is drafted until the app restarts); a restored queue's `length_question` names the director too. A yes starts the director on the downloaded model without a restart (`GET /api/director/status` carries `not_downloaded` until then). Train's question (`POST /api/cast/actors/{id}/train`) also lists the training environment (`estimated`: true, `size_text` "about 80 MB") and, except with backgrounds kept, the director's model. |
| `GET /api/settings/hub`, `POST /api/settings/hub/sign-in`, `POST /api/settings/hub/sign-out` | The Hugging Face sign-in (W16c): `signed_in` and the account `name` (never the token); `{"token": "..."}` is checked with Hugging Face and stored by the Hub library's own login (422 in fixed words when it is refused; the body is never echoed or logged). A yes to a download of a gated model is checked first: `409` with `models_needed.access` (`state`: `not_signed_in`, `license` or `network`, `text`, each repository's license `url`) and nothing staged; the same request again is *Check again*. Every question lists `licenses` (each gated repository's license page). `POST /api/seed` (and a direction) of an app started without the LTX-2.5 video model asks for it (`operation` `video`). |
| `PUT /api/settings/segment-length` | JSON `{"longest_s": 2..20, "predict": true}` (either or both): the longest segment in whole seconds and whether each segment's length is predicted from its prompt (W38); from the next segment. `GET /api/settings` carries `segment_length`. |
| `GET /api/settings/tips`, `PUT /api/settings/tips` | Settings → General "Show tips": `{"shown": true}` (W42). |
| `/api/keyframes` | End keyframes (W41): `GET` what the keyframe menu can do now; W86: `GET .../place?scope=scene|new` the end-picture place the server keeps (the current scene's next direction's, or the next new scene's opening's): `keyframe` (the picture in use), `result` (an edit's result not used yet; #149: a picture an edit made names that edit's job in its `made.job`, which the page compares with the job it follows: a 63-bit `seed` is rounded in JavaScript), `asked` (the last edit's `base`, `description`, `keyframe`, `segment`, `segment_frame` and `job`), `epoch`, `size`, W86b `undone` (`keyframe` and `result`: `file` or `source`, each then shown as `null`; `request`: `unfinished`, an edit asked for that never finished); `PUT .../place` `{"scope", "keyframe"}` makes the place's result (or its picture) the one in use, `null` removes it (the picture replaced or removed goes; another id: `409`). Every way below keeps the picture made in its place at once (an upload or a frame: the one in use; an edit, or a Generate picture kept by its job, W86b: the result), or with `beat` (a storyboard beat's id) in that beat's pictures; `POST .../upload` multipart `image` (+ `opening`, W86 `beat`); `POST .../frame` `{"bundle_id" or "preview_id", "frame"}` (a frame of a published segment or of a preview); `POST .../edit` multipart `base` (`keyframe`, `last`, `start` or `frame`), `description`, `keyframe`, `segment` + `segment_frame`, `opening` with the scene-to-be's `image` + `frame` or `start_image` (W86: or `start_picture`, the kept starting picture), `download` (an image-model edit: `202`, a job to poll), #28 `cast` with `opening` (a JSON list of distinct actor ids, the actors chosen in the seed panel: the edit fuses their picture LoRAs; absent: none, as before; with no `opening`, or not such a list: `422`; an actor not in the cast: `404`); `frame` and `edit` take `beat` too; `POST .../preview` multipart `text`, `direct`, `opening` (+ the scene-to-be's picture) or `from_keyframe` (+ `from_label`): a render of the action that is never published (`202`); `GET .../jobs/{id}` (a failed edit's `error` in plain words; W48b2 `error_code` `card_too_small`: the graphics card is too small for the image model even alone and offloaded, and the video worker was not stopped for it; W51 `slow`: the edit loads the image model offloaded on a small card, so it takes longer); `POST .../previews/discard` `{"id"}` (a preview; W86b: no route deletes a picture, the user's Remove is `PUT .../place`); `PUT .../prepare` `{"opening", "cast"?}` (an edit was opened: the image model may load early; #28 `cast`, with `opening` only, the seed panel's actors: the load fuses their picture LoRAs, as that edit does, `[]` none; absent: the current scene's cast, as before); the files `GET /api/keyframes/{id}/keyframe.png`, `/api/keyframes/job/{job_id}/keyframe.png`, `/api/keyframes/previews/{id}/preview.mp4`. `POST /api/scene` `"keyframe"` and `POST /api/seed` `keyframe` send one with the words. |
| `/api/storyboard` | Storyboards (W42, W44): `GET ?scope=new|scene`; `POST .../beats` `{"scope", "text", "keyframe", "after"}`; `PATCH .../beats/{id}` `{"scope", "text"?, "keyframe"?, "keep_picture"?}` (a waiting beat is made anew in its place in line; W44: `keyframe` may be one of the beat's earlier end pictures, `keep_picture` keeps an end picture made from a picture that changed since); W44 `POST .../beats/{id}/picture` `{"scope", "end"?, "again"?, "direct", "download"?}` (#28 `"cast"?`, scope `new` only: the actors chosen in the seed panel, whose picture LoRAs the picture fuses; absent: none, as before; with scope `scene`: `422`; an actor not in the cast: `404`): make the beat's end picture (202; made in the background, the view's `picture` follows it): the director writes its "Ends on" from the picture the beat starts from and its words (`end`: the user's own; `again`: Try again with the beat's "Ends on" as it is; `direct`, the director off: the words), then the image model makes it through the keyframe edit path (the image model and the director's model are asked for first, as `POST /api/keyframes/edit`); `POST .../beats/{id}/duplicate`, `.../delete`, W44 `.../restore` (Undo of the last Delete, until the storyboard's next change), `.../move` (`{"delta": -1 | 1}`), `.../suggest` (the director's movement suggestion); `PUT .../start` multipart `image` + `frame`, or `start_image`: the new scene's starting picture (an image body up to the upload limit since W44); W86 `POST .../start/remove` `{}`: Remove it; `POST .../clear` `{"scope"}` (W86: the row's end-picture place stays); `POST .../render` `{"start"?, "direct", "download"?, "without_undone"?}`: Make the video / Make the video from here of the current scene's storyboard (W86b, ruling C1: a beat whose end picture is undone answers `409` naming it, unless `without_undone`, the user's go-on: then it is sent without one). The new scene's Make the video is `POST /api/seed` with `storyboard=new`. The view adds per beat (W44) `end` (`text`, `origin` director, user or words, `failure`, `current`), `pictures` (the history, each with `current`), `picture` (`state` waiting, describing, making, made or failed; `after`, `loading`, W51 `slow` as the edit job's, `error`, W48b2 `error_code` as the edit job's), `starts_from` (W86b: undone pictures skipped), `stale` (`beat`, `source`, `from_beat`, `from_start`; `null` when undone), W86b `undone` (`unfinished`, `file` or `source`, never stored: by lineage; the `start` has it too), and per storyboard `next_starts_from`, `deleted`, `pictures_available`, `describes` and `video_estimate` (`seconds_per_10s`). |
| `GET /cast/{actor}/{file}`, `GET /lora-references/{lora}/{file}`, `GET /training/jobs/{job}/prepared/{file}`, `GET /training/results/{lora}/{file}` | A Cast photo or crop; a LoRA's reference image; a training job's prepared image; a trained LoRA's sample clip, or a picture LoRA's with/without picture (only the files their records name). |
| `GET /api/events` | Server-sent events of every state change, resumable with `Last-Event-ID` (or `?after=<seq>` from the state). |
| `PATCH /api/preferences` | The render size for the next new scene: `{"width": 768, "height": 448, "fps": 24}` (576x320, 768x448, 1024x576, 1280x704 or 1536x896 at 24 FPS). Saved and restored at the next launch; a running scene keeps its size. |
| `GET /api/settings` | The editable prompts (text, shipped default, edited or not; `outdated` and `outdated_text`: a saved edit written for an earlier reply form, kept and not used; `required`: the reply form's labels an edit must name) and the size choices with their measured action time. |
| `PUT /api/settings/prompts/{id}` | JSON `{"text": "..."}`: save an edit of `director_system` or `appearance_request` (applies from the next direction); 422 when a `director_system` edit lacks the reply form's labels. |
| `POST /api/settings/prompts/{id}/restore` | Back to the shipped text. |
| `POST /api/playback` | Lease heartbeat/release for the media the player holds (kept across restarts until they expire). A heartbeat takes no new lease on media the reclaimer retired; it renews the ones the holder has (W46b). A release waits for the reclaimer run it starts. |
| `GET /api/deletion` | `?kind=scene&epoch=N`, `kind=segment&epoch=N&slot=S` (the segment's first revision), `kind=entry&revision=R` (a history entry or take) or `kind=all`: what that delete would remove, without changing anything (counts, `files`, `bytes`, `in_use`, `exports`, `ends_scene`, and `blocked` with the reason when it cannot be done now). `404` for no such scene, segment or entry; `409` when it cannot be deleted. |
| `DELETE /api/scenes/{epoch}`, `/api/scenes/{epoch}/segments/{slot}`, `/api/history/{revision}`, `/api/scenes` | JSON `{"confirm": true}` (required): delete a scene; a segment and every later one of its scene; a history entry without video or a take that does not play; every scene (keeps the cast, LoRAs, settings and models). Returns what went (`freed`, and `deferred`: files in use, removed when let go; `ended_scene` when the current scene ended). `404` / `409` with the reason, as above; `422` without the confirmation. |
| `GET /media/{id}/{file}`, `GET /media/{id}/{content}/{file}` | Published media and the normalized upload, with HTTP range requests (the second form, with the file's content tag, is the URL the views hand out); `action.fmp4` is a segment's action remuxed for the player's gapless timeline. |
| `GET /api/scene-context`, `GET /api/director/context`, `GET /api/director/status`, `GET /api/health` | Read-only diagnostics; the health check. While the director is not loaded (W59: a very small PC, until its first use) its status has `deferred` (why) and `server_alive: false`. |

Security: only `Host: 127.0.0.1:<port>` or `localhost:<port>` is answered, and a
cross-origin or cross-site request is refused. Every state-changing request (POST, PUT, PATCH, DELETE) needs the
per-launch token cookie that loading `/` sets (HttpOnly, SameSite=Strict); a
script or another tool first loads `/` with a cookie jar. A request refused for a missing
or old token (the app restarted) answers `403` with `"code": "launch_token"`; the page then loads `/`
again. Submissions accept an
`Idempotency-Key` header, so a retried request does not create a second revision; requests with the same key run one
at a time, requests with different keys side by side (W46b).

## Every registered route

Generated from the app's registered routes (`create_app(...).routes`, 2026-11-29; W49 removed `PUT /api/settings/identity-hold` and `PUT /api/settings/tone-hold`; W83 added `GET` and `POST /api/scenes/{epoch}/continue`); the table above describes them. A route added to the app is added here in the same commit.

| Method | Path |
|---|---|
| `GET` | `/` |
| `GET` | `/api/cast` |
| `POST` | `/api/cast/actors` |
| `DELETE` | `/api/cast/actors/{actor_id}` |
| `PATCH` | `/api/cast/actors/{actor_id}` |
| `PUT` | `/api/cast/actors/{actor_id}/lora-reference` |
| `POST` | `/api/cast/actors/{actor_id}/photos` |
| `POST` | `/api/cast/actors/{actor_id}/train` |
| `PUT` | `/api/cast/generate-photos` |
| `DELETE` | `/api/cast/loras/{lora_id}` |
| `POST` | `/api/cast/loras/{lora_id}/restore` |
| `DELETE` | `/api/cast/photos/{photo_id}` |
| `PATCH` | `/api/cast/photos/{photo_id}` |
| `PUT` | `/api/cast/photos/{photo_id}/box` |
| `POST` | `/api/cast/photos/{photo_id}/caption` |
| `PUT` | `/api/cast/training/backgrounds` |
| `POST` | `/api/cast/training/cancel` |
| `GET` | `/api/deletion` |
| `GET` | `/api/director/context` |
| `GET` | `/api/director/status` |
| `GET` | `/api/downloads` |
| `POST` | `/api/downloads/cancel` |
| `POST` | `/api/downloads/detection` |
| `POST` | `/api/downloads/director` |
| `POST` | `/api/downloads/length` |
| `POST` | `/api/downloads/retry` |
| `GET` | `/api/events` |
| `GET` | `/api/exports/{export_id}` |
| `GET` | `/api/exports/{export_id}/file` |
| `GET` | `/api/health` |
| `GET` | `/api/history` |
| `DELETE` | `/api/history/{revision}` |
| `GET` | `/api/keyframes` |
| `POST` | `/api/keyframes/edit` |
| `POST` | `/api/keyframes/frame` |
| `GET` | `/api/keyframes/job/{job_id}/keyframe.png` |
| `GET` | `/api/keyframes/jobs/{job_id}` |
| `GET` | `/api/keyframes/place` |
| `PUT` | `/api/keyframes/place` |
| `PUT` | `/api/keyframes/prepare` |
| `POST` | `/api/keyframes/preview` |
| `POST` | `/api/keyframes/previews/discard` |
| `GET` | `/api/keyframes/previews/{preview_id}/preview.mp4` |
| `POST` | `/api/keyframes/upload` |
| `GET` | `/api/keyframes/{draft_id}/keyframe.png` |
| `GET` | `/api/page-rules` |
| `POST` | `/api/playback` |
| `PATCH` | `/api/preferences` |
| `GET` | `/api/references` |
| `POST` | `/api/references` |
| `POST` | `/api/references/actor` |
| `PUT` | `/api/references/order` |
| `DELETE` | `/api/references/{ref_id}` |
| `PATCH` | `/api/references/{ref_id}` |
| `PUT` | `/api/references/{ref_id}/face-only` |
| `PUT` | `/api/references/{ref_id}/image` |
| `PUT` | `/api/references/{ref_id}/lora` |
| `PUT` | `/api/references/{ref_id}/person` |
| `POST` | `/api/scene` |
| `GET` | `/api/scene-context` |
| `POST` | `/api/scene/queue/clear` |
| `POST` | `/api/scene/queue/remove` |
| `POST` | `/api/scene/redo` |
| `POST` | `/api/scene/retry` |
| `POST` | `/api/scene/start-again` |
| `PUT` | `/api/scene/takes/{slot}` |
| `DELETE` | `/api/scenes` |
| `GET` | `/api/scenes` |
| `DELETE` | `/api/scenes/{epoch}` |
| `GET` | `/api/scenes/{epoch}` |
| `GET` | `/api/scenes/{epoch}/continue` |
| `POST` | `/api/scenes/{epoch}/continue` |
| `POST` | `/api/scenes/{epoch}/export` |
| `DELETE` | `/api/scenes/{epoch}/segments/{slot}` |
| `POST` | `/api/seed` |
| `POST` | `/api/seed/frame` |
| `GET` | `/api/seed/start-image` |
| `POST` | `/api/seed/start-image` |
| `POST` | `/api/seed/start-image/cancel` |
| `PUT` | `/api/seed/start-image/fit-mode` |
| `GET` | `/api/seed/start-image/{job_id}/image.png` |
| `GET` | `/api/settings` |
| `GET` | `/api/settings/hub` |
| `POST` | `/api/settings/hub/sign-in` |
| `POST` | `/api/settings/hub/sign-out` |
| `PUT` | `/api/settings/lora-strength` |
| `PUT` | `/api/settings/model-pick` |
| `GET` | `/api/settings/models` |
| `POST` | `/api/settings/models/download` |
| `PUT` | `/api/settings/prompts/{prompt_id}` |
| `POST` | `/api/settings/prompts/{prompt_id}/restore` |
| `PUT` | `/api/settings/segment-length` |
| `PUT` | `/api/settings/split-directions` |
| `GET` | `/api/settings/storage` |
| `POST` | `/api/settings/storage/clean` |
| `GET` | `/api/settings/storage/clean/{action}` |
| `GET` | `/api/settings/tips` |
| `PUT` | `/api/settings/tips` |
| `GET` | `/api/state` |
| `GET` | `/api/storyboard` |
| `POST` | `/api/storyboard/beats` |
| `PATCH` | `/api/storyboard/beats/{beat}` |
| `POST` | `/api/storyboard/beats/{beat}/delete` |
| `POST` | `/api/storyboard/beats/{beat}/duplicate` |
| `POST` | `/api/storyboard/beats/{beat}/move` |
| `POST` | `/api/storyboard/beats/{beat}/picture` |
| `POST` | `/api/storyboard/beats/{beat}/restore` |
| `POST` | `/api/storyboard/beats/{beat}/suggest` |
| `POST` | `/api/storyboard/clear` |
| `POST` | `/api/storyboard/render` |
| `PUT` | `/api/storyboard/start` |
| `POST` | `/api/storyboard/start/remove` |
| `GET` | `/api/uploads/limits` |
| `GET` | `/cast/{actor_id}/{file_name}` |
| `GET` | `/favicon.ico` |
| `GET` | `/favicon.svg` |
| `GET` | `/lora-references/{lora_id}/{file_name}` |
| `GET` | `/media/{media_id}/{content}/{file_name}` |
| `GET` | `/media/{media_id}/{file_name}` |
| `GET` | `/training/jobs/{job_id}/prepared/{file_name}` |
| `GET` | `/training/results/{lora_id}/{file_name}` |
