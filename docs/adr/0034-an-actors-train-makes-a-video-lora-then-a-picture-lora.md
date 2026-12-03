---
status: accepted
date: 2026-12-03
decision-makers: the project owner
---

# An actor's Train makes a video LoRA, then a picture LoRA

## Context and Problem Statement

Until W87 the Cast trained one identity LoRA per actor, for the video model (LTX-2.5, with Lightricks' `ltx-trainer`).
Pictures (Generate, keyframe edits, storyboard pictures) are made by FLUX.2 [klein] 4B, which knew an actor only from
the photos a job sends it. The project owner (W87): "We should add to the work queue the ability to create a LoRA using
the same Actor images but for the image generation, so the storyboard work can leverage generate and still put the same
characters into play", and "Cast should do both sequentially. If you need a training package or model downloaded,
download it, same with LoRA if needed. Any safe license is approved, but I don't want copy-left or risky licenses." He
also approved a separate "Train the picture LoRA" action. How is the picture LoRA trained, from what, with what memory,
where is it kept, and which pictures use it?

## Decision Drivers

* AGENTS.md: no custom model training except the actors' identity LoRAs, trained with pinned upstream trainers; the
  app owns only the small job around a trainer.
* Downloads: a permissive licence, pinned by repository, revision and SHA-256, asked for first, in the app's folders;
  no second training environment and no new Python package.
* The video LoRA must never be put at risk by the picture LoRA.
* The GPU hand-off rule ("before training, unload VRAM where possible"), the 6 GiB RAM floor and the commit check
  (#72): a trainer's needs are measured, never guessed.
* A picture job without a picture LoRA is byte for byte what it was before.
* The LoRAs trained from the user's cast are private: their folders are guarded, and the image overlay never reads
  them.

## Considered Options

* (a) diffusers' DreamBooth LoRA script for klein, fetched pinned and run unchanged in the existing training
  environment through a small driver, on the klein **base** transformer; one press trains both LoRAs in order
  (chosen).
* (b) A vendored, edited copy of the script: the app would own trainer code. The design's stop condition, had the script
  not run unchanged; it did.
* (c) Training on the distilled transformer the app renders with: the LTX pattern (train on dev, render on distilled)
  and the app's existing use of base-trained klein LoRAs on the distilled model point the other way.
* (d) A separate button only: the project owner asked for both in one press, and for the separate action as well.

## Decision Outcome

Chosen: (a).

* **The trainer.** diffusers' `examples/dreambooth/train_dreambooth_lora_flux2_klein.py` at tag v0.43.0 (commit
  `423ab90580b2847998591669b8326f47b6d14d8b`, Apache-2.0; `components.lock.toml` `[picture_trainer]`), fetched with
  Train's download question into `.local\tools\picture-trainer\<commit>\` and checked against its SHA-256 before each
  run. `training/picture_driver.py` runs it unchanged in the training venv (its own `parse_args` and `main`, in-process)
  with four adaptations at class or module boundaries: the two large loads go through the app's positional loaders
  (nothing mapped, which on Windows would charge whole files to commit), a stand-in `datasets` module gives the script
  its per-picture captions, an `Accelerator` subclass writes each step's loss and time to the job's events, and the
  hand-off check runs before anything loads. The Hub library is offline there, and arguments that upload or validate
  inside the script are refused. pillow-heif, whose Windows wheel bundles LGPL and GPL libraries, is a stand-in module
  and no longer installed.
* **Base and recipe.** The FLUX.2 [klein] base 4B transformer (Apache-2.0, not gated; the pinned bundle
  `flux2-klein-4b-base-transformer`, 7.75 GB) in `.local\models\downloaded\image\flux2-klein-4b\training\transformer\`,
  verified by SHA-256 before each training; the text encoder, VAE, tokenizer and scheduler are the installed model's.
  Recipe `picture-identity-v1` (one recipe, no search): the script's default LoRA targets, rank 32, alpha 32, AdamW 1e-4
  constant, batch 1, BF16, gradient checkpointing, cached latents, 1000 steps, seed 42, at 1344x784 and 784x1344 (one
  megapixel, the Cast's 12:7).
* **One press, two parts** (ruling): Train runs the video LoRA's part, then the picture LoRA's, under one GPU hold,
  each with its own `training_jobs` row and job folder (told apart by the recipe's id). The video part ends completely
  (export, bound, models selected again) before the picture part starts; a video part that fails or is cancelled
  starts no picture part. A picture part that fails, is cancelled or is cut off by the app's close leaves the new video
  LoRA trained, bound and selected, and the actor keeps the picture LoRA they had. *Train the picture LoRA* trains the
  picture part alone, for an actor who has a video LoRA (also the retry).
* **Data.** In one press, exactly the photos the video LoRA trained on, with its captions (the director's descriptions
  again); each picture cut again from the stored photo (its SHA-256 checked first) with its stored box, at the
  picture size. The *Photo backgrounds* setting applies (the trainer has no loss mask: *Mask* trains the person cut out
  on plain grey, *Face and hair only* also greys everything outside the head region).
* **Its own measured needs** (`training/picture_recipe.py` `HANDOFF_*`, RTX 5090, the whole recipe): 18 GiB free on the
  card, 17 GiB of RAM and 34.7 GiB of commit, checked at the hand-off (or again after the video part) and in the
  trainer's process before anything loads; *Train the picture LoRA* is refused on a card below 18 GiB when it is
  pressed. The video part's commit need, derived until W87, is now measured too (`training/recipe.py`
  `HANDOFF_COMMIT_FREE_GIB`, 45.1 GiB: a rise of 38.4 GiB in a whole Train, with the same margin and floor).
* **Identity role and strength.** The export is the script's LoRA with its header extended (`iatdn.kind` identity,
  `iatdn.actor_id`, `iatdn.trigger`, the trained transformer's size and the rest of the training's record), installed in
  `overrides\image\flux2-klein-4b\trained\<id>\<id>.safetensors`, in one id space with the video LoRAs, checked as an
  image job reads it (else withdrawn), and bound by `actors.image_lora_id` (migration 28; NULL: none). An image job
  reads only the bound folders, header first (role `identity`); one trained for another transformer size is skipped
  with the reason. Each actor has a picture strength (`actor-picture-strength:<actor id>`, default 1.0; 0 fuses
  nothing), kept when the LoRA is retrained; the LoRAs are fused in LoRA-id order, at most four, after the user's plain
  klein LoRAs, each actor's trigger put where the prompt names the actor.
* **Who a picture's LoRAs come from** (ADR 0018's rule, for pictures): Generate, its actors; a keyframe edit in a scene
  (an end picture, a storyboard picture, Remake) and its early load, the cast of the scene's reference set now; a
  picture for the next new scene (its opening's edits, its storyboard's pictures, their early load), the actors chosen
  in the seed panel, sent with the request as `cast` (#28); Fit, none.
* **Storage, delete and restore.** A new picture LoRA retires the actor's earlier one only after its checks and its
  pair (a refused one, or one whose earlier LoRA cannot be retired, is withdrawn). Deleting an actor deletes their
  current and retired LoRAs of both kinds; Settings > Storage counts and removes picture LoRAs with the video ones;
  *LoRAs without an actor* lists both kinds, and *Restore actor* brings one actor back with both of their LoRAs.
* **What the training learned.** A with/without pair (the same prompt and seed, made by the installed image model, the
  new LoRA at strength 1.0 whatever the actor's picture strength) is kept with the picture LoRA's result. Its prompt
  is the trigger and one training picture's caption as trained, not a fixed neutral sentence: the LoRA ties what the
  captions describe (hair, age, build) to their words, so with "<trigger>, a person, ..." both pictures showed
  someone else (#29).

### Consequences

* Good: Generate, keyframe edits and storyboard pictures can put a trained actor into a picture, with no setup step.
* Good: the app owns no trainer code; one environment trains both LoRAs.
* Good: a picture job with no picture LoRA is unchanged byte for byte (golden job files).
* Bad: one press holds the GPU for both parts; on the RTX 5090 at the default steps the press took
  41.6 minutes (the video part 19.9, the picture part 21.7).
* Bad (measured limits): a LoRA carries over what the training photos have in common (the same clothes or kind of
  room), so varied photos help; in one of six test scenes the trained identity also appeared on a second person. More
  than one actor with a picture LoRA in one picture is not tested.
* Neutral: a picture made before a picture LoRA changed (retrained, another bound, its strength changed) stays as it
  is and workable, with no note (ADR 0033, as for changed model picks).

### Confirmation

`tests/unit/test_picture_trainer.py` (the pin, the driver's four adaptations, the refused arguments, the probe),
`tests/unit/test_picture_training.py` (the two parts, their failures and cancels, the needs, the pair),
`tests/unit/test_picture_assets.py`, `tests/unit/test_picture_loras.py` (who is fused, strength, triggers, sizes, the
overrides switch, the seed panel's cast), `tests/fixtures/image_jobs/` (the golden job files),
`tests/unit/test_picture_lora_storage.py`,
`tests/unit/test_undone_pictures.py::test_a_picture_made_before_its_actors_picture_lora_changed_stays_workable_without_a_note`,
`tests/contract/test_browser_picture_training.py`, `tests/contract/test_browser_picture_loras.py`,
`tests/contract/test_browser_picture_lora_storage.py`, `tests/contract/test_browser_seed_cast_pictures.py`. GPU checks on
the RTX 5090 with a fictional person: the trainer alone (#24: 1000 steps, the pairs), *Train the picture LoRA* through
the product's training path (#26), and Train with both parts at the default steps, then Generate at picture strength 0
and 1, through the app's runtime (#29).

## More Information

* Authority: the project owner's words above (W87) and the design's rulings; `docs/architecture.html` "Actor LoRA
  training" (Picture trainer, Picture LoRA). It amends ADR 0018 and ADR 0033, and ADR 0031's card check for *Train the
  picture LoRA*.
* Code: `training/picture_driver.py`, `training/picture_recipe.py`, `training/picture_part.py`,
  `training/picture_assets.py`, `training/jobs.py` (`TrainingRunner._run`, `_picture_part`, `_export_picture`, `_pair`),
  `training/export.py` (`picture_metadata_for`, `retire_earlier`), `imagegen/actor_loras.py`, `imagegen/recipe.py`
  (`job_loras`), `application/runtime_models.py` (`picture_cast`, `seed_picture_cast`), `cast/library.py`
  (`bind_picture_lora`, `orphan_loras`, `restore_lora_actor`), `persistence/migrations.py` (28).
* Commits: `eee7062` (places, guarded), `a7ec4d3`, `abeffe0`, `e28792d` (the trainer), `5b17893`, `e701e44` (use),
  `9966ebf` (the Cast's two parts), `981ad1a` (storage), `d3dce3c`, `14b1e5b`, `4bf629b`, `0fd1a01`, `8752b3e`, `079011c`
  (the next new scene's cast) (2026-12-02 and 2026-12-03).
