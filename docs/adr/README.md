# Architecture decision records

Each file here records one settled decision of I Am the Director Now: the problem, the options considered, the choice,
its consequences and where it is confirmed. They are an index of reasons, not a second requirements text:
`docs/architecture.html` stays the canonical requirements and contracts, and [ARCHITECTURE.md](../../ARCHITECTURE.md)
maps the repository and lists each rule with the record that explains it.

## Index

| # | Decision | Date |
|---|---|---|
| 0001 | [Run entirely on the user's PC and serve on loopback only](0001-local-only-loopback-single-user.md) | 2026-11-17 |
| 0002 | [Keep the installation and all state inside the clone](0002-clone-local-installation-and-state.md) | 2026-11-17 |
| 0003 | [Pin every dependency and model file, and verify each by hash](0003-pinned-hash-verified-dependencies-and-models.md) | 2026-11-17 |
| 0004 | [Direct scenes on the CPU; reserve the GPU for video](0004-cpu-only-director-gpu-reserved-for-video.md) | 2026-11-17 |
| 0005 | [Run inference in child processes; the server never imports torch](0005-inference-in-child-processes.md) | 2026-11-17 |
| 0006 | [One pure, single-writer coordinator owns the scene; a runtime runs its effects](0006-pure-single-writer-scene-coordinator.md) | 2026-11-17 |
| 0007 | [A scene starts as a literal anchor or as a seeded opening](0007-two-ways-a-scene-starts.md) | 2026-11-17 |
| 0008 | [Publish only validated, atomic action-and-anchor bundles](0008-atomic-action-anchor-bundle-publication.md) | 2026-11-17 |
| 0009 | [Keep what was requested apart from what was observed](0009-requested-and-observed-stay-apart.md) | 2026-11-17 |
| 0010 | [SQLite holds the metadata; the filesystem holds the media](0010-sqlite-metadata-with-numbered-migrations.md) (amended by W48a: one baseline schema) | 2026-11-18 |
| 0011 | [Media is kept by references and leases, never by age](0011-media-kept-by-references-and-leases.md) (amended by W85: no ceiling; scenes are kept until the user deletes them, new segments stop at a free-space margin) | 2026-11-18, 2026-12-02 |
| 0012 | [Segments continue from the previous action's tail and play on one gapless timeline](0012-seamless-segments-on-one-gapless-timeline.md) | 2026-11-18 |
| 0013 | [Directions queue first in, first out; a failed one holds the queue](0013-directions-queue-first-in-first-out.md) | 2026-11-27 |
| 0014 | [Model files live in two trees; the user's tree overlays the system's, part by part](0014-model-files-in-two-trees-with-an-overlay.md) | 2026-11-25 |
| 0015 | [A model file is identified by reading its header](0015-model-files-identified-by-their-headers.md) | 2026-11-18 |
| 0016 | [FP8 stays the default; an NVFP4 transformer is an option kept 4-bit](0016-fp8-default-nvfp4-kept-four-bit.md) | 2026-11-29 |
| 0017 | [Models are downloaded and loaded only when an operation needs them, after asking](0017-models-fetched-and-loaded-only-when-needed.md) | 2026-11-27 |
| 0018 | [An actor's LoRA is fused only into the segments that actor is in](0018-an-actors-lora-enters-only-its-segments.md) (amended by W87: an actor's picture LoRA, only into the pictures that actor is in) | 2026-11-26, 2026-12-03 |
| 0019 | [A video LoRA's on/off switch belongs to one model file](0019-lora-switches-belong-to-a-model-file.md) | 2026-11-29 |
| 0020 | [Files of a retired download are removed by exact path and size, never by listing](0020-retired-downloads-removed-by-exact-path.md) (deprecated by W49) | 2026-11-29 |
| 0021 | [A direction may carry an end keyframe the user made and approved with the words](0021-keyframe-directions.md) | 2026-11-29 |
| 0022 | [A storyboard is a draft of keyframe directions rendered through the existing queue](0022-storyboard-over-the-direction-queue.md) | 2026-11-29 |
| 0023 | [One owner decides what may use the GPU](0023-one-owner-of-gpu-work.md) (note: an exclusive job holds the GPU lane itself) | 2026-11-29, note 2026-12-01 |
| 0024 | [A new starting picture stops the render of the scene it replaces](0024-a-new-starting-picture-stops-the-replaced-render.md) | 2026-11-29 |
| 0025 | [The app's code is MIT; everything third-party keeps its own licence and is named](0025-mit-licence-and-third-party-material.md) | 2026-11-30 |
| 0026 | [The image model loads offloaded on a card too small for it whole](0026-the-image-model-offloaded-on-smaller-cards.md) | 2026-11-30 |
| 0027 | [The computer's memory is checked before the video model loads, from one measured table](0027-the-computers-memory-checked-before-the-video-model-loads.md) | 2026-11-30 |
| 0028 | [The video model runs lean when the computer is short of memory, and releases parts before it is stopped](0028-the-video-model-runs-lean-when-the-computer-is-short-of-memory.md) | 2026-11-30 |
| 0029 | [The image model runs lean when the computer is short of memory, its text encoder read from its files](0029-the-image-model-runs-lean-when-the-computer-is-short-of-memory.md) | 2026-11-30 |
| 0030 | [On a PC with little memory the 4-bit video model is recommended, and on a very small one the director is off until used](0030-small-pcs-get-the-4-bit-model-recommended-and-the-director-off.md) | 2026-11-30 |
| 0031 | [The card's memory is read device-wide, and a small card holds one model at a time](0031-the-cards-memory-is-read-device-wide-and-a-small-card-holds-one-model.md) (also: no model loads while another model's process may still be there) | 2026-11-30 |
| 0032 | [Another scene can be continued; one scene is edited at a time](0032-another-scene-can-be-continued.md) | 2026-12-02 |
| 0033 | [A scene's prepared pictures stay with it until the user removes them](0033-a-scenes-prepared-pictures-stay-with-it.md) (amended by W87: a changed picture LoRA is not a clear) | 2026-12-02, 2026-12-03 |
| 0034 | [An actor's Train makes a video LoRA, then a picture LoRA](0034-an-actors-train-makes-a-video-lora-then-a-picture-lora.md) | 2026-12-03 |
| 0035 | [A GGUF video transformer is decoded while it loads into the default file's tensors](0035-a-gguf-video-transformer-is-decoded-into-the-defaults-tensors.md) | 2026-12-03 |
| 0037 | [Performance work, quality and speed, is planned after 1.0.0 in its own milestone](0037-performance-work-is-planned-after-1-0-0.md) | 2026-12-04 |

## Format

The records follow [MADR 4](https://adr.github.io/madr/) (Markdown Architectural Decision Records): a front matter
with `status`, `date` and `decision-makers`, then *Context and Problem Statement*, *Decision Drivers*, *Considered
Options*, *Decision Outcome* with *Consequences* and *Confirmation*, and *More Information* (the sections of
`docs/architecture.html` that state the rule, the code, and the commits that realized it). `decision-makers` is the
project owner for every record here.

Each record cites code by path and symbol name, not by line (lines drift), and names the tests whose assertions
confirm it. A later change that amends a decision is written into the record as a dated "Amended by" sentence; a
decision that no longer holds gets `status: superseded by NNNN` and stays in place; one removed with no successor
gets `status: deprecated` with a line naming the change and its reason (0020, W49).

## Adding a record

1. Only for a decision that is already settled (by the project owner, or in `docs/architecture.html`); a record never
   decides anything itself.
2. Copy the shape of an existing record into `NNNN-short-title.md` with the next free number.
3. Cite paths relative to the repository (code under `src/i_am_the_director_now/` may drop that prefix), symbols by
   name, tests by `file::test_name` where one test confirms the rule, and commits by short hash.
4. Check every citation against the tree before committing: each path exists, each symbol is in the file named, each
   commit exists, each test asserts what the record says.
5. Add the record to the index above and to the rules table in [ARCHITECTURE.md](../../ARCHITECTURE.md) in the same
   commit.
