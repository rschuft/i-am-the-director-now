---
status: accepted
date: 2026-11-17
decision-makers: the project owner
---

# Publish only validated, atomic action-and-anchor bundles

## Context and Problem Statement

A rendered segment becomes part of the scene, and the next segment continues from its last frame. When does a
segment count, and what guarantees that a player or the next render never sees half of one?

## Decision Drivers

* The frame the next segment continues from must be exactly the frame that played.
* A crash at any moment must leave either the old scene or the new one.
* A stale result (another scene, another model, another anchor) must never be published.

## Considered Options

* Stage a job's files in one directory, verify them, write a ready manifest last, publish by one same-volume rename
  (chosen).
* Publish files one by one, or rewrite a published bundle: excluded ("A published bundle is never rewritten").

## Decision Outcome

Chosen: a bundle is `action.mp4` plus its lossless last frame `anchor.png` (an image-only scene's opening is the
anchor alone). Each part has a manifest with sizes and SHA-256 written after its files are complete. The coordinator
accepts a result only when job, revision, mode, model bundle, profile and conditioning anchor still match; the publish
then runs inside the coordinator's critical section: verify, write the ready manifest, rename the staging directory
into `published\<bundle id>`. A published bundle is immutable. Any failure keeps the previous head, which keeps
playing. A redo publishes a take the same way, only while the take it replaces is still its slot's active take.

Amended on 2026-11-18: a bundle no longer holds an idle loop; earlier bundles stay readable.

### Consequences

* Good: restart recovery either adopts a complete bundle or reports an orphan; nothing partial is served.
* Good: media URLs can be immutable and content-tagged.
* Bad: verification and the rename run under the runtime lock, so a file held open by another program delays every
  reader for the length of the retry.

### Confirmation

`tests/unit/test_media_bundle.py` (manifests written after their files, the one rename, nothing published by a crash before it); `tests/unit/test_coordinator.py::test_render_result_with_wrong_bundle_or_anchor_never_publishes` and `::test_failure_preserves_the_previously_published_scene`; recovery in `tests/unit/test_scene_runtime.py::test_a_bundle_published_before_a_crash_is_adopted` and `::test_a_published_bundle_that_does_not_verify_is_reported_not_adopted`.

## More Information

* Authority: `docs/architecture.html` "Durable commit policy", "Bounded file lifecycle", "Non-negotiable contracts"
  (Media), "Takes and redo (R1)"; `AGENTS.md` ("Only validated, atomic action+anchor bundles are published").
* Code: `media/bundle.py` (`publish_bundle`), `media/package.py`, `domain/coordinator_gpu.py`
  (`_render_problems`, `_commit_problems`, `_on_published`), `application/runtime_jobs.py` (`_publish`).
* Commits: `9df3461` (S04, 2026-11-17), `95f380e` (S06, 2026-11-17), `f6d2633` (no idle, 2026-11-18).
