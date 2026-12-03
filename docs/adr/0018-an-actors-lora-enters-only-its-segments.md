---
status: accepted
date: 2026-11-26
decision-makers: the project owner
---

# An actor's LoRA is fused only into the segments that actor is in

## Context and Problem Statement

Identity LoRAs are fused into the video transformer when the worker loads. A scene's cast can change between
segments. Which LoRAs does a render use?

## Decision Drivers

* The project owner's decision: "a LoRA enters a scene only with its cast actor", and the agreement that the video model and
  LoRA are segment based.
* A LoRA for someone who is not in the shot changes the picture for no reason.
* A render, its validation and its publication must use one model bundle.

## Considered Options

* Derive the bundle of each render from its revision's cast and switch the worker between transactions (chosen).
* Fuse every loaded identity LoRA into every render (the behaviour before L1; kept only for a loaded LoRA given to no
  actor, and never for a trained person LoRA).

## Decision Outcome

Chosen: the scene's model is its base bundle and never changes inside the scene. Each render's bundle is the base
plus the identity LoRAs of the cast actors in that revision's reference set. When the next render's bundle differs
from the running worker's, the GPU lane reports "switching model", releases the image model, stops the worker and
starts one on the new bundle before the render. The switch runs between transactions and is not a crash restart. A
direction renders with the reference set the scene had when it was typed.

Amended by ADR 0034 (W87, 2026-12-03): an actor's picture LoRA (FLUX.2 [klein]) follows the same rule for pictures. It
is fused only into the pictures that actor is in: Generate, its actors; a keyframe edit in a scene (an end picture, a
storyboard picture, Remake) and the image model's early load for it, the cast of the scene's reference set now (not
the set a direction was typed with: a picture is made before its direction is sent); a picture for the next new scene
(its opening's edits, its storyboard's pictures, their early load), the actors chosen in the seed panel, sent with the
request; Fit, none. A changed set loads the image model again once; each picture's record names the LoRAs it used.

### Consequences

* Good: adding or removing an actor takes effect from the next direction, and the record of each revision names the
  bundle it rendered with.
* Good: it is safe because a continuation is conditioned on published media, never on worker state.
* Bad: a cast change costs one worker reload.
* Bad: the number of bundles grows with the sets of loaded LoRAs, each with its own worker variant.

### Confirmation

`tests/unit/test_cast_loras.py`, `tests/unit/test_lora_binding.py`; for pictures (ADR 0034)
`tests/unit/test_picture_loras.py`.

## More Information

* Authority: `docs/architecture.html` "Identity LoRAs: triggers and the cast per segment", "Resident inference services and GPU memory
  custody" (the L1 amendment), "Identity LoRAs: triggers and the cast per segment".
* Code: `domain/lora_bindings.py`, `domain/coordinator.py` (`_job`, `_render_bundle`), `application/runtime_gpu.py`
  (`_switch_renderer`), `inference/client.py` (`switch_to`, worker variants).
* Commits: `900e36b` (binding, 2026-11-19), `73bd963` (L1, 2026-11-26), `99c2ec9` (L1b, 2026-11-26).
