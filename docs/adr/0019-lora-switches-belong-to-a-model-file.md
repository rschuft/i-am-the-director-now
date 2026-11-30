---
status: accepted
date: 2026-11-29
decision-makers: the project owner
---

# A video LoRA's on/off switch belongs to one model file

## Context and Problem Statement

A user keeps several transformer files and several LoRAs. A LoRA that helps one transformer fights another. The
project owner reported that it was confusing to pick the model version they wanted and to turn off the two LoRAs that fight
with it. What does a LoRA switch apply to?

## Decision Drivers

* Choosing a model file must not require re-setting LoRA switches by hand each time.
* The model selection in the app and in the GPU worker must be the same.
* Identity hold's adapter must never be switched off by accident. (Amended by W49, 2026-11-29: identity hold and its
  adapter were removed, so this driver no longer applies.)

## Considered Options

* A switch per LoRA and per transformer file (chosen).
* One global switch per LoRA (the earlier form; its stored value still applies where no per-file switch is set).

## Decision Outcome

Chosen: Settings > Models shows one Model file choice and, under it, the plain video LoRAs with their switches for
that file. A switch is stored as `lora-with:<video model>:<transformer file>:<LoRA>`. The selection reads the
switches of the transformer file it uses in place of the LoRA's global value, and the same picks are handed to the
GPU worker. The official file is offered beside the user's files.

Amended by W49 (2026-11-29, the project owner: "Remove both. Let's keep the usage of this app straight forward."): identity
hold and the MSR reference adapter were removed, and with them the clause "the reference adapter has no switch:
identity hold is its control, a stored value for it is ignored and the API refuses a new one" and the picks among the
reference adapters (`lora:<kind>`). An MSR file left in a LoRA folder is refused as a LoRA with non-LoRA tensors, so
it has no switch either.

### Consequences

* Good: switching model files brings the right LoRA set with it.
* Good: a selection without a pick, and every bundle id for the same choices, is unchanged.
* Bad: two kinds of stored switch exist; the global one stays in the database as the fallback.

### Confirmation

`tests/unit/test_models_video_choices.py`, `tests/unit/test_plain_loras.py`,
`tests/contract/test_browser_models_video.py`, `web/src/VideoChoices.test.tsx`.

## More Information

* Authority: `docs/architecture.html` "Model folders: two trees and an overlay".
* Code: `models/picks.py` (`with_file_switches`), `models/resolver.py` (`select_bundle`),
  `application/models_in_use.py` (`video_choices`), `server/routes_settings.py`, `web/src/VideoChoices.tsx`.
* Commits: `2be8d8b` (W39, 2026-11-29).
