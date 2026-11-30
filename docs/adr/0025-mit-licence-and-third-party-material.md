---
status: accepted
date: 2026-11-30
decision-makers: the project owner
---

# The app's code is MIT; everything third-party keeps its own licence and is named

## Context and Problem Statement

Before a public release the repository had no licence, its two test photographs showed real people (CC0 photos, which
do not cover likeness), two test files transcribed Apache-2.0 code without attribution, two modules described
themselves as "ComfyUI's own reader" while citing GPL-3.0 code, and tracked files named the project owner's privately
installed model files. Under which licence is the app published, and what may the repository contain of other
people's code, models, pictures and file names?

## Decision Drivers

* The project owner's choice of licence (2026-11-29: MIT).
* The project owner's working rule: GPL projects give ideas only, never code.
* The models the app downloads are not the app's to license: LTX-2.5 (LTX-2.x Community License Agreement, gated),
  Gemma (Apache-2.0), FLUX.2 [klein] 4B (Apache-2.0) and the others listed in `THIRD_PARTY.md`.
* No picture of a real person in the repository (the project owner, 2026-11-29: replace the test photos with generated or
  anonymized ones; the history may keep the old ones).
* Names of the project owner's own override files stay off the repository (the project owner, 2026-11-29); names of the models the app
  chooses and downloads may appear.

## Considered Options

* MIT for the app's code, with every third-party item named and attributed where it is used (chosen).
* No licence (all rights reserved): the project owner chose otherwise.

## Decision Outcome

Chosen: MIT, `LICENSE` (Copyright (c) 2026 Ryan Schuft), declared in `pyproject.toml` (`license = "MIT"`, PEP 639,
written into the wheel by uv_build) and `web/package.json`. Third-party material follows these rules:

* **Models** are never committed and keep their licences; `THIRD_PARTY.md` lists each with its source. Videos rendered
  with LTX-2.5, and the LoRAs the app trains on it, fall under the LTX-2.x Community License Agreement (README
  "License").
* **Code** from a GPL project is read for its ideas only; no line is copied. The ComfyUI weight formats are restated
  from reading the cited files (W48b compared `models/comfy_int8.py` and `models/weight_formats.py` with ComfyUI
  `comfy/ops.py` and `comfy/utils.py` and with comfy-kitchen: the format restated, no code copied).
* **Permissively licensed code** that is copied or transcribed carries its copyright, licence and changes in the file's
  header, a licence copy in `docs/licenses/`, and a section in `THIRD_PARTY.md` (the vendored BiRefNet code, MIT; the
  comfy-kitchen transcriptions in two tests, Apache-2.0).
* **Test pictures** show fictional people generated locally by the app's own image model; their model, prompt and seed
  are in `tests/fixtures/images/PROVENANCE.md`.
* **The project owner's own files** are named in no tracked file; tests and docs use made-up names, and the GPU smokes take the
  names at run time (`tests/windows_gpu/smoke_picks.py`).

### Consequences

* Good: the code can be reused under MIT, and every item that is not the app's says whose it is and under which terms.
* Good: a reader of the repository sees no real person and no file name from the project owner's PC.
* Bad, at the time: the older history still held the earlier photos and names (the project owner accepted that); only
  new commits followed these rules. Amended by W50 (2026-11-30): the history was rewritten, and no commit holds those
  photos or names any more.

### Confirmation

`tests/unit/test_steering_boundary.py::test_fixture_hashes_match_provenance` checks the fixture pictures against
`PROVENANCE.md`. Before a push, the outgoing-diff sweep and a case-insensitive `git grep` for the project owner's file names
(W48b: empty) are run; the names are not written here.

## More Information

`docs/architecture.html` "Licence, fixtures and smaller cards"; `THIRD_PARTY.md`; README
"License".
