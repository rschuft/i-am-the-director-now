---
status: accepted
date: 2026-11-25
decision-makers: the project owner
---

# Model files live in two trees; the user's tree overlays the system's, part by part

## Context and Problem Statement

The app ships locked defaults, and the user installs replacement files and LoRAs by hand. Where does each kind of
file go, which one is used when several fit, and when does a change take effect?

## Decision Drivers

* The project owner's words: what the system loads does not go in the overrides folder; "Overrides should act like an
  overlay/replacement when available"; everything for a model is contained in its folder.
* A file that disappears or fails must fall back, never silently.
* A running scene must not change its model.

## Considered Options

* Two trees of one shape, `downloaded\` (system) and `overrides\` (user), overlaid part by part, with stored picks
  and a fallback chain (chosen).
* The first form (S11): one override file per slot folder, adopted at launch (kept readable, flagged "move to").
* Classifying by kind instead of provenance (U5's layout for image models and LoRAs): replaced by L6 and L7.

## Decision Outcome

Chosen: `.local\models\<tree>\<kind>\<model>\<part>\`, with a model's LoRAs inside it. A part's candidates are the
override's files, then the system's; the chain is the user's pick, then the first usable candidate in name order,
then the locked default, and every refusal or fallback is shown in Settings > Models and recorded with each render.
A video pick applies at the next scene start; an image pick at the next image job; the director's at the next
launch. There is no live swap inside a scene. Amended by ADR 0032 (W83, 2026-12-02): a video pick applies when a
scene starts, is continued, or is restored at launch; the scene's opening record is not rewritten, and each segment
records its own bundle. `IATDN_DISABLE_OVERRIDES` ignores the overlay for tests and
measurements. The scan reads a model folder's own sub-paths and never lists the model folder itself.

### Consequences

* Good: moving files between layouts keeps every bundle id, because identity names role, tree, slot and file, not
  the folder.
* Good: the user sees which file was used and why another was not.
* Bad: several layouts are read (old ones flagged), which the selection code must keep supporting.
* Bad: a pick changes the bundle, so the next scene's first render reloads the worker.

### Confirmation

`tests/unit/test_model_layout.py`, `tests/unit/test_video_overlay.py`, `tests/unit/test_image_overlay.py`,
`tests/unit/test_models_in_use_api.py`.

## More Information

* Authority: `docs/architecture.html` "Drop-in replacement rules", "Model folders: two trees and an overlay";
  `docs/models.md`.
* Code: `models/layout.py`, `models/containment.py`, `models/picks.py`, `models/resolver.py` (`select_bundle`),
  `models/overrides.py`, `application/runtime_seed.py` (picks applied at the scene start).
* Commits: `fe932af` (S11, 2026-11-18), `87f3b9c` (U5, 2026-11-24), `7a49c9b` (L6, 2026-11-25), `2817877` (L7,
  2026-11-25).
