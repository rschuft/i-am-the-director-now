---
status: accepted
date: 2026-11-17
decision-makers: the project owner
---

# Keep the installation and all state inside the clone

## Context and Problem Statement

The app needs a Python environment, native tools, tens of gigabytes of model files, a database, media and logs. Where
do they live, and what does the repository itself contain?

## Decision Drivers

* Installing must not change the machine outside the chosen folder.
* Removing the clone removes the app.
* The repository must stay small and redistributable: source, locks and tests only.

## Considered Options

* A clone-local `.venv\` and an ignored `.local\` tree for everything else (chosen).
* Machine-wide installation, a container, or a runtime package manager: excluded (`docs/architecture.html` "Contracts, scope and standing
  exclusions": "No Docker, Redis, Celery ... or a separate package manager at runtime").

## Decision Outcome

Chosen: one `.venv\` at the clone root and one ignored `.local\` tree holding `models\`, `tools\`, `cache\`,
`config\`, `data\`, `media\`, `cast\`, `training\`, `logs\` and `upstream\`. The repository commits no third-party
binary, wheel or model weight. `IATDN_STATE_ROOT` moves the state folders (config, data, media, cast, training, logs)
elsewhere for tests and harnesses, so a test never writes into the user's state.

One recorded exception (W16c, 2026-11-27): the Hugging Face access token is kept by the Hub library in its own
per-user place, never in the clone, the database or the logs.

### Consequences

* Good: a second clone is a second, independent installation; `git status` never shows downloaded state.
* Good: user edits are files under `.local\config\`; a missing edit file means the shipped default.
* Bad: model files are not shared between clones.

### Confirmation

`.gitignore`; `tests/conftest.py` and `tests/checkout.py` (a test run tests its own checkout).

## More Information

* Authority: `docs/architecture.html` "Purpose, requirements, and architectural decisions", "Repository layout and
  module ownership", "Contracts, scope and standing exclusions" (Installation); `AGENTS.md` "Product rules".
* Code: `src/i_am_the_director_now/settings.py` (`venv_dir`, `local_dir`, `_state_dir`, `STATE_ROOT_ENV`);
  `models/downloader.py` (cache under `.local`, token location left to the library).
* Commits: `92288ed` (S00, 2026-11-17); `0003c1c` (W16c, 2026-11-27).
