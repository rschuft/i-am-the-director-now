---
status: deprecated
date: 2026-11-29
decision-makers: the project owner
---

Deprecated by W49 (2026-11-29): the start-up deletion of the retired downloads was removed (`models/retired.py`, its
callers, its note in Settings > Storage, and the retired reference sheets' removal at start), the project owner: "Remove
both. Let's keep the usage of this app straight forward." The project owner was the only user, and that machine's leftovers are
deleted directly; any retirement path for other installs is release-hardening work. The record stays as written.

# Files of a retired download are removed by exact path and size, never by listing

## Context and Problem Statement

When a feature is removed, the model files the app downloaded for it are dead weight of many gigabytes. They sit in
the same tree as files the user placed by hand. How does an update remove its own leftovers without ever touching
the user's files?

## Decision Drivers

* The project owner asked for the removed features' downloads to go.
* The models folder holds the user's own files, which the app must never measure, offer or delete.
* A removal must be explainable file by file.

## Considered Options

* A table of every file the retired downloads placed, each removed only at its exact place and size (chosen).
* Deleting the retired folders recursively, or scanning for leftovers: rejected ("Nothing is listed, globbed or
  walked").

## Decision Outcome

Chosen: the build carries, for each retired download, every file of the repository at its pinned revision with its
size, and the exact forms of the records the download library writes beside them. At start, once the app holds its
port and before anything selects models, a file is deleted only when it is at that exact place, is a plain file of
exactly that size, with no link or junction on the way. A file of another size is kept and named. Folders are then
removed deepest first by a plain remove-directory call that fails when anything else is inside. The lock entries
and hash-cache entries of the retired bundles go too. One log line and a note in Settings > Storage say what was
removed and what was kept. A later start finishes what an earlier one left.

### Consequences

* Good: a file the user put in the same folder keeps that folder and is never touched.
* Good: the rule is auditable from the table alone.
* Bad: there is no undo; the files can only be fetched again from their sources.
* Bad: every retirement adds a table that must match what the download library really wrote.

### Confirmation

`tests/unit/test_retired_models.py`, `tests/unit/test_retired_sheets.py`.

## More Information

* Authority: `docs/architecture.html` as of W37, its section on removing Ingredients, the reference sheet maker and
  its image-edit downloads (with W37b and W37c; the file has since been rewritten as the current state, W48c).
* Code: `models/retired.py` (`remove_retired`), `__main__.py` (runs it once the port is held),
  `application/runtime_startup.py` (`remove_retired_sheets`).
* Commits: `70b4214` (W37, 2026-11-29), `68a1c1b` (W37b), `e4f2040` (W37c).
