@AGENTS.md

# Working rules for coding agents

AGENTS.md (imported above) holds the repository rules and the authority order. This file adds the working rules,
commands and known traps that agents learned while building the app. Paths are relative to the repository root.
Where to look first: [ARCHITECTURE.md](ARCHITECTURE.md) (the structural map and rules index), then
[docs/adr/](docs/adr/README.md) (why each rule exists), then `docs/architecture.html` (the requirements).
"Where to write things down" below says where new information goes.

## Product rules for agents

- The user's creations are private: never upload or examine them. App-controlled content is fair game.
  - Open to agents (list, explore, read headers): `.local/` itself, `.local/models/**` (downloaded models, LoRAs,
    overrides), `.local/tools`, `.local/upstream`, `.local/cache`, `.local/work`.
  - Forbidden (never open, list, stat, glob, hash, query, copy or view; they hold the user's pictures or words):
    `.local/data` (the database), `.local/media`, `.local/logs` (session logs carry prompts), `.local/cast`,
    `.local/training`, `.local/models/overrides/video/<model>/trained/` and
    `.local/models/overrides/image/<model>/trained/` (LoRAs trained from the user's cast).
    In `.local/config/`, never open a file that may hold the Hugging Face token.
  - A listing of a parent folder that would show or stat a forbidden child counts as touching it: check names before
    any call on an entry, and never `Path.resolve()` a protected path (it opens it).
  - Reproduce a reported problem from the description, the code and your own fictional fixtures; never read stored
    prompts, captions or database rows to diagnose; never use pictures of real people.
- All image and video rendering stays local. No cloud or hosted generation API, not even for a comparison.
- Never read or print the Hugging Face token.
- Do not gate what the director or the video model may attempt with app-side word lists or fixed text; give the model
  context and guidance and let it decide.
- The app handles user-facing preconditions (sign-in, gated licences, missing models) itself, with a plain
  explanation and an action; docs may describe them but are never the path that makes it work.
- Correctness outranks render time for quality features: RAM and VRAM safety guards are hard gates; render time is
  measured and reported, never a pass/fail ceiling.
- No measurement gate before a switch the project owner has decided: smoke it and report.
- Plain controls (for example a number input rather than a slider plus a toggle).
- Overrides (`.local/models/overrides/...`) are the user's overlay, classified by provenance (placed by hand), not by
  kind; they mirror the system tree's shape; an override wins on the same name, otherwise the two are unioned,
  override first.
- Model files are used as they are; nothing gets converted.
- Fix forward; never create or keep undo or rollback scripts for approved moves or deletions.
- GPL projects: take ideas only, copy no code.
- Clothing changes made by image edits are out of scope unless the project owner asks; do not test them.

## Where to write things down

Put each fact in one place and link to it. Write what is true now: Git keeps what changed, when and in which task.

| What | Where |
|---|---|
| How to set up, use or work on the app, and how it works | the docs for users and contributors, in the same commit as the change |
| A settled decision and why | an ADR in `docs/adr/` |
| A rule every agent must follow (privacy, safety, limits, working rules) | `AGENTS.md`, or `CLAUDE.md` for detail; safety rules are never only in a skill |
| How a model behaves and how to prompt or test it | the project skill for it in `.claude/skills/`, checked on the current app |
| A trap in one piece of code | a short comment beside that code, saying what is true now |
| A fact about this one machine or the user's own setup | `CLAUDE.local.md` (never committed); agents change it only with the user's yes |
| A bug, gap or idea you did not handle | your report, with the evidence; the supervisor queues it. Never a doc, comment or agent memory |
| What you did, test counts, commit ids, run results, file and bundle hashes | your report and the commit message; never agent memory |
| Evidence (screenshots, logs, test output) | the slice's `tmp` folder, until the supervisor accepts the work; what must outlast it goes in the report |
| A script or other file that later work needs | the repository (`scripts/` or `tests/`), never a cache or temp folder |

Agent memory (`.claude/agent-memory*`, or an agent's own user folder) is private and only for lasting lessons that
belong nowhere above. Before adding a line, check that it is not already in the docs, rules or a skill. A lesson every
agent needs goes in your report as a proposed rule or skill change instead. Never keep the user's private file names,
anything about their creations, a log of finished work or instructions that go against these rules. Correct or delete a
line when it stops being true, and keep each memory file short enough to read in one go (about 10 KB).

## A running app and real state

- A user's app listens on port 8765 by default. Before GPU work or touching a checkout whose app may be running,
  check that nothing listens there; never send it a request.
- Never run `scripts/doctor.ps1`, `start.ps1` or `bootstrap.ps1` against real state: they write protected logs and
  state (the doctor opens the database and walks the media tree; `start.ps1` runs setup when the installation is out of
  date). Test them as `tests/contract/test_start_script.py` and `test_bootstrap_script.py` do: the real script in a
  scratch clone of fakes whose pins point every download at a closed port (`script_rig.py`).
- A real app run writes into the real `.local/media` and database: use scratch roots instead
  (`IATDN_STATE_ROOT=<absolute dir>`, or `tests/windows_gpu/scratch_roots.py`).
- A one-off clean-up on the user's PC needs the project owner's yes first; then do it directly.

## Building a slice in a side clone

- Work in `.local/work/<slice>/clone` (cloned from origin), with TEMP, TMP and pytest `--basetemp` under
  `.local/work/<slice>/tmp`. Never keep work in `.local/cache`: it holds only what the app can download or make
  again. Set TEMP/TMP for every command (tests, focused ones too, web tools, git, helper scripts). Never write
  into the user temp folder (Git Bash `/tmp` and background-task output both land there).
- Venv: run the main checkout's `.venv\Scripts\python.exe -I tests\checkout_venv.py` from the clone (a venv without
  pip and one `.pth`: the clone's `src` plus the main site-packages; no download). `tests/conftest.py` stops a run
  whose process or `-I` children would import another checkout's `src`.
- Web: copy the main `web\node_modules` with robocopy, then build with `node_modules/.bin/tsc --noEmit -p .` and
  `node_modules/.bin/vite build` in `web/`. No npm registry: `npm` prints an update notice (a registry contact),
  `npx <tool>` downloads a missing tool, and `npm ci` in a fresh clone with an empty cache downloads.
- Never run `tsc -b` in `web/`: it emits `.js` beside every `.ts`, and vite then resolves `.js` before `.tsx`.
- The build typechecks `*.test.ts` too (vitest does not): run it after adding vitest cases.
- Browser contracts skip without `web/dist` and serve whatever it holds: after any change under `web/src`, rebuild it
  (`vite build`) before running them; copy the main `web/dist` only when web source is unchanged.
- After a web build, write the web stamp: `python -I -m i_am_the_director_now.ops web-stamp write --node <version>`
  (`24.19.0` or `v24.19.0`: the stamp keeps the bare version); otherwise the doctor's `web` check fails and a start
  outside a test clone runs setup to build the page again.
- FFmpeg for tests: `IATDN_TEST_FFMPEG_DIR=<folder with ffmpeg.exe and ffprobe.exe>` (`tests/checkout.py`);
  the FFmpeg setup records one with `python -I -m i_am_the_director_now.media.ffmpeg_setup --repo <clone> --dir <folder>`
  (with `--dir` it never downloads). `tests/checkout.py` never looks on PATH: with the variable unset and no record in
  the checkout the FFmpeg modules are skipped (the reason in `-rs`; collection still works), and every run's header
  names the FFmpeg it tests ("FFmpeg for the tests: ...").
- A fresh clone checks text out as CRLF (`core.autocrlf=true`): edit helpers normalize CRLF to LF before exact
  matching; writing LF back is fine (the index stays LF). Set `core.longpaths true` in deep clones.
- Once a slice is pushed, accepted and, where one is in use, installed in the user's checkout, the supervisor
  deletes its folder, keeping only small evidence that the next slice needs.
- Before deleting a slice folder, list its reparse points (pytest basetemps leave thousands of `*current` symlinks,
  some tests junctions), check every target stays inside, remove the links without following them, then the folder.

## Tests

| Tier | Command (from the clone) | Notes |
|---|---|---|
| Default (unit + contract) | `.venv\Scripts\python.exe -I -m pytest -q --basetemp <slice tmp> --numprocesses=4`, then the same with `-m "serial and not windows_gpu and not director_live"` in place of `--numprocesses=4` | a batch's full run (below); with neither, the serial reference run; a single `-q` keeps the count line |
| Real GPU | `-m windows_gpu <file>` | only after inference or weight changes; see "GPU runs" |
| Live director | `-m director_live <file>` | the real CPU director, no GPU; assert rates, not exact outputs |
| Page rules | `node_modules/.bin/vitest run` in `web/` | node environment, no jsdom; `react-dom/server` renders components |

- A batch's full run is parallel: `--numprocesses=4` (after checking free commit), then the tests marked `serial`
  (left out of every `-n` run) with `-m "serial and not windows_gpu and not director_live"` (a bare `-m serial`
  replaces the default addopts' marker filter). Run the two one after the other and nothing else beside either
  (browser timing tests flake under load), and never edit `src` while they run. They take about 15 minutes together.
- The serial full run (no `-n`, no `-m`; about 22 minutes, two thirds of it in the browser contracts, and it grows with
  the tests) stays the reference run: run it before a release candidate or a release is cut, and after any change to
  the test setup (a conftest, the xdist settings, the markers, `pyproject.toml`'s pytest section).
- `-n auto` runs at most 4 workers (`tests/conftest.py` `pytest_xdist_auto_num_workers`): each worker holds about 3 GB
  of commit, and `auto` (one per CPU) once exhausted it, so a pwsh child failed with a visible hard-error box. Never run
  more than 4, and check free commit before any parallel run.
- A full run's basetemp takes several GB: once its count is recorded, remove it (its reparse points first, as for a
  slice folder).
- A regression test fails on the code before the fix: run it there once and keep the result. For a guard that a later
  edit could quietly remove, break the guard on purpose once and check that a test notices.
- Test an ordering between threads with events or barriers at the exact step, never with sleeps or luck; run it
  repeatedly before trusting it.
- Counting a full run: the default addopts deselect 30 tests (the `windows_gpu` and `director_live` markers); report
  a serial run as "N passed, S skipped, 30 deselected", and a batch's run as the parallel run's count plus the
  serial-marked run's (passed and skipped each; each run's own deselected count also holds the other run's tests), and
  compare against a baseline counted the same way. Every other test runs
  inside the normal basetemp (the repo-root settings test fakes the folders above its temp folder, so a basetemp
  inside a checkout is fine). Compare the skip count too: an FFmpeg that was not found, or a copy of the
  face-detector model in the clone, changes it.
- The test suite asserts that every coordinator `snapshot()` and `handle()` runs under the runtime lock
  (`runtime_core.CHECK_COORDINATOR_LOCK`, set in `tests/conftest.py`); read the coordinator only through
  `SceneRuntime.snapshot()`.
- A harness kept outside `tests/` (a walkthrough, an evidence script loading a contract module) runs from the clone
  with `-c pyproject.toml --rootdir .`, or pytest takes the main checkout's `pyproject.toml` as its root.
- `tests/unit` and `tests/contract` conftests drop `IATDN_DISABLE_OVERRIDES` and `IATDN_MODEL_PICKS`; the suite is not
  hermetic against other shell variables.
- Never run `-m windows_gpu` just to check collection: it really starts the GPU worker and the director. Use
  `--collect-only`.
- API tests: `TestClient(app, base_url="http://127.0.0.1:<port>")` (the Host guard) and a `GET /` first (the token
  cookie). `TestClient` buffers whole responses, so an event stream needs a real uvicorn server in a thread.
  A `DELETE` without a declared body is refused with 411: send `{}` as JSON.
- Playwright: `fill` sets a value in one input event and hides per-keystroke bugs (type with
  `press_sequentially`); "on screen" is `to_be_in_viewport(ratio=0.99)`; before a screenshot wait until every
  finite animation is done (`document.getAnimations().every(a => a.effect?.getTiming().iterations === Infinity)`: a
  busy indicator's endless animation never ends, so `getAnimations().length === 0` hangs while one shows);
  `not_to_contain_text` on an element that disappears fails, so assert on its container.
- Browser tests run under the page's Content-Security-Policy (`server/security.py` `PAGE_CSP`), and a violation fails
  the test (`tests/contract/conftest.py`). So a Playwright wait (`wait_for_function`) is an arrow function
  (`"() => expr"`), never a bare expression string (Playwright compiles that with eval in the page, which the policy
  refuses); add a style with a constructed `CSSStyleSheet` in `document.adoptedStyleSheets`, never `add_style_tag`;
  and never `fetch` a `blob:` address (`connect-src` refuses it).
- A browser test of what the user sees after an action never scrolls (or clicks, hovers or fills, which scroll too)
  between the action and its viewport check: a test that scrolled first once hid an error nobody could see. Check at
  desktop (1280) and phone (390) widths, and look at the screenshots themselves before calling UI work done.
- A new test placed right after a `@pytest.mark.parametrize(...)` block steals the decorator.
- To account for added or removed tests, diff `pytest --collect-only -q` ids before and after.

## GPU runs

- Headless, in the foreground (a background shell can be reaped under low free memory), under
  `tests/windows_gpu/memwatch.py --out <dir> -- <absolute python.exe> ...` with its 6 GiB free-RAM floor, and the
  smokes' 1.5 GiB VRAM headroom guard. Never lower the floor without the project owner's explicit yes.
- Models for a run in a side clone: make `.local/models` an ordinary folder and link only `.local/models/downloaded`
  in it (a junction to the main checkout's), plus `.local/tools` or `.local/upstream` only when the run needs them.
  Copy `.local/models/bundles.json` as an ordinary file: without it the app finds no verified models. Never link
  `.local/models` itself or any folder that holds a `trained` folder (LoRAs trained from the user's cast), and never
  copy `model-hashes.json` (the app checks that every path it lists exists, private ones too). Use
  `IATDN_DISABLE_OVERRIDES=1` unless the run is about an override.
- The smokes and every real-model pytest test (`windows_gpu` or `director_live`, wherever it lives:
  `tests/windows_gpu/run_guard.py`, bound by `tests/conftest.py`) install `guard.py` and run `smoke_links.check`
  before they start, so they run only in a clone set up as above: a smoke needs `tools`, a test the folders its
  `links` marker names, and any other unsafe or unneeded link (`upstream`) is refused. The guard refuses private paths
  in its process and in every Python child it starts (the clone's `.venv` from `tests/checkout_venv.py` loads it
  there; another `.venv` stops the run); a native child (llama-server, FFmpeg) is only refused a private path in its
  command line or working folder. A driver that uses neither has no such checks: set its links up the same way.
- Remove those links (`cmd /c rmdir`, never a recursive delete) before any other pytest run and before deleting the
  clone.
  While a link exists, run nothing recursive (a search, a listing, a size count, a delete) at or above it. Evidence
  from such a run is handed over as exact file names, never as a folder to search.
- Drive GPU work through `start_scene_runtime(scratch_settings(...))`, never with
  `python -m i_am_the_director_now` or `start.ps1` in a clone that has links.
- A defect seen only with a user's own models does not show on the official files: reproduce it with that
  selection first, then compare with `IATDN_DISABLE_OVERRIDES=1` and with the plain LoRAs switched off. Link only
  that model's own files, never a folder that holds `trained`; if that is not possible, ask the project owner.
- Simulate, never recreate, destructive actions, resource starvation (memory, commit, disk, VRAM, CPU, handles) and
  other impacts on the host (process or window storms, locked files, system settings), in tests and investigations:
  runtime seams, fakes, injected readings, a delay at the exact step. Recreating one on the real PC (ballast, a spill
  test, filling the memory or the card) needs the project owner's explicit yes first. A flake "under load" is
  reproduced by injecting the delay at its step, never by loading the machine (and `-n auto` is capped: see Tests). A
  run with a memory limit on a large card is evidence for that limit, never proof for a real small card: say so.
- One narrow smoke with real assets; re-run expensive checks only after relevant inference or model changes.
- A scratch root has no stored model picks: without picks, each slot takes its candidates in case-insensitive name
  order. Pick a file by name in a driver (`runtime.set_model_pick("transformer", <file name>)`) and record the picks
  in the run's evidence. The GPU smokes take those names at run time (`tests/windows_gpu/smoke_picks.py`: `IATDN_SMOKE_TRANSFORMER`,
  `IATDN_SMOKE_LORAS_OFF`, or a smoke's `--transformer`): never commit the names of a user's own files; tests,
  docs and fixtures use made-up names.
- Image edits can change clothing on their own (the image model's known behaviour). Keep that out of evidence:
  cut contact sheets to the upper body, and never test clothing changes.
- Same seed, prompt and inputs give bit-identical decoded video across processes; compare streams with
  `ffmpeg -map 0:v:0 -c copy -f md5 -` (the near-silent audio differs slightly run to run). The inputs include the
  scene's reference frame: a direction whose director `Changes` name anything (a look, the light, people or the place)
  renders without that guide (it would undo the change), so the same prompt sent with the director off is another
  request. Compare
  `provenance.conditioning` in each bundle's `action.part.json` before calling two renders the same request.
- A Windows commit-charge trap: safetensors `safe_open` and torch `UntypedStorage.from_file(shared=False)` charge the
  whole file to commit; past the limit slicing the storage is an access violation, not an exception. Check commit,
  not only available RAM.
- Probe native crashes in a separate process with `faulthandler.enable()`; in CUDA tests never call a cudart function
  expected to fail (its error surfaces in the next torch op).

## Windows processes and shells

- Every child process uses `CREATE_NO_WINDOW`; never `DETACHED_PROCESS` for a process that starts console children
  (each child becomes a visible console). Assert creation flags in a unit test; tests kill the whole process tree.
- No fixed-duration sleeps: wait on the work's own completion signal (`Wait-Process -Id <pid> -Timeout <s>` in chunks,
  a process exit, a log line with a deadline). Job-object kills are asynchronous: wait on the handle, not a 0 ms probe.
  A tool call that may outlive about 180 s (the full suite) runs as a started process with its output in the slice's
  tmp, waited on with `Wait-Process -Id <pid> -Timeout 170` in chunks, never a busy loop. (A harness background task
  is accepted for its small status output in the user temp folder, never for files of your own.) A tool call's own
  ceiling is 120 s unless its `timeout` is raised: give a call that waits 170 s a `timeout` of about 180000 ms, or it is
  moved to the background mid-wait.
- The Microsoft Store PowerShell lets its children escape a caller's job object: launch the app's python directly.
- `pwsh -File script.ps1 | Out-Null` hangs when the script starts a long-lived child (the pipe stays open).
- `Start-Process -ArgumentList` joins its items without quoting them: put quotes inside an argument that contains
  spaces, or pass one string that is already quoted.
- PowerShell binds `-n` to a script parameter by prefix: pass `--numprocesses=auto`.
- `python -I` does not put the script's folder on `sys.path` and ignores `PYTHONIOENCODING`
  (`sys.stdout.reconfigure(encoding="utf-8")` for non-cp1252 output).
- Git Bash: `python -` without input hangs on stdin; `PYTHONPATH="a;b"` is not converted (the main editable `src`
  gets imported silently).
- Edit scripts: write them with a file tool using raw strings, never shell heredocs carrying backslashes (`\b`, `\t`,
  `\f` become control bytes); after any scripted edit, scan touched files for bytes below 32 other than LF and CR.
  A heredoc edit whose assert fails still lets the rest of the shell line run: keep edits and commits in separate
  calls or chain them with `&&`.
- Multi-line commit messages: write the message to a file and `git commit -F <file>`.
- `time.perf_counter` for millisecond timings (`time.monotonic` ticks about 16 ms on Windows).
- Windows file semantics: renaming a folder with an open file inside fails (WinError 5); renaming or unlinking an
  open file fails (32); removing a non-empty folder fails (145).

## Code conventions and traps

- The schema is one baseline (schema 27, `persistence/migrations.py` `BASELINE_VERSION`) and the migrations after it
  (now 28); a database from before the baseline is refused with what to do, never migrated or changed. A new migration
  goes forward: the next number (29, ...), an additive, nullable column or a new table (NULL means "as before"), and
  `tests/unit/test_persistence.py` `BASELINE_COLUMNS` (exactly the fresh schema) and the schema version updated with
  it. Never edit the baseline's statements once a database exists outside the tests.
- A new coordinator event kind the page should react to goes into `EVENT_KINDS` in `web/src/feed.ts`, or the page
  never re-reads the state.
- A new multipart route needs its entry in `server/forms.py` `body_limit`, or requests above 64 KiB answer 413.
  When touching an area, check its existing multipart routes too (`PUT /api/storyboard/start` had none for a
  slice), and test them with a body above 64 KiB: a small fixture image hides the limit.
- A new route is listed in `docs/http-api.md` in the same commit; a new process, package, table, `.local` folder or
  rule updates `ARCHITECTURE.md` in the same commit.
- `domain/` is the pure core (the coordinator, `types.py`, `references.py`, `lora_bindings.py`, `storyboard.py`,
  `takes.py`): every module there imports only the stdlib, `domain.*`, `steering.scene_context` and
  `steering.typed_words`, imports inside functions included (`tests/unit/test_scene_runtime.py::test_domain_is_pure`);
  pass recipe facts in through `CoordinatorConfig`. The runtime and every module that needs another package live in
  `application/` (`runtime*.py`, `models_in_use.py`, `storage.py`, `scene_model.py`); other packages
  import the runtime from `application/runtime.py`. The app process never imports torch.
- The media reclaimer plans inside the runtime lock and removes on the `scene-gc` thread after it: a test that
  checks the disk, the asset rows or `media_status()` after a publish, an epoch change or a discard first calls
  `rt.wait_reclaimed()` (`collect_media`, `delete` and `playback_release` wait themselves), also a test that calls
  runtime internals with job ids the runtime does not know. A `deleted` asset row is
  purged by a later run, so assert that it is gone, not that it stays. Folder trees the app writes are removed with
  `media/trees.py` `remove_tree(path, root=...)`, never `shutil.rmtree` in the media and storage modules.
- Every collaborator the runtime calls is declared in `application/runtime_ports.py` and called directly (no `getattr`
  probe: `tests/unit/test_ports.py` fails on one). A fake derives from its port's `...Cannot` base: each optional
  member raises `Unsupported` (`or_cannot` maps it to the old default) and a capability flag follows the fake's
  override. A port member is a method: a fake that sets it to a plain value (`stills.resident = True`) breaks it.
- GPU work goes through the one GPU owner (`application/runtime_gpu.py` `GpuOwner`): ask `refusal(GpuWork.X)` at
  submission; work outside the coordinator registers `claim` when accepted and `release`s it before it sets its
  final state (a test that waits for the state then asks the GPU must find it free).
- User-facing text names no slice code, bundle id or exception class: slice codes belong in comments only
  (`tests/unit/test_plain_words.py` scans web string literals).
- What the page checks before sending comes from the code that enforces it (`GET /api/page-rules`,
  `GET /api/uploads/limits`).
- A request the worker accepts must be byte for byte the earlier request when a new option is off. The protocol caps a
  progress message's step counts at 1000.
- The runtime lock holds one renderer call by design: a scene start's cancel of the replaced scene's render and
  previews writes one line under the GPU client's lifecycle lock and never waits. Every other renderer call stays
  outside the runtime lock.
- Model picks: a video pick applies at the next scene start; anything that renders without a live scene (a preview
  for the next scene) adopts the pending picks exactly as a scene start does. A pick's key is a prefix and up to three
  Windows names (`models/picks.py` `MAX_KEY`, `MAX_NAME`).
- `IATDN_DISABLE_OVERRIDES` ignores the overlay for tests and measurements; under it a user's plain LoRAs are not
  in the bundle, so their switches are refused there.
- Starlette's `JSONResponse` refuses NaN and infinity: such a float in a view is a 500.
- `immutable` cache headers need globally unique URLs; per-database counters are not (media URLs carry a content tag).
- A worker-only environment variable is named `IATDN_GPU_WORKER_*` (dropped by prefix when inherited, set by the
  client).
- Same-size rewrites within one mtime tick defeat per-(path, size, mtime) hash caches: tests bump mtime with
  `os.utime`.
- Loading a module with `importlib.util` that defines a dataclass: put it in `sys.modules` before `exec_module`.

## Committing, pushing and installing

- Stage exact paths; one coherent commit per bounded change; never amend or rewrite history; no tags.
- A path already staged as deleted (`git rm`) breaks a pathspec-list `git add` (`git add -- <paths>` from
  `git status --porcelain` stops with "pathspec did not match"), and a following `; git commit` then commits only what
  was staged before. Stage the rest with `git add -A -- <dirs or files>` (or leave the deleted paths out of the list),
  and chain the commit with `&&`.
- Work reaches `main` through pull requests. Each queue step is an issue in the current milestone ("1.0.0 RC 1",
  then "1.0.0"), and each slice of it a sub-issue in the same milestone. The label "in progress" goes only on the sub-issue (or an issue without
  sub-issues) being worked on now, never on a step's issue that has sub-issues: the step's progress shows in its
  sub-issue count. The label leaves by itself when an issue closes (`.github/workflows/issue-labels.yml`). A
  branch made with `gh issue develop <issue> --name <branch> --base main` is linked to that issue, and merging any pull
  request from it closes that issue as completed. So link a slice's branch only to the one issue its pull request is
  sure to close, or leave the branch unlinked; the pull request's "Closes #n" and "Refs #n" lines decide the rest. An
  issue that may end as a measured limit is never the linked one. Never make a branch from a step's issue that has
  slices to go. The supervisor closes the step's issue with its last sub-issue.
- The queue is read from GitHub with `gh` (milestones, sub-issues, "blocked by" links), never from agent memory or a
  local file. A slice's sub-issue exists before its work starts; a problem found on the way becomes an issue or a
  sub-issue, in plain words. A private detail (a user's files or content) or a security problem not yet fixed never
  goes in an issue.
- A builder pushes only to its branch, fast-forward, in one line that stops when the outgoing check (the user's own
  file names) fails: `python -I <clone>/scripts/check_outgoing.py <clone> && git -C <clone> push origin HEAD:refs/heads/<branch>`
- The supervisor opens the pull request, in the milestone, its body saying "Closes #<sub-issue>"; merges it with
  "Rebase and merge" only when every check has passed and
  `gh api "repos/<owner>/<repo>/code-scanning/alerts?state=open&ref=refs/pull/<n>/merge"` returns none (a finding is
  fixed in the same pull request, never dismissed); then installs from `main` ("Updating a checkout in use").
- A release pull request gets no code scanning (a workflow opened it): before it is offered to the project owner,
  check that it changes only the version places, `.release-please-manifest.json` and `CHANGELOG.md`. After it merges,
  update the "Current version" line in the current milestone's description.
- Versions follow semantic versioning (now 0.1.0) and are set by release-please, never by hand in a pull request.
  Before 1.0.0 a feature bumps MINOR and a fix PATCH. release-please keeps a release pull request open with the next
  version and the CHANGELOG; only the project owner approves merging it, which tags the version and creates the
  GitHub Release. The only tags are the release candidate's v1.0.0-rc.1 (a GitHub prerelease, for the project
  owner) and v1.0.0, both cut that way with the project owner's yes. No other tags.
- Commit messages follow Conventional Commits (release-please reads each commit that is rebased onto `main`):
  `feat(<area>): ...` for a user-visible feature or behaviour change, `fix(<area>): ...` for a fix, `docs:`, `test:`,
  `refactor:` or `chore:` for the rest; `!` after the type, or a `BREAKING CHANGE:` footer, for a change that breaks
  an existing install.
- `scripts/check_outgoing.py` reads every line of `git diff origin/main..HEAD`, context and deleted lines included.
  It fails on user-folder paths, on anything shaped like a Hub token, on the Hub token prefix outside the reviewed
  names (`NAMES` in the script, each only as written, in its own case and as a whole word: the two identifiers in
  `imagegen/detect.py`; ltx-core's packed-asset prefix, its value and its upper-case constant, in
  `models/text_encoder_code.py` and its tests; the doctor's sign-in command constant and sign-in check; and the Hub
  environment variables that `models/downloader.py` and the doctor set or name) and on an empty diff. So name new
  identifiers without that prefix, don't edit within three lines of the prefixed names that are not reviewed (the
  variable-name prefix `inference/client.py` `worker_environment` drops; in `models/downloader.py`, the Hub CLI's
  path variable in `access_message` and the Hub's download function), and run the check before the final commit. A
  new reviewed name is an exact identifier that is not a secret, and needs the project owner's yes.
- On any hit, stop and report it; never change the check to get past it. Only the supervisor may push past a hit,
  and only when it is on a deleted line: added and context lines must stay clean.
- After adding packages to the venv, re-run the training import probe: the trainer's venv borrows the app's
  packages, and a new package once broke training. Never edit `training/requirements.txt` casually: its SHA-256 is
  in the training environment's stamp (a rebuild, with downloads).

### Updating a checkout in use

The supervisor does this after a push is accepted, so that the user only has to start the app. Stop at the first
step that fails.

1. Nothing listens on the app's port, and `git status --porcelain --untracked-files=no` is empty.
2. `git pull --ff-only`: check its exit code and the new HEAD.
3. With the checkout's `.venv` Python: `-I -m i_am_the_director_now.doctor --install-check` (read-only and offline).
   Exit 0 with no output means the next start runs no setup; report anything else as what will happen at the next
   start.
4. When `uv.lock` or `pyproject.toml` changed: `uv sync --locked --offline`, then the same with `--check`. Use uv
   from `components.lock.toml` `[uv] install_dir`, with `UV_PROJECT_ENVIRONMENT=<checkout>\.venv`,
   `UV_CACHE_DIR=<checkout>\.local\cache\uv` and `UV_PYTHON_DOWNLOADS=never`. A changed `pyproject.toml` needs it
   too: without it the doctor's `venv-sync` check fails.
5. When the web changed, in `web`: `npm ci --prefer-offline --no-audit --no-fund` with
   `npm_config_cache=<checkout>\.local\cache\npm` (never `--offline`: it empties `node_modules` and then fails),
   `npm run build`, then `ops web-stamp write --node <bare version>`.
6. `ops web-stamp check --node <bare version>`.
7. With the checkout's `.venv` Python and `-I`, import every `i_am_the_director_now.server` and
   `i_am_the_director_now.application` submodule, `__main__` and each changed module that never needs torch.
   `git status --porcelain --untracked-files=no` is still empty.

## Lessons

- Concrete examples in an LLM system prompt act as an answer key for a test fixture that matches them. Measure
  prompt quality with held-out instructions and images, and grep prompts for fixture descriptors. Sample a CPU
  director change several times (temperature 1.0) before spending a GPU run on it.
- Before saying a control is missing, or giving a UI action new semantics, read what the code already does (picks,
  settings keys, the component).
- When an experiment fails informatively, learn what it teaches before trying another value; no parameter hunting.
- Attribute a bad render before changing code: a plain (non-character) LoRA can break scenes on its own (garbled
  first frames, a new location, a younger face, a stalled action); switch LoRAs off to attribute.
- An end keyframe whose words describe too little movement makes the video stay put and the keyframe fade in at the
  end; the fix is the words, not the guide.
- LTX-2.5's position range is 20 s: at most 481 render frames; a continuation publishes at most 19 s (it carries
  about 1 s of the previous segment); a render shorter than 48 frames is refused.
- Upstream LTX image conditionings are centre-cropped to the canvas: check the decoded still before blaming a
  strength.
- A "dry run" of a script whose real mode has side effects is checked to be dry before it runs.
- Do not delete a slice's GPU run data before the supervisor accepts it; a follow-up may need its requests.

## UI wording

- A status line or a disabled button's reason states the specific current fact and what the user can do next
  ("Beat 2 is being made; beat 3 waits."), or says nothing. Never a line listing every possible state.
- Name actions by what they start: a button that sends work to the video model says so ("Make the video (3 beats)"),
  distinct from making pictures with the image model.
- Design an interaction from the user's task first: what is the user trying to do, and why? Write that down before
  choosing controls, then check each screen state against established UX principles (one obvious next action,
  visible and specific status, error prevention over error messages, user control and undo, recognition over recall,
  consistent terms, progressive disclosure). Accept UI work with a task walkthrough in the real page, not only with
  tests.
