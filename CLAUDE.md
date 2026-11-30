@AGENTS.md

# Working rules for coding agents

AGENTS.md (imported above) holds the repository rules and the authority order. This file adds the working rules,
commands and known traps that agents learned while building the app. Paths are relative to the repository root.
Where to look first: [ARCHITECTURE.md](ARCHITECTURE.md) (the structural map and rules index), then
[docs/adr/](docs/adr/README.md) (why each rule exists), then `docs/architecture.html` (the requirements).

## The owner's rules (product authority)

- The owner's creations are private: never upload or examine them. App-controlled content is fair game.
  - Open to agents (list, explore, read headers): `.local/` itself, `.local/models/**` (downloaded models, LoRAs,
    overrides), `.local/tools`, `.local/upstream`, `.local/cache`.
  - Forbidden (never open, list, stat, glob, hash, query, copy or view; they hold the user's pictures or words):
    `.local/data` (the database), `.local/media`, `.local/logs` (session logs carry prompts), `.local/cast`,
    `.local/training`, and `.local/models/overrides/video/<model>/trained/` (LoRAs trained from the user's cast).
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
- No measurement gate before a switch the owner has decided: smoke it and report.
- Plain controls (for example a number input rather than a slider plus a toggle).
- Overrides (`.local/models/overrides/...`) are the owner's overlay, classified by provenance (placed by hand), not by
  kind; they mirror the system tree's shape; an override wins on the same name, otherwise the two are unioned,
  override first.
- Model files are used as they are; nothing gets converted.
- Fix forward; never create or keep undo or rollback scripts for approved moves or deletions.
- GPL projects: take ideas only, copy no code.
- The owner is the only user until release hardening; upgrade and retirement paths for other installs are
  release-hardening work. One-off clean-ups on the owner's machine are done directly, with approval.
- Clothing changes made by image edits are out of scope unless the owner asks; do not test them.

## The owner's running app

- The owner's app listens on port 8765. Before GPU work or touching the owner's checkout, check that nothing
  listens there; never send it a request.
- Never run `scripts/doctor.ps1`, `start.ps1`, `update.ps1` or `bootstrap.ps1` against real state: they write
  protected logs and state (the doctor opens the database and walks the media tree).
- A real app run writes into the real `.local/media` and database: use scratch roots instead
  (`IATDN_STATE_ROOT=<absolute dir>`, or `tests/windows_gpu/scratch_roots.py`).

## Building a slice in a side clone

- Work in `.local/cache/<slice>/clone` (cloned from origin), with TEMP, TMP and pytest `--basetemp` under
  `.local/cache/<slice>/tmp`. Set TEMP/TMP for every test run, focused ones too. Never write into the user temp
  folder (Git Bash `/tmp` and background-task output both land there).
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
  (the bare version, `24.19.0`, not `v24.19.0`); otherwise the doctor's `web` check fails.
- FFmpeg for tests and GPU runs is the one recorded in the main checkout's `.local\config\ffmpeg.json` (the setup may
  record a folder outside the repo), passed as `IATDN_TEST_FFMPEG_DIR` set to that exact folder (and the clone's record
  made with `ffmpeg_setup --dir` on it). Never rely on a PATH lookup. Known gap: `tests/checkout.py` falls back to
  PATH silently, even during `--collect-only`, when the variable is unset.
- FFmpeg for tests: `IATDN_TEST_FFMPEG_DIR=<folder with ffmpeg.exe and ffprobe.exe>` (`tests/checkout.py`);
  the FFmpeg setup records one with `python -I -m i_am_the_director_now.media.ffmpeg_setup --repo <clone> --dir <folder>`
  (with `--dir` it never downloads).
- A fresh clone checks text out as CRLF (`core.autocrlf=true`): edit helpers normalize CRLF to LF before exact
  matching; writing LF back is fine (the index stays LF). Set `core.longpaths true` in deep clones.
- Before deleting a slice folder, list its reparse points (pytest basetemps leave thousands of `*current` symlinks,
  some tests junctions), check every target stays inside, remove the links without following them, then the folder.

## Tests

| Tier | Command (from the clone) | Notes |
|---|---|---|
| Default (unit + contract) | `.venv\Scripts\python.exe -I -m pytest -q --basetemp <slice tmp>` | serial is the reference run; a single `-q` keeps the count line |
| Real GPU | `-m windows_gpu <file>` | only after inference or weight changes; see "GPU runs" |
| Live director | `-m director_live <file>` | the real CPU director, no GPU; assert rates, not exact outputs |
| Page rules | `node_modules/.bin/vitest run` in `web/` | node environment, no jsdom; `react-dom/server` renders components |

- The serial full suite takes about ten minutes. Run nothing else beside it (browser timing tests flake under load),
  and never edit `src` while it runs.
- `pytest -n auto` is opt-in (pytest-xdist); tests marked `serial` are left out of it and run with `-m serial`.
- Counting a full run: the default addopts deselect 30 tests (the `windows_gpu` and `director_live` markers); report
  "N passed, S skipped, 30 deselected" and compare against a baseline counted the same way. Every other test runs
  inside the normal basetemp (the repo-root settings test fakes the folders above its temp folder, so a basetemp
  inside a checkout is fine).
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
- A new test placed right after a `@pytest.mark.parametrize(...)` block steals the decorator.
- To account for added or removed tests, diff `pytest --collect-only -q` ids before and after.

## GPU runs

- Headless, in the foreground (a background shell can be reaped under low free memory), under
  `tests/windows_gpu/memwatch.py --out <dir> -- <absolute python.exe> ...` with its 6 GiB free-RAM floor, and the
  smokes' 1.5 GiB VRAM headroom guard. Never lower the floor without the owner's explicit yes.
- One narrow smoke with real assets; re-run expensive checks only after relevant inference or model changes.
- Model access from a side clone (a local procedure): junctions `<clone>\.local\{models,tools,upstream}` to the main
  checkout's `.local\...` (`mklink /J`), the main `.local\cache\model-hashes.json` copied, an own FFmpeg record.
  Remove the junctions (`cmd /c rmdir`) before any pytest run and before deleting the clone: drive GPU work through
  `start_scene_runtime(scratch_settings(...))` drivers, never `python -m i_am_the_director_now` or `start.ps1` in a
  junctioned clone.
- Defects that show only on the owner's model selection (his overrides and plain LoRAs) do not reproduce on the
  official files: reproduce on his selection first, then A/B with `IATDN_DISABLE_OVERRIDES=1` and the plain LoRAs
  switched off through the app's picks.
- "The owner's picks" live in his database (protected): a scratch root has none. There, without picks, each slot takes
  its candidates in case-insensitive name order, so with two transformer overrides the first by name wins (not
  necessarily his). Pick the file by name in the driver (`runtime.set_model_pick("transformer", <file name>)`), switch
  his plain LoRAs off the same way when the dispatch says so, and record the picks in the run's evidence. The GPU
  smokes take those names at run time (`tests/windows_gpu/smoke_picks.py`: `IATDN_SMOKE_TRANSFORMER`,
  `IATDN_SMOKE_LORAS_OFF`, or a smoke's `--transformer`): never commit the names of the owner's own files; tests,
  docs and fixtures use made-up names (post-S13 W48b).
- Image edits can change clothing on their own (the image model's known behaviour). Keep that out of evidence:
  cut sheets to the upper body (`dev/w41_keyframes/analyze.py` `UPPER`), and never test clothing changes.
- Same seed, prompt and inputs give bit-identical decoded video across processes; compare streams with
  `ffmpeg -map 0:v:0 -c copy -f md5 -` (the near-silent audio differs slightly run to run).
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

- The schema is one baseline (schema 27, `persistence/migrations.py` `BASELINE_VERSION`, post-S13 W48a); a database
  from before it is refused with what to do, never migrated or changed. A new migration goes forward from the
  baseline: the next number (28, ...), an additive, nullable column or a new table (NULL means "as before"), and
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
- `IATDN_DISABLE_OVERRIDES` ignores the overlay for tests and measurements; under it the owner's plain LoRAs are not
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
- Push: fast-forward only to `origin main`, after the outgoing-diff sweep. The sweep is a local helper, not tracked
  (`.local/cache/l6/tmp/scripts/sweep.py <clone>`): it scans every line of `git diff origin/main..HEAD`, context
  included, and fails closed on user-folder paths and on any identifier containing the Hub token prefix (only two
  reviewed identifiers in `imagegen/detect.py` are allowed). So: name new constants without that prefix, never touch
  lines within three lines of the existing Hub environment names (in `inference/client.py`, `models/downloader.py`,
  the doctor), and run the sweep before the final commit.
- After a push the agent updates the owner's checkout (the owner only runs start): port 8765 free ->
  `git pull --ff-only` -> `uv sync` if `uv.lock` changed -> if web changed, `npm ci --prefer-offline --no-audit
  --no-fund` (never `--offline`: it fails after wiping `node_modules`) with `npm_config_cache=.local/cache/npm`,
  `npm run build`, then the web stamp (`ops web-stamp write|check --node <bare version>`) -> an import smoke of every
  `i_am_the_director_now.server` and `i_am_the_director_now.application` submodule plus `__main__`.
- After adding packages to the venv, re-run the training import probe: the trainer's venv borrows the app's
  packages, and a new package once broke training. Never edit `training/requirements.txt` casually: its SHA-256 is
  in the training environment's stamp (a rebuild, with downloads).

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
