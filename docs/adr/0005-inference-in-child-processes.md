---
status: accepted
date: 2026-11-17
decision-makers: the project owner
---

# Run inference in child processes; the server never imports torch

## Context and Problem Statement

CUDA initialization, tens of gigabytes of weights and minutes-long renders must not live in the process that serves
the page. How do the web server and the models share work?

## Decision Drivers

* A crash or out-of-memory failure of a model must not take the app, the page or the scene state with it.
* The server must stay responsive during a render.
* No large data should cross a process boundary.

## Considered Options

* Private child processes with a small line protocol (chosen).
* In-process inference inside request handlers: excluded ("No GPU work inside API process").
* A message broker, a job service or a second HTTP server: excluded as new frameworks.

## Decision Outcome

Chosen: one persistent LTX GPU worker child speaking newline-delimited JSON over stdin and stdout, one job at a time;
one llama.cpp child for the director; the image model and the LoRA trainer in their own children. A request carries
paths and parameters, never tensors, video or image bytes. Children start windowless in a kill-on-close job object
with bounded output. The server process never imports torch. A worker crash or a protocol violation ends the job and
starts a new worker generation within a restart budget.

Amended by W18 (2026-11-27): the worker starts with the first job that needs the video model and is then reused.

Amended by W47 (2026-11-29): the protocol has one `cancel` message; the worker stops the render it names at its next
denoising step or phase start, answers `CANCELLED` and keeps its models (ADR 0024).

### Consequences

* Good: a native crash is a failed job with a crash report, not a dead app.
* Good: the worker validates every request path against allowed roots, so the protocol is also a trust boundary.
* Bad: switching the worker's model bundle is a process restart and a reload.
* Bad: the protocol had no cancel message, so a render in flight ran to its end (until W47: a new starting picture
  now stops its replaced scene's render, ADR 0024; nothing else cancels a render).

### Confirmation

`tests/unit/test_api.py::test_api_process_never_imports_torch`,
`tests/unit/test_inference_client.py::test_server_side_inference_modules_do_not_import_torch`,
`tests/unit/test_scene_runtime.py::test_domain_never_imports_torch`, `tests/unit/test_inference_protocol.py`.

## More Information

* Authority: `docs/architecture.html` "Component responsibilities and boundaries", "Worker protocol
  (newline-delimited JSON, one persistent child)", "Non-negotiable contracts" (Render), "Contracts, scope and standing exclusions" (Rendering).
* Code: `inference/protocol.py`, `inference/client.py`, `inference/worker.py`, `childproc.py`, `imagegen/driver.py`,
  `training/driver.py`.
* Commits: `6dd09f9` (child processes, 2026-11-17), `3dc4ab1` (S03a, 2026-11-17), `b8eddee` (W18, 2026-11-27).
