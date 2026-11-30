---
status: accepted
date: 2026-11-17
decision-makers: the project owner
---

# Run entirely on the user's PC and serve on loopback only

## Context and Problem Statement

The app turns a starting image and short directions into a continuous movie. It handles private pictures, a local GPU
and large model files. Where does rendering happen, and who can reach the app's HTTP interface?

## Decision Drivers

* The user's pictures, prompts and results stay on their machine.
* One user, one RTX-class GPU, one GPU job at a time.
* A browser page is the UI, so the HTTP surface must be safe against other web pages.

## Considered Options

* Local rendering, HTTP bound to the IPv4 loopback address, guarded requests (chosen).
* Cloud rendering, or a LAN-reachable server: named as out of scope in the requirements ("No cloud rendering").
* A second transport (WebSocket video, HTTP/2, a second HTTP server): excluded (`docs/architecture.html` "Contracts, scope and standing exclusions").

## Decision Outcome

Chosen: everything renders locally, and the server binds `127.0.0.1` only; the host is not configurable. Every request
must name the loopback host; a browser `Origin` must match it; `Sec-Fetch-Site` must be `same-origin` or `none`; every
state-changing request must carry a per-launch token held in an `HttpOnly`, `SameSite=Strict` cookie. No CORS header
is ever sent and WebSockets are refused. Realized in S00 (bind) and S07 (guard, 2026-11-18).

### Consequences

* Good: no account, no upload, no network exposure; DNS-rebinding and cross-site requests are refused before a route
  runs.
* Bad: the app is not reachable from another device, by design.
* Bad: the guard does not separate users or programs on the same PC. Any local client can read GET endpoints and can
  obtain the token from `GET /`. The app assumes the PC is the user's alone.

### Confirmation

`tests/unit/test_api.py` (host, origin and token checks); `tests/unit/test_api.py::test_api_process_never_imports_torch`.

## More Information

* Authority: `docs/architecture.html` "Purpose, requirements, and architectural decisions" (scope boundary; "binds HTTP
  only to 127.0.0.1"), "Browser transport" ("Validate Host/Origin and authorize state-changing requests").
* Code: `src/i_am_the_director_now/settings.py` (`host`), `server/security.py`, `server/api.py` (`uvicorn_config`).
* Commits: `92288ed` (S00, 2026-11-17), `ec50733` (S07, 2026-11-18).
