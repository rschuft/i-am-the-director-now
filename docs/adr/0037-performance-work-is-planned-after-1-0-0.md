---
status: accepted
date: 2026-12-04
decision-makers: the project owner
---

# Performance work, quality and speed, is planned after 1.0.0 in its own milestone

## Context and Problem Statement

The build-first policy said that further end-to-end performance tuning was not planned (`AGENTS.md` "Policy";
`docs/architecture.html` "Non-negotiable contracts", "Build-first policy": "Further end-to-end latency tuning is not
planned"), and the quality gaps that the first attempts did not move were closed as known limits, "looked at again
after 1.0.0" without saying where (`CONTRIBUTING.md`). Is work on how well and how fast the app works planned at all,
and when?

## Decision Drivers

* The first release comes first: the work leads to a release candidate, then 1.0.0.
* The known limits were measured and recorded; they need a place where they are looked at again.
* The rules that keep the work small and safe still hold: no comparative frameworks or runtime bake-offs; RAM and VRAM
  guards are hard gates; render time is measured and reported, never a pass/fail ceiling.

## Considered Options

* Plan performance work, the quality of the director's and the video model's results and the app's speed and
  resources, after 1.0.0 in a milestone of its own (chosen).
* Keep it unplanned.

## Decision Outcome

Chosen, by the project owner on 2026-12-04: the fourth milestone,
[Performance](https://github.com/rschuft/i-am-the-director-now/milestone/4), holds the work after 1.0.0 on quality
(the director's and the video model's) and on speed and resources. Its first item is
[#131](https://github.com/rschuft/i-am-the-director-now/issues/131), the review of the known limits; #133 to #135 are
speed items.

* **Until 1.0.0 the current rule stands:** no further end-to-end performance tuning; a quality gap the first attempts
  did not move is closed as a known limit, with its figures.
* **After 1.0.0** that work is planned in the Performance milestone, one issue at a time, like any other work.
* **Rules that still hold:** no comparative frameworks or runtime bake-offs; RAM and VRAM guards are hard gates
  (`host_memory.py`, `device_memory.py`); render time is measured and reported, never a pass/fail ceiling.

### Consequences

* Good: the known limits and the speed ideas have one place, after the first release.
* Good: the release is not held for tuning.
* Neutral: nothing changes before 1.0.0.

### Confirmation

A process decision: no test asserts it. `AGENTS.md` "Policy", `docs/architecture.html` "Non-negotiable contracts"
(Build-first policy) and `CONTRIBUTING.md` "How work is tracked" state it and link here; the Performance milestone
holds #131 and #133 to #135.

## More Information

* Authority: `docs/architecture.html` "Non-negotiable contracts" (Build-first policy), "CPU isolation, model context,
  and performance"; `AGENTS.md` "Policy"; `CLAUDE.md` "Product rules for agents" (correctness outranks render time).
* Related: ADR 0026 and ADR 0027 (the memory guards as hard gates).
