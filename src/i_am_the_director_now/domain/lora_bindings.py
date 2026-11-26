"""Identity LoRA triggers in the prompt (post-S13 I6): what a binding does to a revision's LTX prompt.

Pure values and functions (no I/O); the coordinator applies them. A binding ties a subject reference to
an identity LoRA the launch loaded (``domain/references.py``) and puts its trigger where that person is named.
Since post-S13 L1 a LoRA given to a cast actor is fused only into the renders whose cast includes that actor, and
(L1b) a loaded LoRA given to no actor into every render (see the end of this module); a binding on a plain photo
(before R1) adds the trigger and does not decide where the LoRA is fused.

**What is guaranteed (director on).** For every subject of the revision's usable reference set that is
bound to a loaded identity LoRA with a usable trigger (:func:`~.references.usable_trigger`), the prompt
sent to the GPU worker contains that trigger verbatim:

1. after **every** occurrence of the subject's label in the director's prompt, as `` (trigger)``: the
   labelled scene description ``Anna: ...`` becomes ``Anna (ohwx woman): ...`` and an action that names
   her, ``Anna smiles``, becomes ``Anna (ohwx woman) smiles``. An occurrence is the label exactly as the
   user wrote it (case-sensitive) as a whole word (no letter, digit or underscore on either side), not
   already followed by `` (trigger)`` (such an occurrence is kept as it is); longer labels are matched
   first and inserted text is never matched again;
2. if the prompt names the subject nowhere (for example a requested appearance update rewrote the
   description without the labels), ``Label (trigger).`` is put before the prompt, in slot order.

Nothing else of the prompt changes. The identity-hold slot convention (``Image 1: Anna.``,
``references.reference_prompt``) is added after this, unchanged. A result longer than
:data:`~.references.MAX_PROMPT_CHARS` is not made (the prompt goes unchanged and the record says why).
A binding without a usable trigger inserts nothing. **Director off** (direct mode): the typed text is
sent exactly as typed; nothing is inserted, and the page shows the bound triggers as a hint instead.

Each revision records what happened under ``triggers`` in its reference record (``references_json``).
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from i_am_the_director_now.domain.references import LORA_BOUND, MAX_PROMPT_CHARS

MODE_DIRECTOR = "director"
MODE_DIRECT = "direct"
DIRECT_NOTE = "director off: the prompt is sent exactly as typed; nothing is inserted (the page shows the triggers)"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def bound_slots(record: dict[str, Any] | None) -> list[dict[str, Any]]:
    """The bound slots of a revision's reference record, in slot order (``ref_id, label, lora, trigger``).

    Post-S13 U3: one entry per person: a person with several photos (the same label) is bound once, by its first
    bound slot, so its trigger is inserted once per mention.
    """
    out = []
    seen: set[str] = set()
    for slot in (record or {}).get("slots", ()):
        lora = slot.get("lora")
        person = " ".join(str(slot["label"]).split()).casefold()
        if lora and lora.get("status") == LORA_BOUND and person not in seen:
            seen.add(person)
            out.append({"ref_id": slot["ref_id"], "label": slot["label"], "lora": lora["id"],
                        "trigger": lora.get("trigger")})  # fmt: skip
    return out


def has_bindings(record: dict[str, Any] | None) -> bool:
    """Whether any slot of the record is bound (usable or not)."""
    return any(slot.get("lora") for slot in (record or {}).get("slots", ()))


def insert_triggers(prompt: str, appearance: str | None, slots: Sequence[dict[str, Any]]) -> tuple[str, dict[str, Any]]:
    """The director's ``prompt`` with each bound subject's trigger inserted (see the module), and the record.

    ``appearance``: the scene description the prompt starts with (it tells description from action in
    the record's counts); ``slots``: :func:`bound_slots`.
    """
    items = [s for s in slots if s.get("trigger")]
    report: dict[str, Any] = {"mode": MODE_DIRECTOR, "director_prompt_sha256": _sha(prompt), "inserted": []}
    if not items:
        report["prompt_sha256"] = report["director_prompt_sha256"]
        return prompt, report
    head = (appearance or "").strip()
    split = len(head) if head and prompt.startswith(head) else 0
    order = sorted(range(len(items)), key=lambda i: -len(items[i]["label"]))
    # Per label: the whole word, then (optionally) the trigger already there, which is kept as it is.
    pattern = re.compile("|".join(
        rf"(?P<g{i}>(?<!\w){re.escape(items[i]['label'])}(?!\w))(?P<t{i}>\s*\({re.escape(items[i]['trigger'])}\))?"
        for i in order
    ))  # fmt: skip
    counts = [[0, 0, 0] for _ in items]  # description, action, already there

    def insert(match: re.Match[str]) -> str:
        index = next(i for i in order if match.group(f"g{i}") is not None)
        if match.group(f"t{index}") is not None:
            counts[index][2] += 1
            return match.group(0)
        counts[index][0 if match.start() < split else 1] += 1
        return f"{match.group(0)} ({items[index]['trigger']})"

    out = pattern.sub(insert, prompt)
    missing = [i for i in range(len(items)) if sum(counts[i]) == 0]
    if missing:
        out = " ".join(f"{items[i]['label']} ({items[i]['trigger']})." for i in missing) + " " + out
    if len(out) > MAX_PROMPT_CHARS:
        report["prompt_sha256"] = report["director_prompt_sha256"]
        report["not_inserted"] = f"the prompt with the triggers would exceed {MAX_PROMPT_CHARS} characters"
        return prompt, report
    report["prompt_sha256"] = _sha(out)
    report["inserted"] = [
        {"ref_id": item["ref_id"], "lora": item["lora"], "trigger": item["trigger"], "description": counts[i][0],
         "action": counts[i][1], "already": counts[i][2], "prefix": i in missing}
        for i, item in enumerate(items)
    ]  # fmt: skip
    return out, report


def direct_record(slots: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """A direct revision's trigger record: nothing inserted; the triggers it could have typed."""
    return {"mode": MODE_DIRECT, "inserted": [], "note": DIRECT_NOTE,
            "hint": [{"ref_id": s["ref_id"], "lora": s["lora"], "trigger": s["trigger"]} for s in slots
                     if s.get("trigger")]}  # fmt: skip


# --- which identity LoRAs a render fuses (post-S13 L1, L1b) ----------------------------------------------------------
#
# The Owner's decision R1 ("a LoRA enters a scene only with its cast actor") and his agreement that "the video model and
# lora being segment based": a LoRA given to a cast actor is fused only into the renders whose revision's reference set
# holds that actor (an actor's slot whose LoRA this launch loaded). L1b (the coordinator's fix-forward of L1): a loaded
# LoRA given to NO actor is fused into every render, as before L1 (its Settings switch decides whether it loads at all);
# giving it to an actor moves it to that actor's segments, taking it away moves it back. The GPU bundle with a render's
# LoRAs fused is derived once per model selection for every base bundle (the plain bundle and each identity-hold bundle)
# and every set of loaded identity LoRAs (``CastBundles``: base bundle id -> sorted LoRA ids -> bundle id,
# ``resolver.with_cast``: the id depends only on the set). A change applies from the next revision, like any reference
# change; the GPU client switches the worker before that render (one reload). L1c: a trained (person) LoRA is never
# global: only the segments of the actor that has it now fuse it (a deleted actor's, an unbound one's or one on disk
# without an actor: none).

CastBundles = Mapping[str, Mapping[tuple[str, ...], str]]


def cast_lora_ids(images: Iterable[Any], loaded: Iterable[str]) -> tuple[str, ...]:
    """The identity LoRAs a render of ``images`` (a revision's usable reference set) fuses: those bound to a cast
    actor's slot and loaded by this launch, sorted. A binding on a plain photo (before R1) adds none (the LoRA is then
    fused into every render only when no actor has it, :func:`fused_lora_ids`)."""
    ids = set(loaded)
    return tuple(sorted({r.lora_id for r in images if getattr(r, "actor_id", None) and r.lora_id in ids}))


def fused_lora_ids(images: Iterable[Any], loaded: Iterable[str], actor_bindings: Iterable[tuple[str, str]],
                   person: Iterable[str] = ()) -> tuple[str, ...]:
    """The identity LoRAs a render of ``images`` fuses (post-S13 L1b, L1c), sorted.

    ``actor_bindings``: the cast's ``(actor_id, lora_id)`` pairs now; ``person``: the loaded trained (person) LoRAs.
    A cast actor's slot in ``images`` brings the LoRA that actor has now (a deleted actor, or one whose LoRA was taken
    away or changed, brings none); every loaded LoRA no actor has is fused too, except a trained (person) LoRA, which
    is never fused into every render."""
    ids = set(loaded)
    pairs = set(actor_bindings)
    given = {lora for _, lora in pairs}
    cast = {r.lora_id for r in images if getattr(r, "actor_id", None) and (r.actor_id, r.lora_id) in pairs
            and r.lora_id in ids}  # fmt: skip
    return tuple(sorted((ids - given - set(person)) | cast))


def cast_bundle(cast_bundles: CastBundles | None, base: str, lora_ids: Sequence[str]) -> str:
    """The bundle a render on ``base`` with the identity LoRAs ``lora_ids`` uses (``cast_bundles`` None: a runtime
    that knows no per-cast bundles, every render on ``base``). Raises ValueError for a set it does not know."""
    if not lora_ids or cast_bundles is None:
        return base
    try:
        return cast_bundles[base][tuple(lora_ids)]
    except KeyError:
        raise ValueError(f"no GPU bundle is known for {base} with identity LoRA(s) {', '.join(lora_ids)}") from None


def cast_bundles_problem(cast_bundles: CastBundles | None, base: str, loaded: Iterable[str]) -> str | None:
    """Why ``cast_bundles`` cannot serve renders on ``base`` with every set of the ``loaded`` identity LoRAs (None:
    it can, or the runtime knows no per-cast bundles)."""
    ids = sorted(set(loaded))
    if cast_bundles is None or not ids:
        return None
    known = cast_bundles.get(base, {})
    for mask in range(1, 1 << len(ids)):
        key = tuple(ids[i] for i in range(len(ids)) if mask >> i & 1)
        if key not in known:
            return f"no GPU bundle is known for {base} with identity LoRA(s) {', '.join(key)}"
    return None


def cast_of(cast_bundles: CastBundles | None, bundle_id: str) -> tuple[str, tuple[str, ...]]:
    """``(base bundle, identity LoRA ids)`` of a known bundle (an unknown one is its own base, with none)."""
    for base, by_cast in (cast_bundles or {}).items():
        if bundle_id == base:
            return base, ()
        for key, derived in by_cast.items():
            if derived == bundle_id:
                return base, key
    return bundle_id, ()
