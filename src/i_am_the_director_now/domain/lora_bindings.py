"""Identity LoRA triggers in the prompt (post-S13 I6): what a binding does to a revision's LTX prompt.

Pure values and functions (no I/O); the coordinator applies them. A binding ties a subject reference to
an identity LoRA the launch loaded (``domain/references.py``). The LoRA itself is fused at launch into
every render whether or not anything is bound to it (I3); a binding only puts its trigger where that
person is named.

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
from collections.abc import Sequence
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
