"""The user's model picks and the fallback chain of a slot (stdlib only).

The Owner's requests of 2026-11-24: "if more than one override is present, allow the user to pick and default to the
first found if no selection has been made", and "If no override is found (file disappears) fall back to the first one
found or fall all the way back to the default non-override."

**Picks.** When a slot holds more than one candidate (an override slot, the image models),
Settings › Models in use offers a choice. A pick is a candidate's NAME, stored with the app's preferences
(:data:`PREFERENCE_KEY`). With no pick the first found is used, in :func:`order` (case-insensitive name order).

**The chain** (:func:`run_chain`): the picked candidate -> the first usable one found in that slot -> nothing (the
caller's shipped default, no override). It is never silent: every step taken is a note, shown in Models in use and
recorded with each render.

**The GPU worker** selects the same bundle again in its own process: the app hands it the video picks it selected
with in :data:`PICKS_ENV` (canonical JSON), exactly like ``IATDN_DISABLE_OVERRIDES``.
"""

from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

from i_am_the_director_now.domain.user_error import UserError

PICKS_ENV = "IATDN_MODEL_PICKS"
PREFERENCE_KEY = "model_picks"
ORDER_RULE = "case-insensitive name order"
# The picker keys. Override slots use the slot's own name.
IMAGE_MODEL = "image-model"
VIDEO_MODEL = "video-model"  # the video model folder (<tree>\video\<model>)
DIRECTOR = "director"  # the language model folder the director runs (<tree>\language\<model>)
# A LoRA switched on or off by hand (the Owner's scope addition of 2026-11-24: "The redo of the layout and the lora
# directory structure should make it easier to provide default or override lora for either the image generation or the
# video."): ``lora-on:<base>:<name>`` -> ``on`` | ``off``. Without one, what the app picks by role stays on (an LTX LoRA
# loads; an image LoRA of a known role is chosen as before) and a LoRA of no known role stays off.
LORA_ON_PREFIX = "lora-on:"
# (the Owner's decision of 2026-11-25: "pick use cases for lora in the settings, so we can toggle them on or
# off as needed"): an image LoRA is switched per use, ``lora-use:<model>:<name>:<use>`` -> ``on`` | ``off``
# (``imagegen/detect.py`` USES). An image LoRA's old ``lora-on:<model>:<name>`` is read as the value of every use that
# has no ``lora-use:`` key (but Fit, ``detect.NOT_CARRIED``),
# until the first per-use switch replaces it (``application/models_in_use.set_pick``). The video
# LoRAs keep ``lora-on:``.
LORA_USE_PREFIX = "lora-use:"
ON, OFF = "on", "off"
# (the Owner's decision of 2026-11-27: "I need the strength to be adjustable in the app, not with flat files.")
# A LoRA's strength set in the app: ``lora-strength:<base>:<name>`` -> the number as text (an LTX LoRA's base is
# ``ltx-2.5``, an image LoRA's its image model), and an actor's LoRA by actor, ``actor-strength:<actor id>``, so that it
# carries over to the actor's next trained LoRA. Without one, the LoRA's file (``manifest.toml`` / ``image-model.toml``)
# gives it, else the default. The app's value is canonical text (:func:`strength_text`); the GPU worker reads the same
# text from :data:`PICKS_ENV` and so applies exactly the stored value.
STRENGTH_PREFIX = "lora-strength:"
ACTOR_STRENGTH_PREFIX = "actor-strength:"
# W87: an actor's picture LoRA strength (FLUX.2 [klein]), kept by actor like the video one so that a retrained picture
# LoRA keeps it: ``actor-picture-strength:<actor id>``. Without one: :data:`PICTURE_STRENGTH_DEFAULT`; 0 fuses nothing.
PICTURE_STRENGTH_PREFIX = "actor-picture-strength:"
PICTURE_STRENGTH_DEFAULT = 1.0
# W12b (the Owner's decision of 2026-11-27: "-2 to 2 will be fine for most LoRA. I know some slider concept LoRA
# expect a broader range, like -10 to 10 with .097 being a typical precision." and "Just use an input field and
# default to 1.00."): -10..10, kept to 3 decimals; a value outside the range is refused, never clamped.
STRENGTH_MIN, STRENGTH_MAX, STRENGTH_DECIMALS = -10.0, 10.0, 3
# The size of a key and of a choice (:data:`MAX_KEY`, :data:`MAX_NAME`) follows from what they are made of: see below
# :data:`FILE_SWITCH_PREFIX`.

T = TypeVar("T")


class PicksError(ValueError):
    """``IATDN_MODEL_PICKS`` cannot be read (set by the app only; a startup error, never ignored)."""


def normalized(value: Any) -> dict[str, str]:
    """The valid ``key -> name`` entries of a stored value (anything else is dropped)."""
    if not isinstance(value, Mapping):
        return {}
    return {k: v for k, v in value.items()
            if isinstance(k, str) and _KEY_RE.match(k) and isinstance(v, str) and 0 < len(v) <= MAX_NAME}  # fmt: skip


def from_env(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    raw = (os.environ if environ is None else environ).get(PICKS_ENV, "").strip()
    if not raw:
        return {}
    try:
        data = json.loads(raw)
    except ValueError:
        raise PicksError(f"{PICKS_ENV} is not JSON") from None
    if not isinstance(data, dict) or normalized(data) != data:
        raise PicksError(f"{PICKS_ENV} must map picker keys to candidate names")
    return data


def to_env(picks: Mapping[str, str]) -> str:
    return json.dumps(dict(sorted(normalized(picks).items())), separators=(",", ":"), ensure_ascii=False)


def subset(picks: Mapping[str, str], keys: Iterable[str] | Callable[[str], bool]) -> dict[str, str]:
    test = keys if callable(keys) else set(keys).__contains__
    return {k: v for k, v in normalized(picks).items() if test(k)}


def lora_switch_key(base: str, name: str) -> str:
    return f"{LORA_ON_PREFIX}{base}:{name}"


# W39 (the Owner's decision of 2026-11-29: "The switches are remembered per video model file"): a video LoRA switched
# on or off while one transformer file is chosen, ``lora-with:<video model>:<transformer file>:<LoRA name>`` ->
# ``on`` | ``off``. It applies whenever that file is the one used; without one the LoRA's ``lora-on:`` value (or its
# default) applies, so a switch set before W39 is kept. Neither a model folder, a file name nor a LoRA name can hold
# ":" on Windows, so the key splits unambiguously.
FILE_SWITCH_PREFIX = "lora-with:"
# W43 (the user could not switch a LoRA off: a W39 key with their real file names was longer than the request allowed):
# a choice is one candidate's name and every part of a key is one, and each is a Windows file or folder name: at most
# 255 characters (NTFS counts UTF-16 units, so the Python text of a valid name is never longer). The longest key is a
# per-file LoRA switch: its prefix and three names (video model folder, transformer file, LoRA) joined by ":"; every
# other key is a shorter prefix with at most three names (``lora-use:<model>:<name>:<use>``). The request bodies, the
# stored picks and the GPU worker's copy all take these sizes, so a pick that is accepted also reads back.
MAX_NAME = 255
MAX_KEY = len(FILE_SWITCH_PREFIX) + 3 * MAX_NAME + 2
_KEY_RE = re.compile(rf"^[^\x00-\x1f]{{1,{MAX_KEY}}}$")


def file_switch_key(model: str, model_file: str, name: str) -> str:
    return f"{FILE_SWITCH_PREFIX}{model}:{model_file}:{name}"


def with_file_switches(picks: Mapping[str, str], base: str, model: str, model_file: str) -> dict[str, str]:
    """``picks`` as the LoRA selection reads them while ``model_file`` of video model ``model`` is used: each of its
    ``lora-with:`` values in place of the LoRA's ``lora-on:<base>:`` one (the per-file keys themselves dropped)."""
    prefix = f"{FILE_SWITCH_PREFIX}{model}:{model_file}:"
    out = {k: v for k, v in normalized(picks).items() if not k.startswith(FILE_SWITCH_PREFIX)}
    for key, value in normalized(picks).items():
        if key.startswith(prefix) and value in (ON, OFF):
            out[lora_switch_key(base, key[len(prefix):])] = value
    return out


def lora_use_key(base: str, name: str, use: str) -> str:
    """An image LoRA's per-use switch."""
    return f"{LORA_USE_PREFIX}{base}:{name}:{use}"


def switches(picks: Mapping[str, str], base: str) -> dict[str, bool]:
    """The LoRAs of ``base`` switched on (True) or off (False) by hand, by name."""
    prefix = f"{LORA_ON_PREFIX}{base}:"
    return {k[len(prefix):]: v == ON for k, v in normalized(picks).items() if k.startswith(prefix) and v in (ON, OFF)}


def strength_key(base: str, name: str) -> str:
    """A LoRA's strength set in the app."""
    return f"{STRENGTH_PREFIX}{base}:{name}"


def actor_strength_key(actor_id: str) -> str:
    """An actor's LoRA strength set in the app (whichever LoRA the actor has)."""
    return f"{ACTOR_STRENGTH_PREFIX}{actor_id}"


def picture_strength_key(actor_id: str) -> str:
    """An actor's picture LoRA strength set in the app (whichever picture LoRA the actor has)."""
    return f"{PICTURE_STRENGTH_PREFIX}{actor_id}"


def picture_strength(picks: Mapping[str, str] | None, actor_id: str) -> float:
    """The strength an actor's picture LoRA is fused at: the app's value, else :data:`PICTURE_STRENGTH_DEFAULT`."""
    value = strength_value((picks or {}).get(picture_strength_key(actor_id)))
    return PICTURE_STRENGTH_DEFAULT if value is None else value


def is_strength_key(key: str) -> bool:
    """A video LoRA's strength key (the video selection's; a picture strength is an image job's, never one)."""
    return key.startswith((STRENGTH_PREFIX, ACTOR_STRENGTH_PREFIX))


class StrengthRejected(UserError, ValueError):
    """A LoRA strength the app does not take; the message is user-facing."""


def checked_strength(value: Any) -> float:
    """A strength the app may store: a finite number in :data:`STRENGTH_MIN`..:data:`STRENGTH_MAX`, rounded to
    :data:`STRENGTH_DECIMALS` decimals (W12b: 0.097 stays exactly 0.097). Raises StrengthRejected for anything else (a
    bool, text, NaN, infinity, or a number outside the range: refused, never clamped)."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise StrengthRejected(f"a LoRA strength is a number from {STRENGTH_MIN:g} to {STRENGTH_MAX:g}")
    try:
        value = float(value)
    except OverflowError:  # a whole number that no float can hold
        value = math.inf if value > 0 else -math.inf
    if not math.isfinite(value) or not STRENGTH_MIN <= value <= STRENGTH_MAX:
        raise StrengthRejected(f"a LoRA strength is a number from {STRENGTH_MIN:g} to {STRENGTH_MAX:g}, not {value!r}")
    return round(value, STRENGTH_DECIMALS) + 0.0  # + 0.0: -0.0 is stored as 0.0


def strength_text(value: float) -> str:
    """The stored text of a strength (exact: ``float(strength_text(x)) == x``)."""
    return repr(float(value))


def strength_value(text: Any) -> float | None:
    """A stored strength, or None when there is none or it cannot be read (then the file's value applies)."""
    if not isinstance(text, str):
        return None
    try:
        value = float(text)
    except ValueError:
        return None
    if not math.isfinite(value) or not STRENGTH_MIN <= value <= STRENGTH_MAX:
        return None
    return value


def strengths(picks: Mapping[str, str], base: str) -> dict[str, float]:
    """The strengths set in the app for the LoRAs of ``base``, by LoRA name."""
    prefix = f"{STRENGTH_PREFIX}{base}:"
    out = {}
    for key, text in normalized(picks).items():
        value = strength_value(text) if key.startswith(prefix) else None
        if value is not None:
            out[key[len(prefix):]] = value
    return out


# W23b: an actor's strength is handed to the selection under its own name, ``lora-strength:<base>:<lora id>@actor``
# (a LoRA id never holds "@"), so the selection applies it to an actor LoRA only: a LoRA of no declared role that an
# actor was given before it became a plain video LoRA takes its strength from Settings alone.
ACTOR_MARK = "@actor"


def actor_lora_strength_key(base: str, lora_id: str) -> str:
    """The key the selection reads the strength of an actor's LoRA under (:func:`with_actor_strengths`)."""
    return strength_key(base, f"{lora_id}{ACTOR_MARK}")


def with_actor_strengths(video: Mapping[str, str], stored: Mapping[str, str], actor_loras: Iterable[tuple[str, str]],
                         base: str) -> dict[str, str]:  # fmt: skip
    """The video picks a selection uses: ``video`` with each actor's strength (``actor-strength:<actor>`` among the
    ``stored`` picks) as the strength of the LoRA that actor has now (``actor_loras``: ``(actor id, LoRA id)`` pairs),
    under :func:`actor_lora_strength_key`. For an actor LoRA it wins over one set for the LoRA itself; a plain video
    LoRA never takes it (``overrides.select_lora_slot``). The GPU worker gets the result."""
    out = dict(video)
    stored = normalized(stored)
    for actor_id, lora_id in sorted(actor_loras):
        value = strength_value(stored.get(actor_strength_key(actor_id)))
        if value is not None and lora_id:
            out[actor_lora_strength_key(base, lora_id)] = strength_text(value)
    return out


def order(names: Iterable[str]) -> list[str]:
    """The deterministic "first found" order: case-insensitive name order (ties by the exact name)."""
    return sorted(names, key=lambda n: (n.lower(), n))


@dataclass(frozen=True)
class Outcome(Generic[T]):
    """What a slot's chain chose: ``name``/``value`` (None: nothing usable, the caller's default) and its notes."""

    candidates: tuple[str, ...]
    picked: str | None
    name: str | None
    value: T | None
    notes: tuple[str, ...]
    refused: tuple[tuple[str, str], ...]  # (name, reason) of every candidate tried and refused, in order

    @property
    def fallback(self) -> bool:
        """The pick was not used (gone or refused), or nothing was usable."""
        return self.name is None or (self.picked is not None and self.name != self.picked)


def run_chain(
    candidates: Sequence[str], picked: str | None, attempt: Callable[[str], T],
    refused: tuple[type[BaseException], ...], *, default: str = "the shipped default (no override)",
    reason: Callable[[BaseException], str], keep_order: bool = False,
) -> Outcome[T]:
    """Try ``picked`` (when it is a candidate), then every other candidate in :func:`order` (``keep_order``:
    in the given order, e.g. override files before system files); the first ``attempt`` that does not raise one of
    ``refused`` wins. Notes say what happened at every step."""
    ordered = list(candidates) if keep_order else order(candidates)
    notes: list[str] = []
    if picked is not None and picked not in ordered:
        notes.append(f"the picked {picked} is not there any more")
        sequence = ordered
    elif picked is not None:
        sequence = [picked, *(n for n in ordered if n != picked)]
    else:
        sequence = ordered
    tried: list[tuple[str, str]] = []
    for name in sequence:
        try:
            value = attempt(name)
        except refused as exc:
            tried.append((name, reason(exc)))
            notes.append(f"{name} is refused: {reason(exc)}")
            continue
        if picked is not None and name != picked:
            notes.append(f"using {name}, the first usable one found")
        elif picked is None and tried:
            notes.append(f"using {name}, the first usable one found")
        return Outcome(tuple(ordered), picked, name, value, tuple(notes), tuple(tried))
    if ordered:
        notes.append(f"using {default}")
    return Outcome(tuple(ordered), picked, None, None, tuple(notes), tuple(tried))
