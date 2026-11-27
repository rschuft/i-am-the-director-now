"""The reference-sheet IC-LoRA contract (stdlib only, header-only checks).

A *reference-sheet LoRA* is a launch-time LoRA of kind ``reference-sheet`` (``models/lora.py``): Lightricks'
LTX-2.5 IC-LoRA Ingredients (``Lightricks/LTX-2.5-22b-IC-LoRA-Ingredients``, file
``ltx-2.5-22b-ic-lora-ingredients-0.9.safetensors``, LTX-2.x Community License). It is an in-context LoRA:
its factor pairs are fused like any LoRA (I3), and at inference the render also attends to a reference video,
here one composite *reference sheet* looped over the clip (``media/reference_sheet.py`` builds it,
``inference/ltx_adapter.py`` conditions on it through upstream's IC-LoRA reference path).

Upstream reads two scale factors from an IC-LoRA's ``__metadata__`` (``ltx_pipelines/iclora_utils.py``
``read_lora_reference_downscale_factor`` / ``read_lora_reference_temporal_scale_factor``, both default 1). This
build composes the sheet at the output size and repeats it every frame, so it accepts only 1 for both (the
Ingredients card: "Reference Downscale Factor: 1"); another value is refused with the reason, not guessed.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from i_am_the_director_now.models.formats import FormatError, read_safetensors_header
from i_am_the_director_now.models.manifest import LTX_INGREDIENTS  # noqa: F401 - the bundle the app downloads

MODE_INGREDIENTS = "ingredients"
METHOD = "LTX-2.5 IC-LoRA Ingredients (reference sheet)"
KIND = "reference-sheet"
# Ingredients is a system download (manifest LTX_INGREDIENTS), not a file the Owner places.
SHEET_LORA_LABEL = "Lightricks' LTX-2.5 IC-LoRA Ingredients"
UNAVAILABLE_NO_SHEET_LORA = (
    f"No reference-sheet IC-LoRA is installed: choosing Ingredients for identity hold asks to download "
    f"{SHEET_LORA_LABEL}, and it is used without restarting the app."
)


class ReferenceSheetRejected(ValueError):
    """A reference-sheet LoRA this build cannot use for identity hold; the message is user-facing."""


@dataclass(frozen=True)
class ReferenceSheetInfo:
    """A loaded reference-sheet IC-LoRA identity hold can use."""

    id: str  # the LoRA folder name
    sha256: str
    ref: str  # its identity ref: lora/<model>/<id>/<file> (overrides/lora/<id>/<file> from the old layout)
    method: str
    strength: float  # the LoRA strength (manifest)

    def to_json(self) -> dict[str, Any]:
        return {"id": self.id, "sha256": self.sha256, "ref": self.ref, "method": self.method, "mode": MODE_INGREDIENTS,
                "strength": float(self.strength)}  # fmt: skip


def _factor(metadata: Mapping[str, str], key: str) -> int:
    value = metadata.get(key, 1)
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ReferenceSheetRejected(f"has an invalid {key} {value!r}") from None
    if number != int(number) or number < 1:
        raise ReferenceSheetRejected(f"has an invalid {key} {value!r}")
    return int(number)


def check_sheet_lora(*, lora_id: str, sha256: str, ref: str, strength: float, extras: Iterable[str],
                     metadata: Mapping[str, str]) -> ReferenceSheetInfo:  # fmt: skip
    """The LoRA as identity hold uses it, or :class:`ReferenceSheetRejected` with the plain reason."""
    extra = list(extras)
    if extra:
        raise ReferenceSheetRejected(f"the reference-sheet LoRA {lora_id!r} carries extra tensors (e.g. {extra[0]})")
    for key in ("reference_downscale_factor", "reference_temporal_scale_factor"):
        try:
            factor = _factor(metadata, key)
        except ReferenceSheetRejected as exc:
            raise ReferenceSheetRejected(f"the reference-sheet LoRA {lora_id!r} {exc}") from None
        if factor != 1:
            raise ReferenceSheetRejected(
                f"the reference-sheet LoRA {lora_id!r} needs {key} {factor}; this build supports only 1"
            )
    return ReferenceSheetInfo(id=lora_id, sha256=sha256, ref=ref, method=METHOD, strength=float(strength))


def find_reference_sheet(loras: Iterable[Any]) -> tuple[ReferenceSheetInfo | None, str]:
    """The launch's usable reference-sheet LoRA (from ``LoraIdentity`` values) and a plain status sentence.

    None installed: ``(None, UNAVAILABLE_NO_SHEET_LORA)``; one this build cannot use: ``(None, <why>)``. Reads
    only the LoRA's safetensors header.
    """
    candidates = [lora for lora in loras if getattr(lora, "kind", None) == KIND]
    if not candidates:
        return None, UNAVAILABLE_NO_SHEET_LORA
    lora = candidates[0]  # the slot loads at most one (recipe.LORA_MAX_PER_KIND)
    try:
        header = read_safetensors_header(Path(lora.path))
    except (FormatError, OSError) as exc:
        return None, f"the reference-sheet LoRA {lora.id!r} cannot be read: {exc}"
    try:
        info = check_sheet_lora(lora_id=lora.id, sha256=lora.sha256, ref=lora.ref, strength=lora.strength,
                                extras=lora.format.extras, metadata=header.metadata)  # fmt: skip
    except ReferenceSheetRejected as exc:
        return None, f"Identity hold (Ingredients) is unavailable: {exc}."
    return info, f"Reference-sheet IC-LoRA {info.id} (Ingredients) is loaded."
