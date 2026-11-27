"""The MSR reference adapter contract (stdlib only, header-only checks).

A *reference adapter* is a launch-time LoRA of kind ``reference-adapter`` (``models/lora.py``) that
also carries the learned reference-slot embedding of the Licon "Multiple Subject Reference" (MSR)
method for LTX-2.5 (Licon MSR V2, Apache-2.0, https://huggingface.co/LiconStudio/LTX-2.5-Multiple-Subject-Reference;
its ComfyUI plugin https://github.com/liconstudio/ComfyUI-LTX2.5-MSR, ``nodes.py`` at commit
03061c18f8a79d26f3c63931dd8e28f5e5d872a6, cited below as ``nodes.py:<line>``). Its LoRA factors are
fused like any LoRA (I3); its slot embedding is what the GPU worker's port (``inference/msr.py``) adds
to every reference latent.

This module decides, from the LoRA's safetensors header only (names, shapes, ``__metadata__``), whether
a loaded reference adapter is one the port reproduces. The server uses it to say whether *Identity hold*
is available; the worker uses it again before it builds its embedding. The checks are the plugin's own:

* the five image slot-embedding tensors under either key prefix (``nodes.py:15-18``, ``:36-55``,
  ``:58-95``): ``frequencies`` 1-D ``[F]``, ``net.0.weight`` ``[H, 1 + 2F]``, ``net.0.bias`` ``[H]``,
  ``net.2.weight`` ``[D, H]``, ``net.2.bias`` ``[D]``; ``D`` must be the LTX latent channel count
  (128, ``nodes.py:796-800``);
* metadata, when present: ``reference_slot_embedding_dim`` equals ``D`` and
  ``reference_slot_embedding_type`` is ``fourier_mlp`` (``nodes.py:97-108``);
  ``reference_token_order`` is ``prepend`` and ``reference_slot_time_offsets`` is
  ``pic1_based_negative_time`` (``nodes.py:735-742``; both default to those values when absent);
* ``reference_downscale_factor`` (default 1, ``nodes.py:381-383``) must be 1: the plugin's dilated
  small-grid path (``nodes.py:827-830``) is not ported, so such a checkpoint is refused, not guessed.

The audio slot embedding of an AVref checkpoint (``reference_audio_slot_embedding.*``) is not used: the
app sends no audio references, and without them the plugin attaches none (``nodes.py:663-698``).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from i_am_the_director_now.models.formats import FormatError, read_safetensors_header
from i_am_the_director_now.models.manifest import LTX_LICON  # noqa: F401 - the bundle the app downloads

MODE_MSR = "msr"
METHOD = "Licon MSR (Multiple Subject Reference) for LTX-2.5"
PLUGIN = "liconstudio/ComfyUI-LTX2.5-MSR@03061c18f8a79d26f3c63931dd8e28f5e5d872a6"
IMAGE_SLOT_PREFIXES = ("diffusion_model.reference_slot_embedding.", "reference_slot_embedding.")  # nodes.py:15-18
SLOT_TENSORS = ("frequencies", "net.0.weight", "net.0.bias", "net.2.weight", "net.2.bias")  # nodes.py:59-65
LATENT_CHANNELS = 128  # the LTX video latent (nodes.py:747-751, :796-800)
MAX_SLOTS = 5  # pic1..pic4 + background (nodes.py:621-638, :687-689)
TOKEN_ORDER = "prepend"
SLOT_TIME_OFFSETS = "pic1_based_negative_time"
SLOT_EMBEDDING_TYPE = "fourier_mlp"
# Licon MSR V2 is a system download (manifest LTX_LICON), not a file the Owner places.
UNAVAILABLE_NO_ADAPTER = (
    "No reference adapter is installed: turning identity hold on asks to download Licon MSR V2, and it is used without "
    "restarting the app."
)


class ReferenceAdapterRejected(ValueError):
    """A reference-adapter LoRA this build cannot use for identity hold; the message is user-facing."""


@dataclass(frozen=True)
class ReferenceAdapterInfo:
    """A loaded reference adapter the MSR port can use: identity plus the keys of its slot embedding."""

    id: str  # the LoRA folder name
    sha256: str
    ref: str  # its identity ref: lora/<model>/<id>/<file> (overrides/lora/<id>/<file> from the old layout)
    method: str
    embedding_keys: tuple[tuple[str, str], ...]  # (slot tensor name, raw tensor key), SLOT_TENSORS order
    embedding_dim: int
    frequencies: int

    def to_json(self) -> dict[str, Any]:
        return {"id": self.id, "sha256": self.sha256, "ref": self.ref, "method": self.method, "mode": MODE_MSR,
                "embedding_dim": self.embedding_dim, "frequencies": self.frequencies, "plugin": PLUGIN}  # fmt: skip


def slot_embedding_keys(names: Iterable[str]) -> dict[str, str]:
    """Slot tensor name -> raw key, from a LoRA's extra tensor names (``nodes.py:36-55``)."""
    found: dict[str, str] = {}
    for raw in names:
        for prefix in IMAGE_SLOT_PREFIXES:
            if raw.startswith(prefix):
                found[raw[len(prefix):]] = raw
                break
    return found


def _metadata_bool(metadata: Mapping[str, str], key: str, default: bool) -> bool:
    value = metadata.get(key, default)  # nodes.py:29-33
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def check_adapter(
    *, lora_id: str, sha256: str, ref: str, extras: Iterable[str], shapes: Mapping[str, tuple[int, ...]],
    metadata: Mapping[str, str],
) -> ReferenceAdapterInfo:
    """The adapter as the port uses it, or :class:`ReferenceAdapterRejected` with the plain reason."""
    keys = slot_embedding_keys(extras)
    enabled = _metadata_bool(metadata, "reference_slot_embedding_enabled", bool(keys))
    if not keys:
        raise ReferenceAdapterRejected(
            f"the reference adapter {lora_id!r} has no reference_slot_embedding tensors, so it is not an MSR "
            "adapter; identity hold needs Licon MSR (V2)"
        )
    missing = [name for name in SLOT_TENSORS if name not in keys]
    if missing or not enabled:
        raise ReferenceAdapterRejected(
            f"the reference adapter {lora_id!r} has an incomplete slot embedding (missing {', '.join(missing) or 'none'}"
            f"{'' if enabled else ', disabled in its metadata'})"
        )
    frequencies, w0, b0, w2, b2 = (tuple(shapes[keys[name]]) for name in SLOT_TENSORS)
    # nodes.py:89-95: input 1 + 2F features, hidden H, output D.
    if len(frequencies) != 1 or len(w0) != 2 or w0[1] != 1 + 2 * frequencies[0]:
        raise ReferenceAdapterRejected(f"the reference adapter {lora_id!r} has an invalid slot-embedding input shape")
    if b0 != w0[:1] or len(w2) != 2 or w2[1] != w0[0]:
        raise ReferenceAdapterRejected(f"the reference adapter {lora_id!r} has an invalid slot-embedding hidden shape")
    if b2 != w2[:1]:
        raise ReferenceAdapterRejected(f"the reference adapter {lora_id!r} has an invalid slot-embedding output shape")
    dim = int(b2[0])
    if dim != LATENT_CHANNELS:
        raise ReferenceAdapterRejected(
            f"the reference adapter {lora_id!r} embeds into {dim} channels; the LTX latent has {LATENT_CHANNELS}"
        )
    declared = metadata.get("reference_slot_embedding_dim")
    if declared is not None and int(float(declared)) != dim:
        raise ReferenceAdapterRejected(f"the reference adapter {lora_id!r} declares slot dimension {declared}, holds {dim}")
    kind = metadata.get("reference_slot_embedding_type")
    if kind is not None and str(kind).strip() != SLOT_EMBEDDING_TYPE:
        raise ReferenceAdapterRejected(f"the reference adapter {lora_id!r} has slot embedding type {kind!r}, not fourier_mlp")
    for key, expected in (("reference_token_order", TOKEN_ORDER), ("reference_slot_time_offsets", SLOT_TIME_OFFSETS)):
        value = str(metadata.get(key, expected)).strip()
        if value != expected:
            raise ReferenceAdapterRejected(f"the reference adapter {lora_id!r} declares {key}={value!r}; the port supports {expected!r}")
    try:
        downscale = max(1, round(float(metadata.get("reference_downscale_factor", 1))))
    except (TypeError, ValueError):
        raise ReferenceAdapterRejected(f"the reference adapter {lora_id!r} has an invalid reference_downscale_factor") from None
    if downscale != 1:
        raise ReferenceAdapterRejected(
            f"the reference adapter {lora_id!r} needs reference_downscale_factor {downscale}; this build ports only 1"
        )
    return ReferenceAdapterInfo(
        id=lora_id, sha256=sha256, ref=ref, method=METHOD,
        embedding_keys=tuple((name, keys[name]) for name in SLOT_TENSORS), embedding_dim=dim,
        frequencies=int(frequencies[0]),
    )  # fmt: skip


def find_reference_adapter(loras: Iterable[Any]) -> tuple[ReferenceAdapterInfo | None, str]:
    """The launch's usable MSR adapter (from ``LoraIdentity`` values) and a plain status sentence.

    No reference-adapter LoRA: ``(None, UNAVAILABLE_NO_ADAPTER)``. One that this port cannot use:
    ``(None, <why>)``. Reads only the LoRA's safetensors header.
    """
    candidates = [lora for lora in loras if getattr(lora, "kind", None) == "reference-adapter"]
    if not candidates:
        return None, UNAVAILABLE_NO_ADAPTER
    lora = candidates[0]  # the slot loads at most one (recipe.LORA_MAX_PER_KIND)
    try:
        header = read_safetensors_header(Path(lora.path))
    except (FormatError, OSError) as exc:
        return None, f"the reference adapter {lora.id!r} cannot be read: {exc}"
    shapes = {name: tuple(int(d) for d in tensor.shape) for name, tensor in header.tensors.items()}
    try:
        info = check_adapter(lora_id=lora.id, sha256=lora.sha256, ref=lora.ref, extras=lora.format.extras,
                             shapes=shapes, metadata=header.metadata)  # fmt: skip
    except ReferenceAdapterRejected as exc:
        return None, f"Identity hold is unavailable: {exc}."
    return info, f"Reference adapter {info.id} (Licon MSR) is loaded."
