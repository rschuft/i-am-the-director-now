"""A GGUF video transformer read as the default file's tensors by the pinned ltx-core loader (stdlib only).

The project owner's decision (ADR 0035): a GGUF is a file the user places in the video transformer's overlay slot; it is
decoded while the model loads into the default file's names, shapes and dtypes, as every other format except NVFP4 is
(ADR 0015), so memory, render speed and LoRAs stay as they are with the default.

ltx-core 1.6.2 reads every checkpoint through one header parser, ``loader/checkpoint.py`` ``_read_header``
(``CheckpointReader.scan`` / ``source_offsets`` / ``read_checkpoint_metadata``); the bytes are then read positionally by
path, offset, shape and dtype (``loader/raw.py``). So a GGUF is served to that reader as a safetensors header would be
(:func:`checkpoint_entries`; the worker's guarded replacement of ``_read_header`` is ``inference.weight_decode``):

* each tensor under the default file's name: the GGUF name as it is, or with the default's ``model.diffusion_model.``
  prefix when the file has none (:func:`default_names`); any other difference is refused, never renamed;
* a float tensor (F32, F16, BF16) as its dtype, with GGUF's dims reversed (GGUF lists the innermost first); a block
  type as ``U8`` of its byte count, which the decode stage turns into the default's dtype and shape
  (``inference.gguf_decode``);
* its data where the GGUF has it (the file's data start plus the tensor's offset);
* ``__metadata__`` borrowed from the default file (the model's configuration and version): GGUF key/value metadata never
  builds or chooses anything.

:func:`detect` plans that decode for a header, against the default's structure, and the overlay check compares the
result with the default exactly (``models.overrides.validate_ltx_file``).

The replacement is written for the pinned loader: :func:`loader_refusal` compares ltx-core's version and the bytes of its
``loader/checkpoint.py`` with the ones this module was written against. After a re-pin a GGUF is refused with that reason
(the default file still loads) until the reader is reviewed again.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from importlib import metadata
from pathlib import Path

from i_am_the_director_now.models.formats import GGML_TYPES, GgufHeader, GgufTensor
from i_am_the_director_now.models.gguf_blocks import check_decodable, decoded_shape
from i_am_the_director_now.models.weight_formats import (
    CAST,
    FLOAT_DTYPES,
    GGUF,
    GGUF_CONTAINER,
    TensorDecode,
    WeightFormat,
)

PREFIX = "model.diffusion_model."  # the default transformer's tensor-name prefix (ComfyUI's checkpoint layout)
FLOAT_TYPES = ("F32", "F16", "BF16")  # GGUF types served as they are stored (the safetensors dtypes of the same name)
LTX_CORE_DISTRIBUTION = "ltx-core"
LTX_CORE_VERSION = "1.6.2"
CHECKPOINT_SOURCE = "ltx_core/loader/checkpoint.py"
CHECKPOINT_SOURCE_SHA256 = "8b99bcc17377ca407011b4f61b11ce00b7e6916f6ad01eedc938ae9d3d29da34"


def loader_refusal() -> str | None:
    """Why the installed video model loader cannot read a GGUF (``None``: it is the one this module was written for)."""
    try:
        version = metadata.version(LTX_CORE_DISTRIBUTION)
        source = Path(str(metadata.distribution(LTX_CORE_DISTRIBUTION).locate_file(CHECKPOINT_SOURCE)))
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
    except (metadata.PackageNotFoundError, OSError):
        return "the video model's loader (ltx-core) is not installed, so a GGUF cannot be read"
    if (version, digest) != (LTX_CORE_VERSION, CHECKPOINT_SOURCE_SHA256):
        return (f"a GGUF cannot be read: this app reads GGUF through the video model loader ltx-core {LTX_CORE_VERSION} "
                f"as it was pinned, and the installed one (ltx-core {version}) differs")  # fmt: skip
    return None


def default_names(header: GgufHeader, default: Mapping[str, object]) -> dict[str, str]:
    """GGUF tensor name -> the name it is served under: as it is, or with :data:`PREFIX` when no tensor of the file has
    it and every tensor of the default does. Whether the names then match the default exactly is the caller's check."""
    names = [t.name for t in header.tensors]
    add = (bool(default) and all(n.startswith(PREFIX) for n in default)
           and not any(n.startswith(PREFIX) for n in names))  # fmt: skip
    return {n: PREFIX + n if add else n for n in names}


def served(tensor: GgufTensor) -> tuple[str, tuple[int, ...]]:
    """The dtype and shape the loader reads a tensor as: a float type as itself (dims reversed), a block type as
    ``U8`` bytes."""
    name = GGML_TYPES[tensor.ggml_type][0]
    if name in FLOAT_TYPES:
        return name, decoded_shape(tensor)
    return "U8", (tensor.nbytes,)


def descriptor(header: GgufHeader) -> str:
    """``gguf <types>``: the types the file stores, the fewest bits per value first (``gguf Q4_K/Q6_K/BF16/F32``)."""
    bits = {name: size * 8 / values for name, values, size in GGML_TYPES.values()}
    types = {GGML_TYPES[t.ggml_type][0] for t in header.tensors}
    return f"{GGUF_CONTAINER} " + "/".join(sorted(types, key=lambda n: (bits[n], n)))


def detect(header: GgufHeader, default: Mapping[str, tuple[str, tuple[int, ...]]]) -> WeightFormat:
    """The decode plan of a GGUF with ``header`` against the default structure ``default``.

    Raises ``UnsupportedFormat`` naming a block type the app does not decode. Whether the decoded structure equals the
    default is the caller's check (:meth:`WeightFormat.structure`): a tensor under a name the default lacks, or of
    another shape, is planned as stored and then refused there.
    """
    names = default_names(header, default)
    decodes: dict[str, TensorDecode] = {}
    stored: dict[str, tuple[str, tuple[int, ...]]] = {}
    for tensor in header.tensors:
        kind = check_decodable(tensor)
        name = names[tensor.name]
        stored[name] = served(tensor)
        if name not in default:
            continue
        want = default[name][0]
        if want not in FLOAT_DTYPES or kind == want:
            continue  # read as stored (another dtype than the default's is then refused by the structure check)
        shape = decoded_shape(tensor)
        if kind in FLOAT_TYPES:
            decodes[name] = TensorDecode(name, CAST, kind, want, shape)
        else:
            decodes[name] = TensorDecode(name, GGUF, "U8", want, shape, gguf_type=kind)
    return WeightFormat(descriptor(header), decodes, frozenset(), stored, container=GGUF_CONTAINER)


def checkpoint_entries(header: GgufHeader, names: Mapping[str, str], default_metadata: Mapping[str, str]
                       ) -> tuple[dict[str, dict], int]:  # fmt: skip
    """What ltx-core's ``_read_header`` returns for a safetensors file, for a GGUF: its entries by served name (dtype,
    shape, ``data_offsets`` from the data's start) plus the borrowed ``__metadata__``, and the data's absolute start."""
    entries: dict[str, dict] = {"__metadata__": dict(default_metadata)}
    for tensor in header.tensors:
        dtype, shape = served(tensor)
        entries[names[tensor.name]] = {"dtype": dtype, "shape": list(shape),
                                       "data_offsets": [tensor.offset, tensor.offset + tensor.nbytes]}  # fmt: skip
    return entries, header.data_offset
