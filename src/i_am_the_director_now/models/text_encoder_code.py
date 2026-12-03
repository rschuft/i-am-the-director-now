"""The classes the video model's text encoder is built with (stdlib only; nothing is imported or loaded).

ltx-core builds the Gemma text encoder of a packed single file from names the file gives
(``text_encoders/gemma/gemma_assets.py``): the configuration class from the ``model_type`` of its ``gemma_config``
metadata, the processor class from ``processor_class`` in its packed ``processor_config.json``, and each
sub-processor class from that sub-processor's ``<name>_type``. An override supplies weights, never these classes: the
names must be exactly the official text encoder's (:data:`MODEL_TYPES`, :data:`PROCESSOR`, :data:`SUB_PROCESSORS`),
and no configuration may name code of its own (``auto_map``). :func:`refusal` says why a file is refused; the overlay
(``models.overrides.validate_ltx_file``) and the GPU worker (``inference.ltx_adapter``, right before the pipeline is
built) both ask it. The image model's parts are restricted the same way (``imagegen.detect.check_code``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from i_am_the_director_now.models.formats import SafetensorsHeader, read_safetensors_header

LABEL = "the LTX-2.5 text encoder"
CONFIG_KEY = "gemma_config"  # ltx-core gemma_assets.GEMMA_CONFIG_METADATA_KEY
ASSET_PREFIX = "hf_asset__"  # ltx-core gemma_assets.HF_ASSET_TENSOR_PREFIX
PROCESSOR_CONFIG = "processor_config.json"
# Where in gemma_config a model type is named -> the one it must name ("" is the configuration itself; the others are
# Gemma4UnifiedConfig's sub-configurations).
MODEL_TYPES: dict[str, str] = {
    "": "gemma4_unified",
    "text_config": "gemma4_unified_text",
    "vision_config": "gemma4_unified_vision",
    "audio_config": "gemma4_unified_audio",
}
PROCESSOR = "Gemma4UnifiedProcessor"
# Each sub-processor of the processor -> the type it must name, and the packed files ltx-core reads its configuration
# from when processor_config.json does not hold it (gemma_assets._SUBPROCESSOR_SIDECAR_FALLBACKS, in its order).
SUB_PROCESSORS: dict[str, str] = {
    "feature_extractor": "Gemma4UnifiedAudioFeatureExtractor",
    "image_processor": "Gemma4UnifiedImageProcessor",
    "video_processor": "Gemma4UnifiedVideoProcessor",
}
SUB_PROCESSOR_FILES: dict[str, tuple[str, ...]] = {
    "image_processor": ("preprocessor_config.json",),
    "feature_extractor": ("preprocessor_config.json",),
    "video_processor": ("video_preprocessor_config.json", "preprocessor_config.json"),
}
# ltx-core falls back to these metadata strings for a packed file it does not find as a tensor
# (gemma_assets._METADATA_FALLBACK_FILENAMES, the configurations among them).
METADATA_FILES = ("processor_config.json",)
MAX_ASSET_BYTES = 1 << 20  # a processor configuration is a few KB
_NO_CODE = "and the app loads no other code"


def _named(value: Any) -> str:
    if value is None:
        return "nothing"
    return value[:80] if isinstance(value, str) else json.dumps(value)[:80]


def _own_code(value: Any) -> bool:
    """Whether a JSON value names code of its own (an ``auto_map`` at any depth)."""
    if isinstance(value, dict):
        return "auto_map" in value or any(_own_code(v) for v in value.values())
    if isinstance(value, list):
        return any(_own_code(v) for v in value)
    return False


def _model_types(value: Any, where: str = "") -> list[tuple[str, Any]]:
    """Every ``model_type`` a configuration names, with where (``""``, ``text_config``, ``a.b``)."""
    found: list[tuple[str, Any]] = []
    if isinstance(value, dict):
        if "model_type" in value:
            found.append((where, value["model_type"]))
        for key, item in value.items():
            found += _model_types(item, f"{where}.{key}" if where else str(key))
    elif isinstance(value, list):
        for n, item in enumerate(value):
            found += _model_types(item, f"{where}[{n}]")
    return found


def config_refusal(config: Any) -> str | None:
    """Why a ``gemma_config`` (parsed) is refused, or None."""
    if not isinstance(config, dict):
        return f"its {CONFIG_KEY} is not a JSON object"
    if _own_code(config):
        return f"its {CONFIG_KEY} names code of its own (auto_map), which the app never loads"
    if config.get("model_type") != MODEL_TYPES[""]:
        return (f"its {CONFIG_KEY} names the model type {_named(config.get('model_type'))}; {LABEL} is "
                f"{MODEL_TYPES['']}, {_NO_CODE}")  # fmt: skip
    for where, said in _model_types(config):
        want = MODEL_TYPES.get(where)
        if want is None:
            return (f"its {CONFIG_KEY} names the model type {_named(said)} for {where}, which {LABEL} does not have; "
                    f"the app loads only {', '.join(k for k in MODEL_TYPES if k)}")  # fmt: skip
        if said != want:
            return (f"its {CONFIG_KEY} names the model type {_named(said)} for {where}; {LABEL} uses {want} there, "
                    f"{_NO_CODE}")  # fmt: skip
    for where in MODEL_TYPES:
        if where and isinstance(config.get(where), dict) and "model_type" not in config[where]:
            return f"its {CONFIG_KEY} names no model type for {where}; {LABEL} uses {MODEL_TYPES[where]} there"
    return None


def processor_refusal(processor: Any, files: dict[str, Any]) -> str | None:
    """Why a ``processor_config.json`` (parsed) is refused, or None. ``files``: the other packed configurations
    (name -> parsed JSON) a sub-processor's configuration may come from."""
    if not isinstance(processor, dict):
        return f"its {PROCESSOR_CONFIG} is not a JSON object"
    if _own_code(processor):
        return f"its {PROCESSOR_CONFIG} names code of its own (auto_map), which the app never loads"
    if processor.get("processor_class") != PROCESSOR:
        return (f"its {PROCESSOR_CONFIG} names the processor {_named(processor.get('processor_class'))}; {LABEL} uses "
                f"{PROCESSOR}, {_NO_CODE}")  # fmt: skip
    for name, want in SUB_PROCESSORS.items():
        # The same place ltx-core takes it from (gemma_assets.build_gemma_processor).
        source, sub = PROCESSOR_CONFIG, processor.get(name)
        if not isinstance(sub, dict):
            source = next((f for f in SUB_PROCESSOR_FILES[name] if f in files), None)
            sub = files.get(source) if source is not None else None
        if source != PROCESSOR_CONFIG and _own_code(sub):
            return f"its {source} names code of its own (auto_map), which the app never loads"
        said = sub.get(f"{name}_type") if isinstance(sub, dict) else None
        if said != want:
            return (f"its {source or PROCESSOR_CONFIG} names {_named(said)} for the {name}; {LABEL} uses {want} there, "
                    f"{_NO_CODE}")  # fmt: skip
    return None


def _asset(path: Path, header: SafetensorsHeader, name: str) -> bytes | None:
    """A packed file's bytes as ltx-core reads them (its ``hf_asset__`` tensor, else a metadata string), or None."""
    tensor = header.tensors.get(ASSET_PREFIX + name)
    if tensor is None:
        text = header.metadata.get(name) if name in METADATA_FILES else None
        return None if text is None else text.encode()
    if tensor.dtype not in ("U8", "I8") or len(tensor.shape) != 1:
        raise _Refused(f"its packed {name} is not a byte asset")
    if tensor.end - tensor.start > MAX_ASSET_BYTES:
        raise _Refused(f"its packed {name} is too large for a configuration")
    with open(path, "rb") as handle:
        handle.seek(8 + header.header_bytes + tensor.start)
        return handle.read(tensor.end - tensor.start)


class _Refused(Exception):
    pass


def _json(raw: bytes | str, name: str) -> Any:
    try:
        return json.loads(raw)
    except (UnicodeDecodeError, ValueError):
        raise _Refused(f"its {name} cannot be read as JSON") from None


def refusal(path: Path, header: SafetensorsHeader | None = None) -> str | None:
    """Why the text encoder ``path`` is refused, or None: what its own Gemma configuration and packed processor
    configurations name (header and those few packed bytes only). A file without its own ``gemma_config`` names no
    class: ltx-core never builds one from it (an override then borrows the official file's, which is checked)."""
    header = header if header is not None else read_safetensors_header(Path(path))
    raw = header.metadata.get(CONFIG_KEY)
    if raw is None:
        return None
    try:
        words = config_refusal(_json(raw, CONFIG_KEY))
        if words is not None:
            return words
        processor = _asset(path, header, PROCESSOR_CONFIG)
        if processor is None:
            return f"it has a {CONFIG_KEY} but no {PROCESSOR_CONFIG}; {LABEL} names its processor there"
        names = {f for files in SUB_PROCESSOR_FILES.values() for f in files}
        files = {f: _json(data, f) for f in sorted(names) if (data := _asset(path, header, f)) is not None}
        return processor_refusal(_json(processor, PROCESSOR_CONFIG), files)
    except _Refused as exc:
        return str(exc)
