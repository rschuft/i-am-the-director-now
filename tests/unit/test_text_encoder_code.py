"""A video text encoder is built only with the official file's classes (models/text_encoder_code.py).

ltx-core builds the Gemma text encoder from names in the file: its ``gemma_config`` model types, the processor class
and each sub-processor type in its packed ``processor_config.json``. A text encoder that names any other, or code of
its own (``auto_map``), is refused with the reason by the overlay (Settings shows it) and again by the GPU worker
(tests/contract/test_text_encoder_code.py). Every file here is a tiny made-up safetensors; the names other than the
official classes are made up.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from i_am_the_director_now.models import overrides as ov
from i_am_the_director_now.models import text_encoder_code as code
from i_am_the_director_now.models.formats import SAFETENSORS_DTYPE_BYTES, read_safetensors_header
from i_am_the_director_now.models.resolver import select_bundle

from .test_model_overrides import GEMMA_META, PACKED_ASSET, STRUCTURES, Site, _report, write_safetensors

MADE_UP = "W84MadeUp"  # a class name no text encoder may make the app build

CONFIG = json.loads(GEMMA_META["gemma_config"])
PROCESSOR = json.loads(GEMMA_META["processor_config.json"])


def _config(**changes) -> str:  # noqa: ANN003
    return json.dumps({**CONFIG, **changes})


def _processor(**changes) -> str:  # noqa: ANN003
    return json.dumps({k: v for k, v in {**PROCESSOR, **changes}.items() if v is not None})


TAMPERED = {
    "another model type": ({"gemma_config": _config(model_type="llama")}, "names the model type llama; the LTX-2.5 "
                                                                           "text encoder is gemma4_unified"),
    "no model type": ({"gemma_config": json.dumps({"text_config": {}})}, "names the model type nothing"),
    "another text config": ({"gemma_config": _config(text_config={"model_type": "llama"})},
                            "names the model type llama for text_config; the LTX-2.5 text encoder uses "
                            "gemma4_unified_text there"),
    "a vision config without its type": ({"gemma_config": _config(vision_config={"hidden_size": 4})},
                                         "names no model type for vision_config"),
    "a config the model does not have": ({"gemma_config": _config(extra_config={"model_type": "gemma4_unified_text"})},
                                         "for extra_config, which the LTX-2.5 text encoder does not have"),
    "code of its own": ({"gemma_config": _config(auto_map={"AutoConfig": f"{MADE_UP}.Config"})},
                        "its gemma_config names code of its own (auto_map)"),
    "code of its own in a sub-config": ({"gemma_config": _config(audio_config={"model_type": "gemma4_unified_audio",
                                                                               "auto_map": {"x": MADE_UP}})},
                                        "its gemma_config names code of its own (auto_map)"),
    "a config that is not an object": ({"gemma_config": "[1]"}, "its gemma_config is not a JSON object"),
    "a config that is not JSON": ({"gemma_config": "{"}, "its gemma_config cannot be read as JSON"),
    "another processor": ({"processor_config.json": _processor(processor_class=MADE_UP)},
                          f"names the processor {MADE_UP}; the LTX-2.5 text encoder uses Gemma4UnifiedProcessor"),
    "another image processor": ({"processor_config.json": _processor(image_processor={"image_processor_type": MADE_UP})},
                                f"its processor_config.json names {MADE_UP} for the image_processor"),
    "no video processor": ({"processor_config.json": _processor(video_processor=None)},
                           "names nothing for the video_processor"),
    "processor code of its own": ({"processor_config.json": _processor(auto_map={"AutoProcessor": f"{MADE_UP}.P"})},
                                  "its processor_config.json names code of its own (auto_map)"),
    "no processor": ({"processor_config.json": None}, "it has a gemma_config but no processor_config.json"),
}  # fmt: skip


def _metadata(changes: dict) -> dict:
    return {k: v for k, v in {**GEMMA_META, **changes}.items() if v is not None}


def _defaults(tmp_path: Path) -> dict:
    default = write_safetensors(tmp_path / "default.safetensors", {**STRUCTURES["text_encoder"], **PACKED_ASSET},
                                metadata=GEMMA_META)  # fmt: skip
    return {"text_encoder": lambda: read_safetensors_header(default)}


def _override(path: Path, metadata: dict) -> Path:
    return write_safetensors(path, {**STRUCTURES["text_encoder"], **PACKED_ASSET}, metadata=metadata)


@pytest.mark.parametrize("changes, words", TAMPERED.values(), ids=TAMPERED.keys())
def test_an_override_naming_other_classes_is_refused_with_the_reason(tmp_path, changes, words) -> None:
    path = _override(tmp_path / "te.safetensors", _metadata(changes))
    with pytest.raises(ov.SlotRejected) as refused:
        ov.validate_ltx_file("text_encoder", path, _defaults(tmp_path), None)
    assert str(refused.value).startswith("te.safetensors: ") and words in str(refused.value)
    assert code.refusal(path) == str(refused.value).removeprefix("te.safetensors: ")


def test_the_official_names_are_accepted_and_a_weights_only_file_names_none(tmp_path) -> None:
    defaults = _defaults(tmp_path)
    own = _override(tmp_path / "own.safetensors", GEMMA_META)
    assert ov.validate_ltx_file("text_encoder", own, defaults, None)[2] is False  # read as a whole, its names checked
    assert code.refusal(own) is None
    # Without a gemma_config of its own a file is built from the official file's names (borrowed), never its own.
    weights = _override(tmp_path / "weights.safetensors", {"processor_config.json": _processor(processor_class=MADE_UP)})
    assert code.refusal(weights) is None
    assert ov.validate_ltx_file("text_encoder", weights, defaults, None)[2] is True


def test_settings_shows_why_an_override_is_refused_and_the_default_stays(tmp_path) -> None:
    site = Site(tmp_path / "clone", gemma_config=True)
    default = select_bundle(site.settings, "ltx")
    _override(site.slot("text_encoder") / "te-tampered.safetensors", _metadata(TAMPERED["another processor"][0]))
    bundle = select_bundle(site.settings, "ltx")
    report = _report(bundle, "text_encoder")
    assert report.status == ov.REJECTED and bundle.bundle_id == default.bundle_id
    assert TAMPERED["another processor"][1] in report.reason and "te-tampered.safetensors" in report.reason


# --- the packed files as ltx-core reads them ----------------------------------------------------------------------


def _packed(path: Path, assets: dict[str, bytes], metadata: dict, dtype: str = "U8") -> Path:
    """A text encoder with ``hf_asset__<name>`` byte tensors holding ``assets`` (a weight tensor first)."""
    header: dict = {"__metadata__": metadata, "w": {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]}}
    data, offset = bytearray(4), 4
    for name, raw in assets.items():
        header[f"{code.ASSET_PREFIX}{name}"] = {"dtype": dtype, "shape": [len(raw) // SAFETENSORS_DTYPE_BYTES[dtype]],
                                                 "data_offsets": [offset, offset + len(raw)]}  # fmt: skip
        data += raw
        offset += len(raw)
    text = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(text)) + text + bytes(data))
    return path


def test_packed_processor_files_are_read_from_their_byte_tensors_first(tmp_path) -> None:
    config = {"gemma_config": GEMMA_META["gemma_config"]}
    good = _packed(tmp_path / "a.safetensors", {"processor_config.json": GEMMA_META["processor_config.json"].encode()},
                   config)  # fmt: skip
    assert code.refusal(good) is None
    # The tensor wins over a metadata string of the same name, as in ltx-core (gemma_assets.from_single_file).
    tensor = _packed(tmp_path / "b.safetensors", {"processor_config.json": _processor(processor_class=MADE_UP).encode()},
                     {**config, "processor_config.json": GEMMA_META["processor_config.json"]})  # fmt: skip
    assert f"names the processor {MADE_UP}" in code.refusal(tensor)
    # A sub-processor not nested in processor_config.json comes from its own packed file.
    nested = json.loads(_processor(image_processor=None))
    for name, files, words in (
        ("one", {"preprocessor_config.json": {"image_processor_type": MADE_UP}},
         f"its preprocessor_config.json names {MADE_UP} for the image_processor"),
        ("two", {}, "its processor_config.json names nothing for the image_processor"),
        ("three", {"preprocessor_config.json": {"image_processor_type": "x", "auto_map": {}}},
         "its preprocessor_config.json names code of its own (auto_map)"),
    ):  # fmt: skip
        assets = {"processor_config.json": json.dumps(nested).encode(),
                  **{k: json.dumps(v).encode() for k, v in files.items()}}  # fmt: skip
        assert words in code.refusal(_packed(tmp_path / f"{name}.safetensors", assets, config))
    official = json.dumps({"image_processor_type": "Gemma4UnifiedImageProcessor"}).encode()
    fallback = _packed(tmp_path / "c.safetensors", {"processor_config.json": json.dumps(nested).encode(),
                                                    "preprocessor_config.json": official}, config)  # fmt: skip
    assert code.refusal(fallback) is None
    assert code.refusal(_packed(tmp_path / "d.safetensors", {"processor_config.json": b"{}  "}, config,
                                dtype="I16")) == "its packed processor_config.json is not a byte asset"  # fmt: skip
    big = _packed(tmp_path / "e.safetensors", {"processor_config.json": b" " * (code.MAX_ASSET_BYTES + 1)}, config)
    assert code.refusal(big) == "its packed processor_config.json is too large for a configuration"
