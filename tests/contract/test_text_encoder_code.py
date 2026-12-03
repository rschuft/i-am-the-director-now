"""The video text encoder's fixed classes against the pinned upstream and the official file, and the GPU worker's check.

``models/text_encoder_code.py`` lists the classes the app lets a text encoder name. Here: the list is what the official
download names (skipped when this checkout has not downloaded it), what transformers builds for those names, and where
ltx-core reads them from; and the GPU worker refuses a text encoder naming other classes before anything is built
(``ltx_adapter.check_text_encoder_code``, CPU only). The overlay's refusal: tests/unit/test_text_encoder_code.py.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from i_am_the_director_now.models import layout
from i_am_the_director_now.models import text_encoder_code as code
from i_am_the_director_now.models.formats import read_safetensors_header
from i_am_the_director_now.models.overrides import LTX_SLOTS

ltx_adapter = pytest.importorskip("i_am_the_director_now.inference.ltx_adapter")

import torch  # noqa: E402
import transformers  # noqa: E402
from ltx_core.text_encoders.gemma import gemma_assets  # noqa: E402
from transformers.models.auto.configuration_auto import CONFIG_MAPPING  # noqa: E402

from i_am_the_director_now.inference.engine import StartupFailure  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
OFFICIAL = (layout.video_part_dir(REPO / ".local" / "models", layout.SYSTEM, layout.SYSTEM_VIDEO_MODEL, "text_encoder")
            / Path(LTX_SLOTS["text_encoder"]).name)  # fmt: skip
MADE_UP = "W84MadeUp"


def official_names(path: Path) -> tuple[dict[str, str], str, dict[str, str]]:
    """What the text encoder ``path`` names: its model types (where -> type), processor and sub-processor types."""
    header = read_safetensors_header(path)
    config = json.loads(header.metadata[code.CONFIG_KEY])
    processor = json.loads(code._asset(path, header, code.PROCESSOR_CONFIG))
    assert not code._own_code(config) and not code._own_code(processor)
    return (dict(code._model_types(config)), processor["processor_class"],
            {name: processor[name][f"{name}_type"] for name in code.SUB_PROCESSORS})  # fmt: skip


@pytest.mark.skipif(not OFFICIAL.is_file(), reason="the official LTX-2.5 text encoder is not downloaded in this checkout")
def test_the_list_is_what_the_official_text_encoder_names() -> None:
    assert official_names(OFFICIAL) == (code.MODEL_TYPES, code.PROCESSOR, code.SUB_PROCESSORS)
    assert code.refusal(OFFICIAL) is None


def test_the_listed_names_build_the_classes_transformers_has_for_them() -> None:
    top = CONFIG_MAPPING[code.MODEL_TYPES[""]]
    assert top.model_type == code.MODEL_TYPES[""]
    # Gemma4UnifiedConfig builds each sub-configuration with a fixed class: the list names exactly those.
    assert {k: v.model_type for k, v in top.sub_configs.items()} == {k: v for k, v in code.MODEL_TYPES.items() if k}
    processor = getattr(transformers, code.PROCESSOR)
    assert set(processor.get_attributes()) - {"tokenizer"} == set(code.SUB_PROCESSORS)
    for name, type_name in code.SUB_PROCESSORS.items():
        assert issubclass(getattr(transformers, type_name), gemma_assets._SUBPROCESSOR_BASES[name])


def test_the_names_are_read_where_ltx_core_reads_them() -> None:
    assert code.CONFIG_KEY == gemma_assets.GEMMA_CONFIG_METADATA_KEY
    assert code.ASSET_PREFIX == gemma_assets.HF_ASSET_TENSOR_PREFIX
    assert code.SUB_PROCESSOR_FILES == gemma_assets._SUBPROCESSOR_SIDECAR_FALLBACKS
    assert code.PROCESSOR_CONFIG in gemma_assets._REQUIRED_ASSET_FILENAMES
    # Of the files the check reads, those ltx-core also takes from a metadata string.
    read = {code.PROCESSOR_CONFIG, *(f for files in code.SUB_PROCESSOR_FILES.values() for f in files)}
    assert set(code.METADATA_FILES) == read & set(gemma_assets._METADATA_FALLBACK_FILENAMES)


# --- the GPU worker ---------------------------------------------------------------------------------------------


def _text_encoder(path: Path, processor_class: str) -> Path:
    from safetensors.torch import save_file

    processor = {"processor_class": processor_class,
                 **{k: {f"{k}_type": v} for k, v in code.SUB_PROCESSORS.items()}}  # fmt: skip
    config = {"model_type": code.MODEL_TYPES[""]}
    save_file({"model.layers.0.weight": torch.zeros(2, dtype=torch.bfloat16)}, str(path),
              metadata={code.CONFIG_KEY: json.dumps(config), code.PROCESSOR_CONFIG: json.dumps(processor)})  # fmt: skip
    return path


def _bundle(text_encoder: Path, assets_from: Path | None = None) -> SimpleNamespace:
    return SimpleNamespace(files={ltx_adapter.TEXT_ENCODER: text_encoder},
                           identity=(SimpleNamespace(path=text_encoder, assets_from=assets_from),))  # fmt: skip


def test_the_worker_refuses_a_text_encoder_naming_another_class_before_it_builds_anything(tmp_path, monkeypatch) -> None:
    tampered = _text_encoder(tmp_path / "te.safetensors", MADE_UP)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)  # nothing reaches the device in this test
    with pytest.raises(StartupFailure) as refused:
        ltx_adapter.LtxAdapter.load(_bundle(tampered))
    assert refused.value.code == "BUNDLE_UNAVAILABLE"
    assert str(refused.value) == (f"the text encoder te.safetensors was not loaded: its processor_config.json names the "
                                  f"processor {MADE_UP}; the LTX-2.5 text encoder uses {code.PROCESSOR}, and the app "
                                  "loads no other code")  # fmt: skip


def test_the_worker_checks_the_file_a_weights_only_override_borrows_its_names_from(tmp_path) -> None:
    good = _text_encoder(tmp_path / "good.safetensors", code.PROCESSOR)
    tampered = _text_encoder(tmp_path / "tampered.safetensors", MADE_UP)
    ltx_adapter.check_text_encoder_code(_bundle(good))
    ltx_adapter.check_text_encoder_code(_bundle(tampered, assets_from=good))  # its own names are never read
    with pytest.raises(StartupFailure, match=f"good.safetensors was not loaded: .*names the processor {MADE_UP}"):
        ltx_adapter.check_text_encoder_code(_bundle(good, assets_from=tampered))
