"""Post-S13 Q1b: a weights-only text encoder is built from the default's Gemma configuration and packed assets.

Through ltx-core's own readers (``GemmaAssets.load``, ``gemma_model_type``) on tiny synthetic files: with the
adapter's asset source installed, the override's path yields the default's configuration, tokenizer and sidecars and
the override's weights path; nothing else changes. Owner decision 2026-11-24 (option a).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ltx_adapter = pytest.importorskip("i_am_the_director_now.inference.ltx_adapter")

import torch  # noqa: E402
from ltx_core.text_encoders.gemma import gemma_assets  # noqa: E402
from ltx_core.text_encoders.gemma.encoders.encoder_configurator import gemma_model_type  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="the asset source rides on the Windows GemmaAssets shim")

DEFAULT_CONFIG = {"model_type": "gemma4_unified"}
SIDECARS = {"tokenizer_config.json": '{"bos_token": "<bos>"}', "processor_config.json": '{"processor_class": "X"}'}


def _write(path: Path, tokenizer: bytes, fill: float, metadata: dict[str, str]) -> Path:
    tensors = {gemma_assets.TOKENIZER_JSON_TENSOR_KEY: torch.frombuffer(bytearray(tokenizer), dtype=torch.uint8),
               "model.layers.0.weight": torch.full((3, 4), fill, dtype=torch.bfloat16)}  # fmt: skip
    save_file(tensors, str(path), metadata=metadata)
    return path


@pytest.fixture
def files(tmp_path: Path, monkeypatch):  # noqa: ANN001, ANN201
    import safetensors

    monkeypatch.setattr(gemma_assets, "safetensors", safetensors)  # upstream's own binding; restored after the test
    monkeypatch.setattr(ltx_adapter, "_GEMMA_ASSET_SOURCES", {})
    default = _write(tmp_path / "default.safetensors", b'{"default": 1}', 1.0,
                     {"gemma_config": json.dumps(DEFAULT_CONFIG), **SIDECARS})  # fmt: skip
    override = _write(tmp_path / "override.safetensors", b'{"override": 22}', 2.0, {"format": "pt"})
    return default, override


def test_a_weights_only_override_reads_the_defaults_configuration_and_assets_and_keeps_its_weights(files) -> None:
    default, override = files
    with pytest.raises(ValueError, match="missing metadata key 'gemma_config'"):
        gemma_assets.GemmaAssets.load(override)  # upstream alone cannot build it
    assert ltx_adapter.install_windows_gemma_assets_shim() is True
    ltx_adapter.install_gemma_asset_sources({override: default})
    own = gemma_assets.GemmaAssets.load(default)
    borrowed = gemma_assets.GemmaAssets.load(override)
    assert dict(borrowed.config_dict) == dict(own.config_dict) == DEFAULT_CONFIG
    assert borrowed.tokenizer_json == own.tokenizer_json == b'{"default": 1}'
    assert dict(borrowed.sidecars) == dict(own.sidecars) == {k: v.encode() for k, v in SIDECARS.items()}
    assert borrowed.weight_paths == (str(override.resolve()),) and own.weight_paths == (str(default.resolve()),)
    assert borrowed.source == str(override)
    assert gemma_model_type(str(override)) == "gemma4_unified"  # ltx-core's configurators read the same
    with torch.device("meta"):  # upstream loads the assets inside create_shell's meta-device context
        assert gemma_assets.GemmaAssets.load(override) == borrowed


def test_sources_come_only_from_the_bundle_identity_and_need_the_shim(files) -> None:
    default, override = files
    bundle = SimpleNamespace(identity=(SimpleNamespace(path=override, assets_from=default),
                                       SimpleNamespace(path=default, assets_from=None), SimpleNamespace(path=Path("x"))))  # fmt: skip
    assert ltx_adapter.gemma_asset_sources(bundle) == {override: default}
    assert ltx_adapter.gemma_asset_sources(SimpleNamespace(files={})) == {}
    ltx_adapter.install_gemma_asset_sources({})  # nothing to borrow: nothing needed
    with pytest.raises(RuntimeError, match="needs the GemmaAssets shim"):
        ltx_adapter.install_gemma_asset_sources({override: default})
