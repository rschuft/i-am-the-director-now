"""Windows GPU stack smoke: pinned torch/CUDA and LTX imports, no model weights.

Run explicitly: .venv\\Scripts\\python.exe -I -m pytest -m windows_gpu tests/windows_gpu
"""

import json
import tomllib
from importlib import metadata
from pathlib import Path

import pytest

pytestmark = pytest.mark.windows_gpu

REPO_ROOT = Path(__file__).resolve().parents[2]
COMPONENTS = tomllib.loads((REPO_ROOT / "components.lock.toml").read_text(encoding="utf-8"))


def test_torch_build_and_device() -> None:
    import torch

    stack = COMPONENTS["python_stack"]
    assert torch.__version__ == stack["torch"]
    assert torch.version.cuda is not None and torch.version.cuda.startswith("13.2")
    assert torch.cuda.is_available()
    expected = tuple(int(p) for p in COMPONENTS["gpu"]["compute_capability"].split("."))
    assert torch.cuda.get_device_capability(0) == expected


def test_tiny_cuda_ops_match_cpu() -> None:
    import torch

    a = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    on_gpu = (a.cuda() @ a.cuda().T).cpu()
    assert torch.equal(on_gpu, a @ a.T)
    # The recipe casts BF16 weights to FP8 at runtime; small integers round-trip exactly.
    fp8 = a.cuda().to(torch.float8_e4m3fn).to(torch.float32).cpu()
    assert torch.equal(fp8, a)


def test_python_stack_versions() -> None:
    stack = COMPONENTS["python_stack"]
    assert metadata.version("torchvision") == stack["torchvision"]
    assert metadata.version("torchaudio") == stack["torchaudio"]
    assert metadata.version("transformers") == stack["transformers"]


def test_ltx_packages_from_pinned_commit() -> None:
    ltx = COMPONENTS["ltx"]
    for dist in ("ltx-core", "ltx-pipelines"):
        assert f"{dist}=={metadata.version(dist)}" in ltx["packages"]
        direct_url = json.loads(metadata.distribution(dist).read_text("direct_url.json") or "{}")
        assert direct_url["url"].rstrip("/").removesuffix(".git") == ltx["repository"].removesuffix(".git")
        assert direct_url["vcs_info"]["commit_id"] == ltx["commit"]


def test_ltx_imports_without_weights() -> None:
    import ltx_core  # noqa: F401
    import ltx_pipelines  # noqa: F401
    from ltx_pipelines.distilled import DistilledPipeline

    assert DistilledPipeline.__module__ == "ltx_pipelines.distilled"
    assert COMPONENTS["recipe"]["pipeline"] == "ltx_pipelines.distilled.DistilledPipeline"


def test_torchaudio_mel_transform_runs() -> None:
    import torch
    import torchaudio

    mel = torchaudio.transforms.MelSpectrogram(sample_rate=16000, n_fft=400, hop_length=160, n_mels=8)
    out = mel(torch.zeros(1, 1600))
    assert out.shape[:2] == (1, 8)
