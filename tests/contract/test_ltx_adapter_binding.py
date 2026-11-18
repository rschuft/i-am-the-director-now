"""The adapter's binding to the pinned upstream API and its Windows shim, without weights or CUDA init.

Imports torch and the installed ltx-core/ltx-pipelines (CPU only) and pins the upstream
facts the worker relies on, so an upstream change fails here instead of at render time.
"""

import inspect
import json
import sys
from pathlib import Path

import pytest

from i_am_the_director_now.inference import recipe
from i_am_the_director_now.inference.protocol import Conditioning, RenderRequest

ltx_adapter = pytest.importorskip("i_am_the_director_now.inference.ltx_adapter")

from ltx_pipelines.distilled import DistilledPipeline  # noqa: E402
import torch  # noqa: E402
from ltx_core.loader.placement import Placement, RetentionPolicy  # noqa: E402
from ltx_pipelines.utils.types import ImageGuide, ImageReplace, OffloadMode  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


def test_distilled_pipeline_signature_matches_the_binding() -> None:
    init = inspect.signature(DistilledPipeline.__init__).parameters
    for name in ("model_paths", "spatial_upsampler_path", "loras", "device", "quantization", "registry",
                 "compilation_config", "offload_mode"):  # fmt: skip
        assert name in init
    call = inspect.signature(DistilledPipeline.__call__).parameters
    for name in ("prompt", "seed", "height", "width", "frame_rate", "images", "num_frames"):
        assert name in call
    assert "num_inference_steps" not in call  # the distilled schedule is fixed upstream


def test_upstream_derives_stage_one_from_the_final_size() -> None:
    source = inspect.getsource(DistilledPipeline._prepare_run)
    assert "stage_1_width=width // 2" in source and "stage_1_height=height // 2" in source
    assert recipe.stage1_size(recipe.WIDTH, recipe.HEIGHT) == (288, 160)


def test_conditioning_maps_to_upstream_bindings() -> None:
    anchor, ref = "C:\\m\\anchor.png", "C:\\m\\ref.jpg"
    out = "C:\\m\\out"
    common = dict(job_id="j", revision=1, model_bundle_id="ltx25-distilled@49b093a39c19", prompt="p", seed=1,
                  output_dir=out)  # fmt: skip
    boot = [ltx_adapter.to_image_input(c) for c in RenderRequest.reference_bootstrap(reference_path=ref, **common).conditioning]
    cont = [ltx_adapter.to_image_input(c) for c in RenderRequest.continuation(anchor_path=anchor, **common).conditioning]
    idle = [ltx_adapter.to_image_input(c) for c in RenderRequest.idle(anchor_path=anchor, **common).conditioning]
    assert boot[0].binding == ImageGuide(0) and boot[0].strength == recipe.BOOTSTRAP_GUIDE_STRENGTH
    assert cont[0].binding == ImageReplace(0) and cont[0].strength == recipe.ANCHOR_REPLACE_STRENGTH
    assert [i.binding for i in idle] == [ImageReplace(0), ImageGuide(48)] and idle[0].path == idle[1].path == anchor
    with pytest.raises(ValueError):
        ImageReplace(48)  # upstream agrees the last frame can only be guided
    assert ltx_adapter.to_image_input(Conditioning(anchor, 9, "replace", 1.0)).binding == ImageReplace(9)


def test_weight_policy_is_upstream_cpu_offload_with_pinned_retention() -> None:
    pins = json.loads((REPO / "docs" / "dependency-pins.json").read_text(encoding="utf-8"))
    assert "CPU offload" in pins["recipe"]["offload"]
    assert ltx_adapter._offload_mode() is OffloadMode.CPU
    policy = ltx_adapter.build_fp8_cast_policy("unused-by-fp8-cast.safetensors")
    assert policy.sd_ops and policy.module_ops
    retention = ltx_adapter._retention_registry().placement_policy
    assert isinstance(retention, RetentionPolicy)
    # StreamingBuilder adopts RAM units (patched specs) only where the policy places them, and
    # skips a refill only for an ACTIVE entry at the pinned host placement it uses on CUDA.
    assert retention.active == Placement(torch.device("cpu"), pin_memory=True)
    assert retention.clean.device is None and retention.lora.device is None


def test_shim_guard_accepts_the_pinned_upstream_and_trips_on_change() -> None:
    from ltx_core.loader import buffers

    source = inspect.getsource(ltx_adapter._UPSTREAM_HOST_BYTES)
    assert ltx_adapter._UPSTREAM_HOST_BYTES.__module__ == "ltx_core.loader.buffers"
    ltx_adapter.check_upstream_host_bytes(source, "1.6.2")
    with pytest.raises(RuntimeError, match="Re-review the shim"):
        ltx_adapter.check_upstream_host_bytes(source.replace("MAP_PRIVATE", "MAP_SHARED"), "1.6.2")
    with pytest.raises(RuntimeError, match="Re-review the shim"):
        ltx_adapter.check_upstream_host_bytes(source, "1.6.3")
    assert buffers._EXACT_PIN_BYTES == 2 << 20


def test_shim_matches_upstream_except_the_mapping_call() -> None:
    upstream = inspect.getsource(ltx_adapter._UPSTREAM_HOST_BYTES).splitlines()
    shim = inspect.getsource(ltx_adapter._windows_host_bytes).splitlines()
    up_code = [ln.strip() for ln in upstream[1:] if ln.strip() and not ln.strip().startswith(('"""', "torch's", "Pinned", "registration"))]
    shim_code = [ln.strip() for ln in shim[1:] if ln.strip() and not ln.strip().startswith('"""')]
    normalize = lambda ln: ln.replace("_ltx_buffers._EXACT_PIN_BYTES", "_EXACT_PIN_BYTES").split("  #")[0]  # noqa: E731
    differing = [(a, b) for a, b in zip(map(normalize, up_code), map(normalize, shim_code), strict=True) if a != b]
    assert differing == [
        ("region = mmap.mmap(-1, nbytes, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)", "region = mmap.mmap(-1, nbytes)")
    ]


@pytest.mark.skipif(sys.platform != "win32", reason="Windows-only upstream limitation and shim")
def test_shim_patches_every_binder_and_upstream_alone_still_fails(monkeypatch) -> None:
    import importlib

    modules = [importlib.import_module(name) for name in ltx_adapter.HOST_BYTES_BINDERS]
    for module in modules:  # restored after the test
        monkeypatch.setattr(module, "host_bytes", module.host_bytes)
    with pytest.raises(AttributeError, match="MAP_PRIVATE"):
        ltx_adapter._UPSTREAM_HOST_BYTES(4 << 20, pin=True)  # why the shim exists
    patched = ltx_adapter.install_windows_host_bytes_shim()
    assert set(ltx_adapter.HOST_BYTES_BINDERS) <= set(patched)
    assert all(module.host_bytes is ltx_adapter._windows_host_bytes for module in modules)
    assert ltx_adapter.install_windows_host_bytes_shim() == patched  # idempotent
    assert modules[0].host_bytes(4 << 20, pin=False).numel() == 4 << 20