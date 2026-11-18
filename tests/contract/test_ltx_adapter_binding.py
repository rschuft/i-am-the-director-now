"""The adapter's binding to the pinned upstream API, checked without weights or CUDA init.

Imports torch and the installed ltx-core/ltx-pipelines (CPU only) and pins the upstream
facts the worker relies on, so an upstream change fails here instead of at render time.
"""

import inspect
import sys

import pytest

from i_am_the_director_now.inference import recipe
from i_am_the_director_now.inference.protocol import Conditioning, RenderRequest

ltx_adapter = pytest.importorskip("i_am_the_director_now.inference.ltx_adapter")

from ltx_pipelines.distilled import DistilledPipeline  # noqa: E402
from ltx_pipelines.utils.types import ImageGuide, ImageReplace, OffloadMode  # noqa: E402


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


def test_weight_policy_objects_build_without_weights() -> None:
    assert ltx_adapter._offload_mode() is OffloadMode.NONE
    policy = ltx_adapter.build_fp8_cast_policy("unused-by-fp8-cast.safetensors")
    assert policy.sd_ops and policy.module_ops
    registry = ltx_adapter._retention_registry()
    placement = registry.placement_policy.placement
    assert placement is not None


@pytest.mark.skipif(sys.platform != "win32", reason="documents a Windows-only upstream limitation")
def test_upstream_pinned_host_streaming_is_unavailable_on_windows() -> None:
    """Why OFFLOAD_MODE is "none": upstream page-locks >= 2 MiB host buffers via POSIX mmap flags."""
    from ltx_core.loader.buffers import host_bytes

    assert host_bytes(4 << 20, pin=False).numel() == 4 << 20
    with pytest.raises(AttributeError, match="MAP_PRIVATE"):
        host_bytes(4 << 20, pin=True)
