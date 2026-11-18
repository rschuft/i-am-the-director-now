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


def test_bootstrap_guide_strength_reaches_both_stages_at_output_frame_zero() -> None:
    """S03d: trace the guide through the real pipeline factory, planner, upscaler pass-through and
    noised-state build (fake still/encoder/upsampler, no weights): the recipe strength arrives
    unchanged in stage 1 AND stage 2 as appended tokens with denoise mask ``1 - strength`` on
    exactly the RoPE time and spatial grid of output latent frame 0, which itself stays fully
    generated (mask 1). Nothing overrides or drops the strength."""
    from types import SimpleNamespace

    from ltx_core.components.noisers import GaussianNoiser
    from ltx_core.components.patchifiers import VideoLatentPatchifier
    from ltx_core.tools import VideoLatentTools
    from ltx_core.types import SpatioTemporalScaleFactors, VideoLatentShape, VideoPixelShape
    from ltx_pipelines.chunks import generate_uniform_chunks, spatially_upsample_chunks
    from ltx_pipelines.chunks.layout import ChunkConfig
    from ltx_pipelines.utils.constants import DISTILLED_SIGMAS, STAGE_2_DISTILLED_SIGMAS
    from ltx_pipelines.utils.helpers import create_noised_state
    from ltx_pipelines.utils.types import LoadedImageConditioning, VideoAudio

    still = SimpleNamespace(tensor=lambda h, w, dtype, device: torch.ones(1, 3, 1, h, w, dtype=dtype))
    encoder = lambda px: torch.ones(1, 128, px.shape[2], px.shape[3] // 32, px.shape[4] // 32)  # noqa: E731
    request = RenderRequest.reference_bootstrap(
        reference_path="C:\\m\\ref.jpg", job_id="j", revision=1, model_bundle_id="ltx25-distilled@49b093a39c19",
        prompt="p", seed=1, output_dir="C:\\m\\out",
    )  # fmt: skip
    loaded = [
        LoadedImageConditioning(still=still, strength=i.strength, binding=i.binding)
        for i in map(ltx_adapter.to_image_input, request.conditioning)
    ]
    make = DistilledPipeline._video_conditionings(SimpleNamespace(image_conditioner=lambda fn: fn(encoder)), loaded, 49)
    scale = SpatioTemporalScaleFactors(time=8, height=32, width=32)
    stage1 = list(
        generate_uniform_chunks(
            target=VideoPixelShape(batch=1, frames=49, height=recipe.STAGE1_HEIGHT, width=recipe.STAGE1_WIDTH, fps=24.0),
            context=VideoAudio(video=torch.zeros(1, 1, 8), audio=None), device=torch.device("cpu"),
            dtype=torch.float32, config=ChunkConfig(chunk_pixel_frames=49, next_video_carry_frames=0),
            video_scale_factors=scale, make_video_conditionings=make,
        )
    )  # fmt: skip
    upsampler = lambda v: v.repeat_interleave(2, -1).repeat_interleave(2, -2)  # noqa: E731
    stage2 = list(spatially_upsample_chunks(iter(stage1), upsampler))
    s = recipe.BOOTSTRAP_GUIDE_STRENGTH
    for (chunk,), sigmas, grid in ((stage1, DISTILLED_SIGMAS, (5, 9)), (stage2, STAGE_2_DISTILLED_SIGMAS, (10, 18))):
        assert tuple(chunk.video.shape[-2:]) == grid
        (item,) = chunk.make_video_conditionings(chunk)  # stage 2 re-encodes the guide at its own size
        assert (type(item).__name__, item.strength, item.frame_idx) == ("VideoConditionByKeyframeIndex", s, 0)
        tools = VideoLatentTools(
            VideoLatentPatchifier(patch_size=1), VideoLatentShape.from_torch_shape(chunk.video.shape), 24.0,
            scale_factors=scale,
        )  # fmt: skip
        state = create_noised_state(
            tools=tools, conditionings=[item], noiser=GaussianNoiser(torch.Generator().manual_seed(0)),
            dtype=torch.float32, device=torch.device("cpu"), noise_scale=float(sigmas[0]), initial_latent=chunk.video,
        )  # fmt: skip
        n, per_frame = tools.target_shape.token_count(), grid[0] * grid[1]
        mask = state.denoise_mask.tensor
        assert torch.unique(mask[:, :n]).tolist() == [1.0]  # output frame 0 is generated, not pinned
        assert mask.shape[1] - n == per_frame and torch.unique(mask[:, n:]).tolist() == [1.0 - s]
        # The guide's tokens sit on output latent frame 0's positions: same time, same grid.
        frame0 = state.positions[:, :, :per_frame, :1]
        assert torch.equal(state.positions[:, 1:, n:, 0], frame0[:, 1:, :, 0])
        assert torch.equal(state.positions[:, 0, n:, 0], frame0[:, 0, :, 0])


def test_weight_policy_is_upstream_cpu_offload_with_pinned_retention() -> None:
    pins = json.loads((REPO / "docs" / "dependency-pins.json").read_text(encoding="utf-8"))
    assert "CPU offload" in pins["recipe"]["offload"]
    assert ltx_adapter._offload_mode() is OffloadMode.CPU
    policy = ltx_adapter.build_fp8_cast_policy("unused-by-fp8-cast.safetensors")
    assert policy.sd_ops and policy.module_ops
    assert ltx_adapter._text_encoder_offload_mode() is OffloadMode.DISK
    policy = ltx_adapter._retention_registry("C:\\m\\gemma.safetensors").placement_policy
    assert isinstance(policy, ltx_adapter.RetainAllButCheckpoint)
    retention = policy.inner
    assert isinstance(retention, RetentionPolicy)
    # StreamingBuilder adopts RAM units (patched specs) only where the policy places them, and
    # skips a refill only for an ACTIVE entry at the pinned host placement it uses on CUDA.
    assert retention.active == Placement(torch.device("cpu"), pin_memory=True)
    assert retention.clean.device is None and retention.lora.device is None


def test_retention_excludes_only_units_read_solely_from_the_text_encoder(tmp_path) -> None:
    from types import SimpleNamespace

    from ltx_core.loader.units import PatchedUnitSpec

    gemma, transformer = tmp_path / "gemma.safetensors", tmp_path / "transformer.safetensors"
    policy = ltx_adapter._retention_registry(gemma).placement_policy
    pinned = Placement(torch.device("cpu"), pin_memory=True)

    def patched(*paths):  # duck-typed spec: the policy reads only clean.load_mapping.paths
        spec = SimpleNamespace(load_mapping=SimpleNamespace(paths=tuple(paths)))
        return PatchedUnitSpec.__new__(PatchedUnitSpec), spec

    def placement(*paths):
        shell, clean = patched(*paths)
        object.__setattr__(shell, "clean", clean)
        return policy.placement(shell)

    assert placement(gemma).device is None  # Gemma text encoder: re-read (disk-streamed) per job
    assert placement(transformer) == pinned
    assert placement(transformer, gemma) == pinned  # embeddings processor stays retained
    assert placement(tmp_path / "x" / ".." / "gemma.safetensors").device is None  # resolved paths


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

def _packed_text_encoder(path: Path) -> None:
    from safetensors.torch import save_file

    tensors = {
        "tokenizer_json": torch.frombuffer(bytearray(b'{"version": "1.0"}'), dtype=torch.uint8),
        "hf_asset__tokenizer_config.json": torch.frombuffer(bytearray(b"{}"), dtype=torch.uint8),
        "hf_asset__chat_template.jinja": torch.frombuffer(bytearray(b"{{ x }}"), dtype=torch.uint8),
        "model.layers.0.weight": torch.arange(12, dtype=torch.bfloat16).reshape(3, 4),
        "empty": torch.empty(0, dtype=torch.float32),
        "scalar": torch.tensor(7, dtype=torch.int64),
    }
    metadata = {"gemma_config": '{"model_type": "gemma4_unified"}', "processor_config.json": '{"p": 1}'}
    save_file(tensors, str(path), metadata=metadata)


def test_positional_safe_open_matches_safetensors(tmp_path) -> None:
    import safetensors

    path = tmp_path / "te.safetensors"
    _packed_text_encoder(path)
    with safetensors.safe_open(str(path), framework="pt") as real, ltx_adapter.PositionalSafeOpen(path) as shim:
        assert shim.metadata() == real.metadata()
        assert shim.keys() == list(real.keys())
        for key in real.keys():
            expected, actual = real.get_tensor(key), shim.get_tensor(key)
            assert (actual.dtype, actual.shape) == (expected.dtype, expected.shape)
            assert torch.equal(actual, expected)
        with pytest.raises(KeyError):
            shim.get_tensor("missing")
    with pytest.raises(ValueError):
        ltx_adapter.PositionalSafeOpen(path, framework="numpy")


def test_gemma_assets_shim_is_guarded_and_loads_the_same_assets(tmp_path, monkeypatch) -> None:
    from ltx_core.text_encoders.gemma import gemma_assets

    source = inspect.getsource(gemma_assets.GemmaAssets.from_single_file)
    ltx_adapter.check_upstream_gemma_assets(source, "1.6.2")
    with pytest.raises(RuntimeError, match="Re-review the shim"):
        ltx_adapter.check_upstream_gemma_assets(source.replace("framework=", "framework = "), "1.6.2")
    with pytest.raises(RuntimeError, match="Re-review the shim"):
        ltx_adapter.check_upstream_gemma_assets(source, "1.6.3")

    path = tmp_path / "te.safetensors"
    _packed_text_encoder(path)
    monkeypatch.setattr(gemma_assets, "safetensors", gemma_assets.safetensors)  # restored after the test
    upstream = gemma_assets.GemmaAssets.from_single_file(path)
    if sys.platform == "win32":
        assert ltx_adapter.install_windows_gemma_assets_shim() is True
        assert ltx_adapter.install_windows_gemma_assets_shim() is True  # idempotent
        assert gemma_assets.safetensors.safe_open is ltx_adapter.PositionalSafeOpen
    else:
        monkeypatch.setattr(gemma_assets, "safetensors", ltx_adapter._POSITIONAL_SAFETENSORS)
    assert gemma_assets.GemmaAssets.from_single_file(path) == upstream
    with torch.device("meta"):  # upstream loads the assets inside create_shell's meta-device context
        assert gemma_assets.GemmaAssets.from_single_file(path) == upstream
