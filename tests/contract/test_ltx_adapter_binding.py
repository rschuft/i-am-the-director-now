"""The adapter's binding to the pinned upstream API and its Windows shim, without weights or CUDA init.

Imports torch and the installed ltx-core/ltx-pipelines (CPU only) and pins the upstream
facts the worker relies on, so an upstream change fails here instead of at render time.
"""

import inspect
import json
import sys
from pathlib import Path

import numpy as np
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
    assert recipe.stage1_size(recipe.WIDTH, recipe.HEIGHT) == (384, 224)


def test_conditioning_maps_to_upstream_bindings() -> None:
    anchor, upload = "C:\\m\\anchor.png", "C:\\m\\upload.png"
    out = "C:\\m\\out"
    common = dict(job_id="j", revision=1, model_bundle_id="ltx25-distilled@49b093a39c19", prompt="p", seed=1,
                  output_dir=out)  # fmt: skip
    opening = [ltx_adapter.to_image_input(c) for c in RenderRequest.seeded_opening(image_path=upload, **common).conditioning]
    cont = [ltx_adapter.to_image_input(c) for c in RenderRequest.continuation(anchor_path=anchor, **common).conditioning]
    assert opening[0].binding == ImageReplace(0) and opening[0].strength == recipe.ANCHOR_REPLACE_STRENGTH
    assert opening[0].path == upload
    assert cont[0].binding == ImageReplace(0) and cont[0].strength == recipe.ANCHOR_REPLACE_STRENGTH
    assert ltx_adapter.to_image_input(Conditioning(anchor, 48, "guide", 1.0)).binding == ImageGuide(48)
    with pytest.raises(ValueError):
        ImageReplace(48)  # upstream agrees a non-latent-start frame can only be guided
    assert ltx_adapter.to_image_input(Conditioning(anchor, 9, "replace", 1.0)).binding == ImageReplace(9)


def test_seeded_opening_pins_output_frame_zero_in_both_stages() -> None:
    """S03e: trace the seeded opening's frame-0 replace through the real pipeline factory, planner,
    upscaler pass-through and noised-state build (fake still/encoder/upsampler, no weights): in
    stage 1 AND stage 2 the upload replaces output latent frame 0 in place (denoise mask
    ``1 - strength`` = 0 there, no appended tokens) and every later latent frame is generated."""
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
    request = RenderRequest.seeded_opening(
        image_path="C:\\m\\upload.png", job_id="j", revision=1, model_bundle_id="ltx25-distilled@49b093a39c19",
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
    s = recipe.ANCHOR_REPLACE_STRENGTH
    for (chunk,), sigmas, grid in ((stage1, DISTILLED_SIGMAS, (7, 12)), (stage2, STAGE_2_DISTILLED_SIGMAS, (14, 24))):
        assert tuple(chunk.video.shape[-2:]) == grid
        (item,) = chunk.make_video_conditionings(chunk)  # stage 2 re-encodes the upload at its own size
        assert (type(item).__name__, item.strength, item.latent_idx) == ("VideoConditionByLatentIndex", s, 0)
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
        assert mask.shape[1] == n  # replaced in place: no appended guide tokens
        assert torch.unique(mask[:, :per_frame]).tolist() == [1.0 - s]  # output frame 0 is the upload
        assert torch.unique(mask[:, per_frame:]).tolist() == [1.0]  # every later frame is generated


def test_motion_prefix_uses_the_upstream_chunk_carry_mechanism() -> None:
    """D5 rests on these upstream facts: the chunk carry pins the previous latent tail at latent 0
    with strength 1.0, and the carried frames are dropped after decode."""
    from ltx_pipelines.chunks import operators

    carry = inspect.getsource(operators._append_carry)
    assert "carry_condition_cls(latent=carry, strength=1.0, latent_idx=0)" in carry
    assert "_append_carry(video_cond, carry_video, VideoConditionByLatentIndex)" in inspect.getsource(operators.denoise_chunks)
    assert "frames[prev_video_carry_frames:]" in inspect.getsource(operators._drop_video_overlap)
    assert recipe.MOTION_PREFIX_STRENGTH == 1.0


def test_motion_prefix_pins_the_played_frames_and_the_anchor_in_both_stages() -> None:
    """Trace a continuation with a 24-frame motion prefix through the real pipeline factory (wrapped
    as the adapter wraps it), planner, upscaler pass-through and noised-state build (fake encoder,
    no weights): in both stages latent frames 0..3 (pixel frames 0..24: 24 played frames + the
    anchor) are frozen in place and every later latent frame is generated."""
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

    from i_am_the_director_now.inference.protocol import MotionPrefix

    seen: list[tuple[int, ...]] = []

    class Encoder:
        def tiled_encode(self, px, tiling):
            seen.append(tuple(px.shape))
            assert float(px[:, :, -1].mean()) == 1.0 and float(px[:, :, :-1].abs().max()) <= 1.0  # the anchor is last
            return torch.ones(1, 128, 1 + (px.shape[2] - 1) // 8, px.shape[3] // 32, px.shape[4] // 32)

    conditioner = lambda fn: fn(Encoder())  # noqa: E731 - ImageConditioner.__call__(fn) -> fn(encoder)
    still = SimpleNamespace(tensor=lambda h, w, dtype, device: torch.ones(1, 3, 1, h, w, dtype=dtype))
    prefix = MotionPrefix("C:\\m\\published\\b\\action.mp4", 263, 24, recipe.MOTION_PREFIX_STRENGTH)
    played = [torch.full((1, 320, 576, 3), 64, dtype=torch.uint8) for _ in range(24)]
    motion = ltx_adapter.MotionPrefixConditioning(prefix, played, LoadedImageConditioning(still, 1.0, ImageReplace(0)))
    fake_pipeline = SimpleNamespace(image_conditioner=conditioner)
    upstream = lambda images, n: DistilledPipeline._video_conditionings(fake_pipeline, images, n)  # noqa: E731
    make = motion.wrap(upstream, conditioner)([], 241)  # the anchor is not also a frame-0 replace
    scale = SpatioTemporalScaleFactors(time=8, height=32, width=32)
    stage1 = list(
        generate_uniform_chunks(
            target=VideoPixelShape(batch=1, frames=241, height=recipe.STAGE1_HEIGHT, width=recipe.STAGE1_WIDTH, fps=24.0),
            context=VideoAudio(video=torch.zeros(1, 1, 8), audio=None), device=torch.device("cpu"),
            dtype=torch.float32, config=ChunkConfig(chunk_pixel_frames=241, next_video_carry_frames=0),
            video_scale_factors=scale, make_video_conditionings=make,
        )
    )  # fmt: skip
    upsampler = lambda v: v.repeat_interleave(2, -1).repeat_interleave(2, -2)  # noqa: E731
    stage2 = list(spatially_upsample_chunks(iter(stage1), upsampler))
    for (chunk,), sigmas, grid in ((stage1, DISTILLED_SIGMAS, (7, 12)), (stage2, STAGE_2_DISTILLED_SIGMAS, (14, 24))):
        assert tuple(chunk.video.shape[-3:]) == (31, *grid)
        (item,) = chunk.make_video_conditionings(chunk)
        assert (type(item).__name__, item.strength, item.latent_idx, item.latent.shape[2]) == (
            "VideoConditionByLatentIndex", 1.0, 0, 4)  # fmt: skip
        tools = VideoLatentTools(
            VideoLatentPatchifier(patch_size=1), VideoLatentShape.from_torch_shape(chunk.video.shape), 24.0,
            scale_factors=scale,
        )  # fmt: skip
        state = create_noised_state(
            tools=tools, conditionings=[item], noiser=GaussianNoiser(torch.Generator().manual_seed(0)),
            dtype=torch.float32, device=torch.device("cpu"), noise_scale=float(sigmas[0]), initial_latent=chunk.video,
        )  # fmt: skip
        per_frame = grid[0] * grid[1]
        mask = state.denoise_mask.tensor
        assert mask.shape[1] == tools.target_shape.token_count()  # in place: no appended tokens
        assert torch.unique(mask[:, : 4 * per_frame]).tolist() == [0.0]  # played frames + anchor are frozen
        assert torch.unique(mask[:, 4 * per_frame :]).tolist() == [1.0]  # every later frame is generated
    assert seen == [(1, 3, 25, 224, 384), (1, 3, 25, 448, 768)]  # encoded once per stage, at its size


def test_reference_guide_is_an_upstream_out_of_clip_guide() -> None:
    """D5c rests on these upstream facts: guides skip the in-clip check (so a negative index is
    accepted), DistilledPipeline places images with the default ONCE rule, and a guide lowers to a
    keyframe item whose index only offsets its RoPE time."""
    from ltx_pipelines.chunks import conditionings

    assert "if not isinstance(image.binding, ImageGuide)" in inspect.getsource(conditionings.assert_image_frames_in_clip)
    source = inspect.getsource(DistilledPipeline._video_conditionings)
    assert "assert_image_frames_in_clip(images, num_frames)" in source and "out_of_clip_guides" not in source
    assert recipe.REFERENCE_GUIDE_FRAME_IDX < 0 and 0.0 < recipe.REFERENCE_GUIDE_STRENGTH <= 1.0
    request = RenderRequest.continuation(
        anchor_path="C:\\m\\anchor.png", reference_path="C:\\m\\published\\b\\anchor.png", job_id="j", revision=1,
        model_bundle_id="ltx25-distilled@49b093a39c19", prompt="p", seed=1, output_dir="C:\\m\\out",
    )  # fmt: skip
    images = [ltx_adapter.to_image_input(c) for c in request.conditioning]
    assert [i.binding for i in images] == [ImageReplace(0), ImageGuide(recipe.REFERENCE_GUIDE_FRAME_IDX)]
    assert images[1].strength == recipe.REFERENCE_GUIDE_STRENGTH and images[1].path.endswith("b\\anchor.png")


@pytest.mark.parametrize("with_prefix", [True, False])
def test_reference_guide_appends_one_keyframe_before_the_clip_in_both_stages(with_prefix: bool) -> None:
    """Trace a continuation with the scene reference guide (with and without a motion prefix) through
    the real pipeline factory, planner, upscaler pass-through and noised-state build (fake encoder, no
    weights): in both stages the reference is ONE appended latent frame of keyframe tokens at the
    guide's pixel index (RoPE time before frame 0) with denoise mask 1 - strength; the clip's own
    tokens are conditioned exactly as without it (prefix frozen / frame 0 replaced, the rest generated)."""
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

    from i_am_the_director_now.inference.protocol import MotionPrefix

    class Encoder:
        def __call__(self, px):  # a still (frame-0 replace or the reference guide)
            return torch.ones(1, 128, 1, px.shape[3] // 32, px.shape[4] // 32)

        def tiled_encode(self, px, tiling):  # the motion prefix clip
            return torch.ones(1, 128, 1 + (px.shape[2] - 1) // 8, px.shape[3] // 32, px.shape[4] // 32)

    conditioner = lambda fn: fn(Encoder())  # noqa: E731
    still = SimpleNamespace(tensor=lambda h, w, dtype, device: torch.ones(1, 3, 1, h, w, dtype=dtype))
    request = RenderRequest.continuation(
        anchor_path="C:\\m\\anchor.png", reference_path="C:\\m\\ref.png", job_id="j", revision=1,
        model_bundle_id="ltx25-distilled@49b093a39c19", prompt="p", seed=1, output_dir="C:\\m\\out",
    )  # fmt: skip
    loaded = [LoadedImageConditioning(still, i.strength, i.binding) for i in map(ltx_adapter.to_image_input,
                                                                                   request.conditioning)]  # fmt: skip
    fake_pipeline = SimpleNamespace(image_conditioner=conditioner)
    upstream = lambda images, n: DistilledPipeline._video_conditionings(fake_pipeline, images, n)  # noqa: E731
    if with_prefix:  # as the adapter does: the anchor is the prefix's last frame, the guide stays an image
        prefix = MotionPrefix("C:\\m\\published\\b\\action.mp4", 263, 24, recipe.MOTION_PREFIX_STRENGTH)
        played = [torch.full((1, 320, 576, 3), 64, dtype=torch.uint8) for _ in range(24)]
        motion = ltx_adapter.MotionPrefixConditioning(prefix, played, loaded[0])
        make = motion.wrap(upstream, conditioner)(loaded[1:], 241)
        frozen, frozen_mask = 4, 0.0
    else:
        make = upstream(loaded, 241)
        frozen, frozen_mask = 1, 1.0 - recipe.ANCHOR_REPLACE_STRENGTH
    scale = SpatioTemporalScaleFactors(time=8, height=32, width=32)
    stage1 = list(
        generate_uniform_chunks(
            target=VideoPixelShape(batch=1, frames=241, height=recipe.STAGE1_HEIGHT, width=recipe.STAGE1_WIDTH, fps=24.0),
            context=VideoAudio(video=torch.zeros(1, 1, 8), audio=None), device=torch.device("cpu"),
            dtype=torch.float32, config=ChunkConfig(chunk_pixel_frames=241, next_video_carry_frames=0),
            video_scale_factors=scale, make_video_conditionings=make,
        )
    )  # fmt: skip
    upsampler = lambda v: v.repeat_interleave(2, -1).repeat_interleave(2, -2)  # noqa: E731
    stage2 = list(spatially_upsample_chunks(iter(stage1), upsampler))
    for (chunk,), sigmas, grid in ((stage1, DISTILLED_SIGMAS, (7, 12)), (stage2, STAGE_2_DISTILLED_SIGMAS, (14, 24))):
        items = chunk.make_video_conditionings(chunk)
        assert [type(i).__name__ for i in items] == ["VideoConditionByLatentIndex", "VideoConditionByKeyframeIndex"]
        guide = items[1]
        assert (guide.frame_idx, guide.strength) == (recipe.REFERENCE_GUIDE_FRAME_IDX, recipe.REFERENCE_GUIDE_STRENGTH)
        tools = VideoLatentTools(
            VideoLatentPatchifier(patch_size=1), VideoLatentShape.from_torch_shape(chunk.video.shape), 24.0,
            scale_factors=scale,
        )  # fmt: skip
        state = create_noised_state(
            tools=tools, conditionings=items, noiser=GaussianNoiser(torch.Generator().manual_seed(0)),
            dtype=torch.float32, device=torch.device("cpu"), noise_scale=float(sigmas[0]), initial_latent=chunk.video,
        )  # fmt: skip
        n, per_frame = tools.target_shape.token_count(), grid[0] * grid[1]
        mask = state.denoise_mask.tensor
        assert mask.shape[1] == n + per_frame  # one appended latent frame of keyframe tokens
        assert torch.unique(mask[:, : frozen * per_frame]).tolist() == [frozen_mask]
        assert torch.unique(mask[:, frozen * per_frame : n]).tolist() == [1.0]  # the clip is generated
        assert torch.unique(mask[:, n:]).tolist() == [1.0 - recipe.REFERENCE_GUIDE_STRENGTH]
        times = state.positions[:, 0, n:, 0]  # the keyframe's RoPE start time, in seconds
        assert torch.allclose(times, torch.full_like(times, recipe.REFERENCE_GUIDE_FRAME_IDX / 24.0))
        assert float(state.positions[:, 0, :n, 0].min()) >= 0.0  # every clip token stays at or after frame 0


def test_the_output_drops_the_regenerated_prefix_and_trims_the_audio_to_the_segment() -> None:
    from ltx_core.types import Audio

    # Post-S13 E: a 313-frame render drops its 25 regenerated head frames (24 prefix frames + the anchor).
    batches = [torch.arange(80).view(80, 1, 1, 1).float(), torch.arange(80, 313).view(233, 1, 1, 1).float()]
    kept = ltx_adapter.drop_leading_frames(batches, 25)
    assert sum(b.shape[0] for b in kept) == 288 and float(kept[0][0]) == 25.0 and float(kept[-1][-1]) == 312.0
    assert float(ltx_adapter.drop_leading_frames(batches, 80)[0][0]) == 80.0
    with pytest.raises(Exception, match="shorter"):
        ltx_adapter.drop_leading_frames(batches, 314)
    # A 289-frame render without a prefix drops its last frame.
    tail = ltx_adapter.drop_trailing_frames([torch.arange(289).view(289, 1, 1, 1).float()], 1)
    assert sum(b.shape[0] for b in tail) == 288 and float(tail[-1][-1]) == 287.0
    rate = 48000
    for waveform, axis in ((torch.zeros(2, rate * 14), 1), (torch.zeros(rate * 14, 2), 0)):
        out = ltx_adapter.trim_audio(Audio(waveform, rate), 25 / 24, 12.0)
        assert out.waveform.shape[axis] == rate * 12 and out.sampling_rate == rate


def test_the_seam_residual_continues_from_the_real_anchor_and_fades_out(tmp_path) -> None:
    from PIL import Image

    # A 30-frame render whose frame 24 is the render's own (slightly dark) reconstruction of the anchor.
    video = torch.full((30, 4, 4, 3), 0.5)
    video[24] = 0.4
    batches = [video[:10], video[10:]]
    rebuilt = ltx_adapter.frame_at(batches, 24)
    assert float(rebuilt[0, 0, 0]) == pytest.approx(0.4)
    with pytest.raises(Exception, match="shorter"):
        ltx_adapter.frame_at(batches, 30)
    anchor = tmp_path / "anchor.png"
    Image.new("RGB", (4, 4), (128, 128, 128)).save(anchor)
    residual = ltx_adapter.load_anchor_pixels(str(anchor), rebuilt) - rebuilt
    assert float(residual[0, 0, 0]) == pytest.approx(128 / 255 - 0.4, abs=1e-6)
    kept = ltx_adapter.drop_leading_frames(batches, 25)
    fixed = ltx_adapter.carry_seam_residual(kept, residual, recipe.SEAM_RESIDUAL_FRAMES)
    values = torch.cat(fixed)[:, 0, 0, 0]
    assert values.shape[0] == 5 and bool((values > 0.5).all())  # the first new frames carry the correction
    assert bool((values.diff() < 0).all())  # it fades out frame by frame
    long = [torch.full((12, 4, 4, 3), 0.5)]
    faded = ltx_adapter.carry_seam_residual(long, residual, recipe.SEAM_RESIDUAL_FRAMES)[0][:, 0, 0, 0]
    assert float(faded[0]) == pytest.approx(0.5 + float(residual[0, 0, 0]) * 0.5 * (1 + np.cos(np.pi / 9)), abs=1e-5)
    assert bool((faded[recipe.SEAM_RESIDUAL_FRAMES:] == 0.5).all())  # later frames are untouched
    with pytest.raises(Exception, match="the anchor is"):
        ltx_adapter.load_anchor_pixels(str(anchor), torch.zeros(8, 8, 3))


def test_a_short_audio_tail_is_mirrored_and_the_edges_are_faded() -> None:
    from ltx_core.types import Audio

    rate = 48000
    # 32 ms short of 12 s after the head: the tail is extended by its own samples, continuous at the turn.
    ramp = torch.linspace(-0.5, 0.5, rate * 12 - 1536).unsqueeze(0).repeat(2, 1)
    out = ltx_adapter.trim_audio(Audio(ramp, rate), 0.0, 12.0)
    assert out.waveform.shape == (2, rate * 12)
    assert float(out.waveform[0, -1537]) == pytest.approx(float(ramp[0, -1]))
    assert float(out.waveform[0, -1]) == pytest.approx(float(ramp[0, -1536]))
    with pytest.raises(Exception, match="segment needs"):
        ltx_adapter.trim_audio(Audio(torch.zeros(2, rate), rate), 0.0, 12.0)  # far too short: a defect, never padded
    loud = torch.ones(2, rate)
    faded = ltx_adapter.fade_audio_edges(Audio(loud, rate), recipe.AUDIO_EDGE_FADE_S).waveform
    samples = round(recipe.AUDIO_EDGE_FADE_S * rate)
    assert float(faded[0, 0]) == 0.0 and float(faded[0, -1]) == pytest.approx(0.0, abs=1e-6)
    assert float(faded[0, samples]) == 1.0 and float(faded[0, rate // 2]) == 1.0
    assert (faded[:, :samples].diff(dim=1) >= 0).all()  # a monotonic ramp, no step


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


def test_shim_matches_upstream_except_the_mapping_call_and_the_memory_errors() -> None:
    upstream = inspect.getsource(ltx_adapter._UPSTREAM_HOST_BYTES).splitlines()
    shim = inspect.getsource(ltx_adapter._windows_host_bytes).splitlines()
    up_code = [ln.strip() for ln in upstream[1:] if ln.strip() and not ln.strip().startswith(('"""', "torch's", "Pinned", "registration"))]
    shim_code = [ln.strip() for ln in shim[1:] if ln.strip() and not ln.strip().startswith('"""')]
    normalize = lambda ln: ln.replace("_ltx_buffers._EXACT_PIN_BYTES", "_EXACT_PIN_BYTES").split("  #")[0]  # noqa: E731
    up_code, shim_code = list(map(normalize, up_code)), list(map(normalize, shim_code))
    # The Windows mapping call, and (W56) the registration's result kept so that the computer's memory running short
    # is told apart (HostMemoryShort); every other upstream line is in the shim, in order.
    replaced = {
        "region = mmap.mmap(-1, nbytes, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)": "region = mmap.mmap(-1, nbytes)",
        "if int(cudart.cudaHostRegister(buffer.data_ptr(), nbytes, 0)) != 0:":
            "status = int(cudart.cudaHostRegister(buffer.data_ptr(), nbytes, 0))",
        'raise RuntimeError(f"could not page-lock {nbytes} host bytes")':
            'raise RuntimeError(f"could not page-lock {nbytes} host bytes (cudaHostRegister error {status})")',
    }  # fmt: skip
    expected = [replaced.get(line, line) for line in up_code]
    remaining = iter(shim_code)
    assert all(line in remaining for line in expected), (expected, shim_code)


class _ShortCudart:
    """cudart answering ``cudaHostRegister`` with ``code`` (2: cudaErrorMemoryAllocation)."""

    def __init__(self, code: int) -> None:
        self.code = code

    def cudaHostRegister(self, ptr, nbytes, flags):  # noqa: ANN001, ANN201, N802 - CUDA name
        return self.code

    def cudaHostUnregister(self, ptr):  # noqa: ANN001, ANN201, N802 - CUDA name
        return 0


def test_the_shim_tells_the_computers_memory_running_short_apart(monkeypatch) -> None:
    """W56: a page-lock refused for memory (cudaErrorMemoryAllocation) or a mapping refused at the commit limit is
    HostMemoryShort (protocol HOST_MEMORY, fatal: the worker exits and gives its memory back); another registration
    error stays a plain RuntimeError."""
    from i_am_the_director_now.inference.engine import HostMemoryShort

    assert HostMemoryShort.code == "HOST_MEMORY" and HostMemoryShort.fatal
    monkeypatch.setattr(torch.cuda, "cudart", lambda: _ShortCudart(2))
    with pytest.raises(HostMemoryShort, match="could not page-lock 4194304 host bytes"):
        ltx_adapter._windows_host_bytes(4 << 20, pin=True)
    monkeypatch.setattr(torch.cuda, "cudart", lambda: _ShortCudart(1))
    with pytest.raises(RuntimeError, match="cudaHostRegister error 1") as other:
        ltx_adapter._windows_host_bytes(4 << 20, pin=True)
    assert not isinstance(other.value, HostMemoryShort)

    def commit_limit(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        raise OSError(None, "The paging file is too small for this operation to complete", None, 1455)

    monkeypatch.setattr(ltx_adapter.mmap, "mmap", commit_limit)
    if sys.platform == "win32":  # winerror is set on Windows only
        with pytest.raises(HostMemoryShort, match="could not commit"):
            ltx_adapter._windows_host_bytes(4 << 20, pin=True)
    assert ltx_adapter._windows_host_bytes(1 << 20, pin=False).numel() == 1 << 20  # small or unpinned: torch's own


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
            assert shim.shape(key) == tuple(expected.shape)
        with pytest.raises(KeyError):
            shim.get_tensor("missing")
        # W58: some rows only (the first dimension), as safetensors' own slices give them
        key = "model.layers.0.weight"
        for first, last in ((0, 3), (0, 1), (1, 3), (2, 2)):
            assert torch.equal(shim.get_tensor(key, rows=(first, last)), real.get_slice(key)[first:last])
        for bad in ((0, 4), (-1, 1), (2, 1)):
            with pytest.raises(ValueError, match="invalid rows"):
                shim.get_tensor(key, rows=bad)
        with pytest.raises(ValueError, match="invalid rows"):
            shim.get_tensor("scalar", rows=(0, 1))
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
        assert gemma_assets.safetensors is ltx_adapter._POSITIONAL_SAFETENSORS  # positional reads (PositionalSafeOpen)
    else:
        monkeypatch.setattr(gemma_assets, "safetensors", ltx_adapter._POSITIONAL_SAFETENSORS)
    assert gemma_assets.GemmaAssets.from_single_file(path) == upstream
    with torch.device("meta"):  # upstream loads the assets inside create_shell's meta-device context
        assert gemma_assets.GemmaAssets.from_single_file(path) == upstream


def test_the_metadata_shim_is_guarded_and_reads_the_same_without_mapping(tmp_path, monkeypatch) -> None:
    """W56: the two whole-file metadata reads of the pipeline's build (the transformer's ``model_version``, the text
    encoder's key layout) are served from the header: guarded by the upstream sources' hashes, and the same answers as
    upstream's ``safe_open`` on files of both layouts."""
    import ltx_core.text_encoders.gemma.encoders.encoder_configurator as configurator
    import ltx_pipelines.utils.constants as constants
    from safetensors.torch import save_file

    detect, flat = (inspect.getsource(f) for f in (constants.detect_model_version, configurator._gemma4_unified_is_comfy_flat))
    ltx_adapter.check_upstream_metadata_readers(detect, flat, "1.6.2", "1.6.2")
    for args in ((detect.replace("framework=", "framework = "), flat, "1.6.2", "1.6.2"),
                 (detect, flat + "\n", "1.6.2", "1.6.2"), (detect, flat, "1.6.3", "1.6.2"), (detect, flat, "1.6.2", "1.6.3")):
        with pytest.raises(RuntimeError, match="Re-review the shim"):
            ltx_adapter.check_upstream_metadata_readers(*args)

    versioned, plain = tmp_path / "transformer.safetensors", tmp_path / "unversioned.safetensors"
    save_file({"w": torch.zeros(4)}, str(versioned), metadata={"model_version": "2.5.0"})
    save_file({"w": torch.zeros(4)}, str(plain))
    flat_te, nested_te, other = (tmp_path / n for n in ("flat.safetensors", "nested.safetensors", "other.safetensors"))
    save_file({"model.layers.0.post_feedforward_layernorm.weight": torch.zeros(2)}, str(flat_te))
    save_file({"model.language_model.layers.0.w": torch.zeros(2)}, str(nested_te))
    save_file({"x": torch.zeros(2)}, str(other))
    files = (flat_te, nested_te, other)
    upstream = ([constants.detect_model_version(str(f)) for f in (versioned, plain)],
                [configurator._gemma4_unified_is_comfy_flat(str(f)) for f in files])
    assert upstream == ([(2, 5, 0), ()], [True, False, False])
    monkeypatch.setattr(constants, "safe_open", constants.safe_open)  # restored after the test
    monkeypatch.setattr(configurator, "_gemma4_unified_is_comfy_flat", configurator._gemma4_unified_is_comfy_flat)
    if sys.platform == "win32":
        assert ltx_adapter.install_windows_metadata_shim() is True
        assert ltx_adapter.install_windows_metadata_shim() is True  # idempotent
        assert constants.safe_open is ltx_adapter.PositionalSafeOpen
        assert configurator._gemma4_unified_is_comfy_flat is ltx_adapter._positional_is_comfy_flat
    else:
        monkeypatch.setattr(constants, "safe_open", ltx_adapter.PositionalSafeOpen)
        monkeypatch.setattr(configurator, "_gemma4_unified_is_comfy_flat", ltx_adapter._positional_is_comfy_flat)
    assert ([constants.detect_model_version(str(f)) for f in (versioned, plain)],
            [configurator._gemma4_unified_is_comfy_flat(str(f)) for f in files]) == upstream


def test_per_step_progress_binds_to_the_upstream_denoising_loop(monkeypatch) -> None:
    """Post-S13 D-ui: upstream calls the stage with keyword ``denoiser=`` and every loop calls that denoiser
    once per step; the adapter's counting denoiser reports step k of the distilled schedule's total."""
    import ltx_pipelines.chunks.operators as operators
    import ltx_pipelines.utils.samplers as samplers
    from ltx_pipelines.utils.constants import DISTILLED_SIGMA_VALUES, STAGE_2_DISTILLED_SIGMA_VALUES

    assert "stage(\n            denoiser=denoiser," in inspect.getsource(operators.denoise_chunks)
    for loop in (samplers.euler_denoising_loop, samplers._ancestral_euler_denoising_loop):
        source = inspect.getsource(loop)
        assert "for step_idx in" in source and source.count("= denoiser(") == 1  # one model call per step
    assert ltx_adapter.DIFFUSION_STEPS == len(DISTILLED_SIGMA_VALUES) - 1 + len(STAGE_2_DISTILLED_SIGMA_VALUES) - 1 == 11

    reported: list[tuple] = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)  # CPU only: nothing to wait for
    phases = ltx_adapter._Phases(lambda phase, step=None, steps=None: reported.append((phase, step, steps)),
                                 torch.device("cpu"))  # fmt: skip

    class Stage:
        video_scale_factors = "upstream attribute"

        def __call__(self, *, denoiser, sigmas, **kw):
            for i in range(len(sigmas) - 1):
                denoiser("transformer", i)
            return "states"

    stage = ltx_adapter._Stepped(Stage(), lambda: phases)
    assert stage.video_scale_factors == "upstream attribute"  # attributes still delegate
    assert stage(denoiser=lambda *a: None, sigmas=DISTILLED_SIGMA_VALUES, noiser=None) == "states"
    assert stage(denoiser=lambda *a: None, sigmas=STAGE_2_DISTILLED_SIGMA_VALUES, noiser=None) == "states"
    assert reported == [("diffusion", n, 11) for n in range(1, 12)]
    # Without a render in progress (no phases) the stage is called untouched.
    untouched = ltx_adapter._Stepped(Stage(), lambda: None)
    assert untouched(denoiser=lambda *a: None, sigmas=[1.0, 0.0]) == "states" and len(reported) == 11
