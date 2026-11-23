"""The reference-sheet conditioning (post-S13 I7): upstream's IC-LoRA reference path fed with the looped sheet.

CPU only, fake VAE encoder. What is checked: the sheet is verified by SHA-256, repeated over the stage's pixel
frames (or the first N on the causal grid), preprocessed and encoded by upstream's function at each stage's size,
and appended after upstream's own items as ``VideoConditionByReferenceLatent`` tokens: clean, unmarked, and at the
SAME positions as the target's tokens.
"""

from __future__ import annotations

import hashlib
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("ltx_core")

from ltx_core.components.patchifiers import VideoLatentPatchifier  # noqa: E402
from ltx_core.conditioning import VideoConditionByReferenceLatent  # noqa: E402
from ltx_core.tools import VideoLatentTools  # noqa: E402
from ltx_core.types import VIDEO_SCALE_FACTORS, VideoLatentShape  # noqa: E402
from PIL import Image  # noqa: E402

from i_am_the_director_now.inference import ingredients, recipe  # noqa: E402
from i_am_the_director_now.inference.engine import WorkerFailure  # noqa: E402
from i_am_the_director_now.inference.protocol import ReferenceSheetRef  # noqa: E402

LORA = "ff873a5beada3c579a8137c7c53343916f78bcc9a529ba910143073fe8715e95"


class _Encoder:
    """Records its input; returns a latent of the shape the LTX VAE produces."""

    video_scale_factors = VIDEO_SCALE_FACTORS

    def __init__(self) -> None:
        self.inputs: list[torch.Tensor] = []

    def __call__(self, sample: torch.Tensor) -> torch.Tensor:
        self.inputs.append(sample)
        b, _, f, h, w = sample.shape
        return torch.full((b, 128, 1 + (f - 1) // 8, h // 32, w // 32), 0.5, dtype=sample.dtype)


def _sheet(tmp_path, size=(384, 224)):  # noqa: ANN001, ANN202
    path = tmp_path / "sheet.png"
    image = Image.new("RGB", size, (0, 0, 0))
    image.paste(Image.new("RGB", (100, 100), (200, 120, 40)), (20, 20))
    image.save(path)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    return ReferenceSheetRef(str(path).replace("/", "\\"), sha, "ic-lora-ingredients", LORA)


def _chunk(pixel_frames: int, h: int = 7, w: int = 12, video: bool = True):  # noqa: ANN202
    latent_frames = 1 + (pixel_frames - 1) // 8
    return SimpleNamespace(
        video=torch.zeros(1, 128, latent_frames, h, w) if video else None,
        layout=SimpleNamespace(pixel_frames=pixel_frames, start_pixel_frame=0, prev_video_carry_frames=0),
    )


def test_the_upstream_reference_path_is_the_reviewed_one() -> None:
    ingredients.check_upstream()


def test_reference_frames_policy() -> None:
    assert ingredients.reference_frames(313, 0) == 313  # no limit: the whole render
    assert recipe.INGREDIENTS_REFERENCE_FRAMES is None  # the main arm: the sheet looped over the whole render
    assert ingredients.reference_frames(313, 121) == 121
    assert ingredients.reference_frames(289, 121) == 121
    assert ingredients.reference_frames(97, 121) == 97
    assert ingredients.reference_frames(313, 120) == 113  # on the causal grid


def test_the_sheet_must_match_its_sha256(tmp_path) -> None:  # noqa: ANN001
    ref = _sheet(tmp_path)
    sheet = ingredients.ReferenceSheetConditioning.load(ref)
    assert sheet.still.shape == (1, 224, 384, 3) and sheet.still.dtype == torch.uint8
    bad = ReferenceSheetRef(ref.path, "0" * 64, ref.lora_id, ref.lora_sha256)
    with pytest.raises(WorkerFailure, match="SHA-256"):
        ingredients.ReferenceSheetConditioning.load(bad)


def test_the_sheet_is_looped_over_the_stage_and_appended_after_upstreams_items(tmp_path, monkeypatch) -> None:  # noqa: ANN001
    monkeypatch.setattr(recipe, "INGREDIENTS_REFERENCE_FRAMES", None)
    sheet = ingredients.ReferenceSheetConditioning.load(_sheet(tmp_path, (768, 448)))
    encoder = _Encoder()
    conditioner = lambda fn: fn(encoder)  # noqa: E731 - the ImageConditioner block's call shape
    marker = object()
    make = sheet.wrap(lambda images, num_frames: (lambda chunk: [marker]), conditioner)([], 313)
    stage1 = make(_chunk(313, 7, 12))  # 384x224
    stage2 = make(_chunk(313, 14, 24))  # 768x448
    for items in (stage1, stage2):
        assert items[0] is marker and len(items) == 2
        ref = items[1]
        assert isinstance(ref, VideoConditionByReferenceLatent)
        assert (ref.strength, ref.downscale_factor, ref.temporal_scale_factor, ref.first_latent_frame) == (1.0, 1, 1, 0)
    assert [tuple(x.shape) for x in encoder.inputs] == [(1, 3, 313, 224, 384), (1, 3, 313, 448, 768)]
    clip = encoder.inputs[1]
    assert torch.equal(clip[:, :, 0], clip[:, :, 312])  # one still on every frame
    assert float(clip.min()) >= -1.0 and float(clip.max()) <= 1.0 and float(clip.min()) == -1.0  # black is -1
    assert tuple(stage2[1].latent.shape) == (1, 128, 40, 14, 24)
    assert sheet.encoded == [{"width": 384, "height": 224, "frames": 313, "latents": [[1, 128, 40, 7, 12]]},
                             {"width": 768, "height": 448, "frames": 313, "latents": [[1, 128, 40, 14, 24]]}]  # fmt: skip
    assert make(_chunk(313, video=False)) == [marker]  # an audio-only chunk gets nothing


def test_the_alternative_uses_only_the_first_frames(tmp_path, monkeypatch) -> None:  # noqa: ANN001
    monkeypatch.setattr(recipe, "INGREDIENTS_REFERENCE_FRAMES", 121)
    sheet = ingredients.ReferenceSheetConditioning.load(_sheet(tmp_path))
    encoder = _Encoder()
    items = sheet.items(_chunk(313), lambda fn: fn(encoder))
    assert tuple(encoder.inputs[0].shape) == (1, 3, 121, 224, 384) and tuple(items[0].latent.shape) == (1, 128, 16, 7, 12)


def test_reference_tokens_sit_at_the_targets_positions_clean_and_unmarked() -> None:
    tools = VideoLatentTools(VideoLatentPatchifier(1), VideoLatentShape(1, 128, 5, 2, 3), 24.0)
    state = tools.create_initial_state("cpu", torch.float32)
    latent = torch.randn(1, 128, 5, 2, 3)
    out = VideoConditionByReferenceLatent(latent, strength=recipe.INGREDIENTS_STRENGTH).apply_to(state, tools)
    n = 5 * 2 * 3
    assert out.latent.shape == (1, 2 * n, 128)
    assert torch.equal(out.positions[:, :, n:], state.positions)  # the same space/time coordinates as the target
    assert torch.equal(out.clean_latent[:, n:], tools.patchifier.patchify(latent))
    assert torch.all(out.denoise_mask.tensor[:, n:] == 0.0) and torch.all(out.keyframes_mask[:, n:] == 0)
    assert out.attention_mask is None
