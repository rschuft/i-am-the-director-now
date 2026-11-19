"""The Licon MSR port (post-S13 I5): slot embedding, order, offsets, positions, resizing, the custom item.

CPU only, random tensors. Every expected value is computed the way the plugin
(liconstudio/ComfyUI-LTX2.5-MSR@03061c18 ``nodes.py``) and the ComfyUI code it calls
(Comfy-Org/ComfyUI@1568e6cf ``nodes_lt.py`` / ``symmetric_patchifier.py`` / ``utils.py``) compute it.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("ltx_core")

from ltx_core.components.patchifiers import VideoLatentPatchifier  # noqa: E402
from ltx_core.tools import VideoLatentTools  # noqa: E402
from ltx_core.types import VideoLatentShape  # noqa: E402

from i_am_the_director_now.inference import msr, recipe  # noqa: E402
from i_am_the_director_now.models.reference_adapter import SLOT_TENSORS  # noqa: E402


def _state(seed: int = 0, freqs: int = 16, hidden: int = 256, dim: int = 128) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return {
        "frequencies": torch.rand(freqs, generator=g) * 10,
        "net.0.weight": torch.randn(hidden, 1 + 2 * freqs, generator=g) * 0.1,
        "net.0.bias": torch.randn(hidden, generator=g) * 0.1,
        "net.2.weight": torch.randn(dim, hidden, generator=g) * 0.1,
        "net.2.bias": torch.randn(dim, generator=g) * 0.1,
    }


def _plugin_slot_embedding(slot_id, state):  # noqa: ANN001 - nodes.py:155-168, transcribed
    frequencies = state["frequencies"].float()
    scaled = torch.tensor(float(slot_id)) / 16.0
    phases = scaled * frequencies
    features = torch.cat((scaled.reshape(1), torch.sin(phases), torch.cos(phases)))
    hidden = torch.nn.functional.silu(torch.nn.functional.linear(features, state["net.0.weight"].float(), state["net.0.bias"].float()))
    return torch.nn.functional.linear(hidden, state["net.2.weight"].float(), state["net.2.bias"].float())


@pytest.mark.parametrize("slot", [1, 2, 3, 4, 5])
def test_slot_embedding_is_the_plugins(slot: int) -> None:
    state = _state(slot)
    got = msr.slot_embedding(slot, state, "cpu", torch.float32)
    assert got.shape == (128,)
    assert torch.equal(got, _plugin_slot_embedding(slot, state))
    assert not torch.allclose(msr.slot_embedding(1, state, "cpu", torch.float32),
                              msr.slot_embedding(2, state, "cpu", torch.float32))  # fmt: skip


def test_slot_embedding_from_bf16_extras_and_dtype() -> None:
    state = {k: v.bfloat16() for k, v in _state(7).items()}
    got = msr.slot_embedding(3, state, "cpu", torch.bfloat16)
    assert got.dtype == torch.bfloat16
    assert torch.equal(got, _plugin_slot_embedding(3, state).bfloat16())


def test_order_offsets_and_frames() -> None:
    slots = msr.ordered_references([("a.png", False), ("bg.png", True), ("b.png", False)])
    assert [(s.slot, s.path, s.background) for s in slots] == [(1, "a.png", False), (2, "b.png", False), (3, "bg.png", True)]
    assert [msr.frame_offset(i, 3) for i in range(3)] == [-3, -2, -1]  # nodes.py:835
    assert [msr.frame_offset(i, 1) for i in range(1)] == [-1]
    assert msr.kept_frames(33) == 33 and msr.kept_frames(25) == 25 and msr.kept_frames(30) == 25
    assert msr.REFERENCE_FRAMES == recipe.MSR_REFERENCE_FRAMES == 33
    with pytest.raises(Exception, match="1-5"):
        msr.ordered_references([])
    with pytest.raises(Exception, match="background"):
        msr.ordered_references([("x.png", True), ("y.png", True)])


def _tools(frames: int = 3, h: int = 2, w: int = 2, fps: float = 24.0) -> VideoLatentTools:
    return VideoLatentTools(VideoLatentPatchifier(1), VideoLatentShape(1, 128, frames, h, w), fps)


@pytest.mark.parametrize("offset", [-1, -3, -5])
def test_positions_reproduce_comfyui_append_keyframe(offset: int) -> None:
    tools = _tools()
    latent = torch.randn(1, 128, 5, 2, 2)
    pos = msr.MsrReferenceCondition(latent, offset).positions(tools)
    # ComfyUI latent_to_pixel_coords(causal_fix=True): t*8 then (x + 1 - 8).clamp(min=0); + frame_idx; / fps.
    starts = [max(0, t * 8 + 1 - 8) + offset for t in range(5)]
    ends = [max(0, (t + 1) * 8 + 1 - 8) + offset for t in range(5)]
    per_frame = pos[0, 0].reshape(5, 4, 2)  # tokens are frame-major (2x2 spatial per latent frame)
    assert torch.allclose(per_frame[:, :, 0] * 24.0, torch.tensor(starts, dtype=torch.float32)[:, None].expand(5, 4))
    assert torch.allclose(per_frame[:, :, 1] * 24.0, torch.tensor(ends, dtype=torch.float32)[:, None].expand(5, 4))
    # spatial axes as any token: pixel coordinates of the 2x2 grid at 32 px per latent cell
    assert sorted(set(pos[0, 1, :, 0].tolist())) == [0.0, 32.0] and sorted(set(pos[0, 2, :, 1].tolist())) == [32.0, 64.0]


def test_apply_to_appends_clean_unmarked_tokens_after_the_clip() -> None:
    tools = _tools()
    state = tools.create_initial_state("cpu", torch.float32)
    first = torch.randn(1, 128, 5, 2, 2)
    second = torch.randn(1, 128, 5, 2, 2)
    out = msr.MsrReferenceCondition(second, -1).apply_to(msr.MsrReferenceCondition(first, -2).apply_to(state, tools), tools)
    clip = 3 * 4
    assert out.latent.shape == (1, clip + 40, 128)
    assert torch.equal(out.clean_latent[:, clip:clip + 20], tools.patchifier.patchify(first))  # pic1 first
    assert torch.equal(out.clean_latent[:, clip + 20:], tools.patchifier.patchify(second))
    assert torch.count_nonzero(out.latent[:, clip:]) == 0
    assert torch.all(out.denoise_mask.tensor[:, clip:] == 0.0)  # strength 1: clean
    assert torch.equal(out.positions[:, :, :clip], state.positions)
    assert torch.all(out.keyframes_mask[:, clip:] == 0) and torch.equal(out.keyframes_mask[:, :clip], state.keyframes_mask)
    assert out.attention_mask is None


def test_upstream_sources_are_the_reviewed_ones() -> None:
    msr.check_upstream()


def _image(h: int, w: int) -> torch.Tensor:
    return torch.rand(1, h, w, 3, generator=torch.Generator().manual_seed(h * 1000 + w))


def _comfy_center(images: torch.Tensor, width: int, height: int) -> torch.Tensor:
    s = images.movedim(-1, 1)
    old_w, old_h = s.shape[-1], s.shape[-2]
    old_a, new_a = old_w / old_h, width / height
    x = y = 0
    if old_a > new_a:
        x = round((old_w - old_w * (new_a / old_a)) / 2)
    elif old_a < new_a:
        y = round((old_h - old_h * (old_a / new_a)) / 2)
    s = s.narrow(-2, y, old_h - y * 2).narrow(-1, x, old_w - x * 2)
    return torch.nn.functional.interpolate(s, size=(height, width), mode="bilinear").movedim(1, -1)


def test_resize_same_family_larger_covers_and_crops() -> None:
    img = _image(448, 800)
    out = msr.resize_reference(img, 384, 224, background=False)
    assert out.shape == (1, 224, 384, 3)
    assert torch.equal(out, _comfy_center(img, 384, 224))


def test_resize_identical_size_is_untouched() -> None:
    img = _image(224, 384)
    assert msr.resize_reference(img, 384, 224, background=False) is img


def test_resize_other_family_pads_white() -> None:
    img = _image(400, 300)  # portrait into a landscape canvas: contain, white padding
    out = msr.resize_reference(img, 384, 224, background=False)
    assert out.shape == (1, 224, 384, 3)
    scale = min(384 / 300, 224 / 400)
    rw, rh = round(300 * scale), round(400 * scale)
    left = (384 - rw) // 2
    assert torch.all(out[:, :, :left] == 1.0) and torch.all(out[:, :, left + rw:] == 1.0)
    expected = torch.nn.functional.interpolate(img.movedim(-1, 1), size=(rh, rw), mode="bilinear").movedim(1, -1)
    assert torch.equal(out[:, :rh, left:left + rw], expected)


def test_resize_smaller_same_family_pads_white() -> None:
    img = _image(100, 180)
    out = msr.resize_reference(img, 384, 224, background=False)
    assert torch.all(out[:, 0, 0] == 1.0) and out.shape == (1, 224, 384, 3)


def test_background_always_covers() -> None:
    img = _image(400, 300)
    assert torch.equal(msr.resize_reference(img, 384, 224, background=True), _comfy_center(img, 384, 224))


class _Encoder:
    """Records its input; returns a deterministic latent of the shape the LTX VAE produces."""

    def __init__(self) -> None:
        self.inputs: list[torch.Tensor] = []

    def __call__(self, sample: torch.Tensor) -> torch.Tensor:
        self.inputs.append(sample)
        b, _, f, h, w = sample.shape
        return torch.ones(b, 128, 1 + (f - 1) // 8, h // 32, w // 32, dtype=sample.dtype)


def test_encode_repeats_33_frames_adds_the_slot_embedding_and_orders_offsets(tmp_path) -> None:  # noqa: ANN001
    from PIL import Image

    paths = []
    for i, size in enumerate(((384, 224), (200, 300))):
        p = tmp_path / f"r{i}.png"
        Image.new("RGB", size, (10 * i, 128, 250)).save(p)
        paths.append(str(p))
    state = _state(3)
    adapter = msr.MsrAdapter(type("Info", (), {"id": "x", "sha256": "0" * 64})(), state)
    refs = msr.MsrReferences.load(adapter, [(paths[0], False), (paths[1], True)])
    enc = _Encoder()
    items = refs.encode(enc, 224, 384, torch.float32, torch.device("cpu"))
    assert [i.frame_idx for i in items] == [-2, -1]
    assert all(x.shape == (1, 3, 33, 224, 384) for x in enc.inputs)
    assert torch.allclose(enc.inputs[0][0, :, 0], enc.inputs[0][0, :, 32])  # one still, repeated
    assert float(enc.inputs[0].min()) >= -1.0 and float(enc.inputs[0].max()) <= 1.0
    for slot, item in zip((1, 2), items, strict=True):
        assert item.latent.shape == (1, 128, 5, 7, 12)
        emb = _plugin_slot_embedding(slot, state)
        assert torch.allclose(item.latent[0, :, 2, 3, 4], 1.0 + emb)
    assert refs.encoded == [{"width": 384, "height": 224, "latents": [[1, 128, 5, 7, 12], [1, 128, 5, 7, 12]]}]


def test_slot_state_takes_the_five_tensors() -> None:
    from i_am_the_director_now.models.reference_adapter import ReferenceAdapterInfo

    raw = {f"diffusion_model.reference_slot_embedding.{k}": v for k, v in _state().items()}
    info = ReferenceAdapterInfo("m", "0" * 64, "r", "msr", tuple((k, f"diffusion_model.reference_slot_embedding.{k}") for k in SLOT_TENSORS), 128, 16)
    assert tuple(msr.slot_state(info, raw)) == SLOT_TENSORS
