"""The Licon MSR port (post-S13 I5): slot embedding, order, offsets, positions, resizing, the custom item.

CPU only, random tensors. Expected values follow the behaviour the plugin specifies
(liconstudio/ComfyUI-LTX2.5-MSR@03061c18 ``nodes.py``), written out as plain numbers here.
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
    assert [msr.frame_offset(i, 3, "plugin") for i in range(3)] == [-3, -2, -1]  # nodes.py:835
    assert [msr.frame_offset(i, 1, "plugin") for i in range(1)] == [-1]
    # I5b (candidate C3): one 33-frame window per slot, in the same order, the last ending at pixel time 0.
    assert [msr.frame_offset(i, 3, "before-clip") for i in range(3)] == [-99, -66, -33]
    assert msr.frame_offset(0, 1) == (-33 if recipe.MSR_PLACEMENT == "before-clip" else -1)
    with pytest.raises(Exception, match="placement"):
        msr.frame_offset(0, 1, "elsewhere")
    assert msr.kept_frames(33) == 33 and msr.kept_frames(25) == 25 and msr.kept_frames(30) == 25
    assert msr.REFERENCE_FRAMES == recipe.MSR_REFERENCE_FRAMES == 33
    with pytest.raises(Exception, match="1-5"):
        msr.ordered_references([])
    with pytest.raises(Exception, match="background"):
        msr.ordered_references([("x.png", True), ("y.png", True)])


def _tools(frames: int = 3, h: int = 2, w: int = 2, fps: float = 24.0) -> VideoLatentTools:
    return VideoLatentTools(VideoLatentPatchifier(1), VideoLatentShape(1, 128, frames, h, w), fps)


@pytest.mark.parametrize("offset", [-1, -3, -5, -33])
def test_positions_are_causal_fixed_pixel_times_shifted_by_the_offset(offset: int) -> None:
    tools = _tools()
    latent = torch.randn(1, 128, 5, 2, 2)
    pos = msr.MsrReferenceCondition(latent, offset).positions(tools)
    # Causal-fixed pixel extents of 5 latent frames: [0,1), [1,9), [9,17), [17,25), [25,33); + offset; / fps.
    starts = [s + offset for s in (0, 1, 9, 17, 25)]
    ends = [e + offset for e in (1, 9, 17, 25, 33)]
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


@pytest.mark.parametrize("slots", [1, 2, 5])
def test_before_clip_windows_never_overlap_each_other_or_the_clip(slots: int) -> None:
    tools = _tools()
    spans = []
    for i in range(slots):
        pos = msr.MsrReferenceCondition(torch.randn(1, 128, 5, 2, 2), msr.frame_offset(i, slots, "before-clip")).positions(tools)
        spans.append((float(pos[0, 0, :, 0].min()) * 24.0, float(pos[0, 0, :, 1].max()) * 24.0))
    assert spans[-1][1] == 0.0 and all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))
    assert all(end <= 0.0 for _, end in spans)  # the clip starts at pixel time 0


def test_upstream_sources_are_the_reviewed_ones() -> None:
    msr.check_upstream()


def _image(h: int, w: int) -> torch.Tensor:
    return torch.rand(1, h, w, 3, generator=torch.Generator().manual_seed(h * 1000 + w))


def _crop_then_resize(images: torch.Tensor, top: int, left: int, h: int, w: int, width: int, height: int) -> torch.Tensor:
    region = images[:, top:top + h, left:left + w].movedim(-1, 1)
    return torch.nn.functional.interpolate(region, size=(height, width), mode="bilinear").movedim(1, -1)


def test_aspect_crop_takes_equal_margins() -> None:
    assert msr.aspect_crop_size(448, 800, 224, 384) == (448, 768)  # 32 px too wide: 16 off each side
    assert msr.aspect_crop_size(400, 300, 224, 384) == (176, 300)  # 225 px too tall: 112 off each side
    assert msr.aspect_crop_size(448, 768, 224, 384) == (448, 768)


def test_resize_same_family_larger_covers_and_crops() -> None:
    img = _image(448, 800)
    out = msr.resize_reference(img, 384, 224, background=False)
    assert out.shape == (1, 224, 384, 3)
    assert torch.equal(out, _crop_then_resize(img, 0, 16, 448, 768, 384, 224))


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
    assert torch.equal(msr.resize_reference(img, 384, 224, background=True), _crop_then_resize(img, 112, 0, 176, 300, 384, 224))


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
    refs.placement = "plugin"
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
