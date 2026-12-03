"""A GGUF image transformer through the real diffusers 0.43.0 and torch on the CPU (ADR 0035, #96; tiny synthetic files).

The app reads a community GGUF of FLUX.2 [klein] (the original FLUX.2 names, Q8_0, BF16 and F32 tensors) as diffusers
reads a FLUX.2 single file, without diffusers' own GGUF path (which keeps the blocks quantized): its plan
(``imagegen/gguf_transformer.py``) must name, cut and order the tensors exactly as diffusers' own conversion
(``convert_flux2_transformer_checkpoint_to_diffusers``) does with the same values, and the driver's load
(``imagegen/driver.py`` ``klein_gguf_transformer``) must give the transformer the official folder's load gives with those
values, bit for bit, into which the LoRAs then fuse as before.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

_spec = importlib.util.spec_from_file_location(
    "imagegen_fakes", Path(__file__).resolve().parents[1] / "unit" / "imagegen_fakes.py")  # fmt: skip
fakes = importlib.util.module_from_spec(_spec)
sys.modules["imagegen_fakes"] = fakes
_spec.loader.exec_module(fakes)

FILE = "klein-tiny-Q8_0.gguf"


@pytest.fixture
def real_matplotlib(monkeypatch):  # noqa: ANN001, ANN201
    """As ``tests/unit/test_image_overlay.py``'s: diffusers' first import fails on a matplotlib mock other tests leave."""
    for name in [n for n in sys.modules if n == "matplotlib" or n.startswith("matplotlib.")]:
        if getattr(sys.modules[name], "__spec__", None) is None:
            monkeypatch.delitem(sys.modules, name)


class Events:
    def __init__(self) -> None:
        self.seen: list = []

    def emit(self, kind: str, **data) -> None:  # noqa: ANN003
        self.seen.append((kind, data))


def _values() -> dict[str, np.ndarray]:
    """Values for the tiny transformer's tensors (diffusers names): normal, the norms near 1."""
    rng = np.random.default_rng(96)
    out = {}
    for name, shape in fakes.TINY_KLEIN.items():
        out[name] = (1 + 0.1 * rng.standard_normal(shape)) if len(shape) == 1 else 0.05 * rng.standard_normal(shape)
    return {k: v.astype(np.float32) for k, v in out.items()}


def _decoded_file(path: Path) -> dict[str, torch.Tensor]:
    """Every tensor of the GGUF as stored, decoded whole in FP32 (the reference's order of operations)."""
    from i_am_the_director_now.inference.gguf_decode import decode_tensor
    from i_am_the_director_now.models.formats import read_gguf_header

    header = read_gguf_header(path)
    with path.open("rb") as handle:
        return {t.name: decode_tensor(handle, header, t) for t in header.tensors}


def _folder(root: Path, state: dict[str, torch.Tensor]) -> Path:
    """An official-style transformer folder (config + one safetensors file) holding ``state``."""
    from safetensors.torch import save_file

    folder = root / "transformer"
    folder.mkdir(parents=True)
    (folder / "config.json").write_text(json.dumps(fakes.TINY_KLEIN_CONFIG), encoding="utf-8")
    save_file({k: v.contiguous() for k, v in state.items()}, str(folder / "diffusion_pytorch_model.safetensors"))
    return folder


@pytest.fixture
def gguf(tmp_path) -> Path:
    return fakes.tiny_klein_gguf(tmp_path / FILE, _values())


def test_the_plan_equals_diffusers_own_flux2_single_file_conversion(gguf, real_matplotlib) -> None:
    from diffusers.loaders.single_file_utils import convert_flux2_transformer_checkpoint_to_diffusers as convert

    from i_am_the_director_now.imagegen import gguf_transformer
    from i_am_the_director_now.inference.gguf_decode import decode_pieces
    from i_am_the_director_now.models.formats import read_gguf_header

    theirs = convert(checkpoint=_decoded_file(gguf))
    header = read_gguf_header(gguf)
    targets = gguf_transformer.plan(header, fakes.TINY_KLEIN)
    with gguf.open("rb") as handle:
        ours = {n: decode_pieces(handle, header, t.pieces, t.shape, dtype=torch.float32) for n, t in targets.items()}
    assert sorted(ours) == sorted(theirs) == sorted(fakes.TINY_KLEIN)
    for name, value in theirs.items():
        assert ours[name].shape == value.shape == fakes.TINY_KLEIN[name], name
        assert torch.equal(ours[name], value), name
    # Not trivially equal: the cut and swapped tensors differ from a plain reading of the file's rows.
    raw = _decoded_file(gguf)["final_layer.adaLN_modulation.1.weight"]
    assert not torch.equal(ours["norm_out.linear.weight"], raw)


@pytest.mark.parametrize("max_elements", [32, 1 << 22])
def test_pieces_decode_in_chunks_of_whole_blocks_like_one_shot(gguf, max_elements) -> None:
    from i_am_the_director_now.imagegen import gguf_transformer
    from i_am_the_director_now.inference.gguf_decode import decode_pieces
    from i_am_the_director_now.models.formats import read_gguf_header

    header = read_gguf_header(gguf)
    target = gguf_transformer.plan(header, fakes.TINY_KLEIN)["transformer_blocks.0.attn.to_v.weight"]
    whole = _decoded_file(gguf)["double_blocks.0.img_attn.qkv.weight"][64:96]
    with gguf.open("rb") as handle:
        got = decode_pieces(handle, header, target.pieces, target.shape, dtype=torch.float32, max_elements=max_elements)
        on_meta = decode_pieces(handle, header, target.pieces, target.shape, dtype=torch.bfloat16, device="meta")
    assert torch.equal(got, whole)
    assert on_meta.device.type == "meta" and on_meta.dtype == torch.bfloat16 and on_meta.shape == (32, 32)


def test_the_driver_loads_the_gguf_into_the_transformer_the_official_folder_gives(gguf, tmp_path, real_matplotlib) -> None:
    from diffusers.loaders.single_file_utils import convert_flux2_transformer_checkpoint_to_diffusers as convert

    from i_am_the_director_now.imagegen import driver

    expected = {k: v.to(torch.bfloat16) for k, v in convert(checkpoint=_decoded_file(gguf)).items()}
    folder = _folder(tmp_path / "official", expected)
    events = Events()
    model = driver.klein_gguf_transformer(gguf, folder, events, device="cpu")
    official = driver.klein_transformer(folder, Events(), device="cpu")
    mine = {k: v.clone() for k, v in model.state_dict().items()}  # state_dict shares the weights the LoRA changes
    theirs = official.state_dict()
    assert sorted(mine) == sorted(theirs) == sorted(fakes.TINY_KLEIN)
    assert all(mine[k].dtype == torch.bfloat16 and torch.equal(mine[k], theirs[k]) for k in theirs)
    assert all(p.device.type == "cpu" and not p.is_meta for p in model.parameters())
    assert ("load", "transformer") == (events.seen[-1][0], events.seen[-1][1]["part"])
    assert events.seen[-1][1]["done"] == events.seen[-1][1]["total"] == len(fakes.TINY_KLEIN)
    # The same LoRA fuses into it exactly as into the official one (fuse_loras writes into the BF16 weights in place).
    lora = tmp_path / "l.safetensors"
    _tiny_lora(lora)
    spec = [{"id": "t2gloss", "path": str(lora), "strength": 0.8, "alpha": None}]
    assert driver.fuse_loras(model, spec, Events()) == driver.fuse_loras(official, spec, Events()) == 6
    after, official_after = model.state_dict(), official.state_dict()
    assert all(torch.equal(after[k], official_after[k]) for k in official_after)
    assert not torch.equal(after["transformer_blocks.0.attn.to_k.weight"], mine["transformer_blocks.0.attn.to_k.weight"])


def _tiny_lora(path: Path) -> None:
    """A LoRA in ai-toolkit's original FLUX.2 naming on the tiny transformer's modules (width 32)."""
    from safetensors.torch import save_file

    g = torch.Generator().manual_seed(7)
    tensors = {}
    for module, (out, inp) in {"double_blocks.0.img_attn.qkv": (96, 32), "single_blocks.0.linear2": (32, 128),
                               "double_blocks.0.txt_mlp.0": (192, 32), "txt_in": (32, 32)}.items():  # fmt: skip
        tensors[f"diffusion_model.{module}.lora_A.weight"] = torch.randn(2, inp, generator=g).to(torch.bfloat16)
        tensors[f"diffusion_model.{module}.lora_B.weight"] = torch.randn(out, 2, generator=g).to(torch.bfloat16)
    save_file(tensors, str(path))


def test_the_driver_refuses_a_gguf_that_is_not_the_models_transformer(tmp_path, real_matplotlib) -> None:
    """The detection refuses such a file before any job; the driver checks again against the model it builds (a file
    changed after its detection)."""
    from i_am_the_director_now.imagegen import driver

    folder = _folder(tmp_path / "official", {k: torch.zeros(s, dtype=torch.bfloat16) for k, s in fakes.TINY_KLEIN.items()})
    short = fakes.tiny_klein_gguf(tmp_path / "short.gguf", drop=("single_blocks.0.norm.key_norm.scale",))
    with pytest.raises(ValueError, match=r"lacks 1 tensors \(e.g. single_transformer_blocks.0.attn.norm_k.weight\)"):
        driver.klein_gguf_transformer(short, folder, Events(), device="cpu")
    extra = fakes.tiny_klein_gguf(tmp_path / "extra.gguf", extra=[("guidance_in.in_layer.weight", "BF16", (32, 32), None)])
    with pytest.raises(ValueError, match="the GGUF has a tensor the model does not: time_guidance_embed.guidance"):
        driver.klein_gguf_transformer(extra, folder, Events(), device="cpu")


def test_the_pipeline_takes_a_gguf_single_file_by_its_header_and_a_safetensors_one_as_before(tmp_path, monkeypatch) -> None:
    """``Flux2Klein``: a single file whose header is a GGUF loads through :func:`klein_gguf_transformer` onto the device
    the model loads on (the CPU offloaded); a safetensors single file through ``from_single_file`` as before; a diffusers
    folder through the positional load. Fakes stand in for diffusers (as ``tests/unit/test_small_cards.py`` does)."""
    import types

    from i_am_the_director_now.imagegen import driver

    calls: list = []

    class Pipe:
        transformer = None

        def enable_sequential_cpu_offload(self, **kw) -> None:  # noqa: ANN003
            pass

        def set_progress_bar_config(self, **kw) -> None:  # noqa: ANN003
            pass

    class Pipeline:
        @staticmethod
        def from_pretrained(folder, **kw) -> Pipe:  # noqa: ANN001, ANN003
            calls.append(("pipeline", kw["transformer"]))
            return Pipe()

    class Transformer:
        @staticmethod
        def from_single_file(path, **kw) -> str:  # noqa: ANN001, ANN003
            return f"from_single_file {Path(path).name}"

    fake = types.ModuleType("diffusers")
    fake.Flux2KleinPipeline, fake.Flux2Transformer2DModel = Pipeline, Transformer
    monkeypatch.setitem(sys.modules, "diffusers", fake)
    monkeypatch.setattr(driver, "klein_gguf_transformer",
                        lambda path, folder, events, device: f"gguf {Path(path).name} {folder.name}@{device}")  # fmt: skip
    monkeypatch.setattr(driver, "klein_transformer", lambda folder, events, device: f"folder@{device}")
    monkeypatch.setattr(driver, "klein_text_encoder", lambda folder, events, device: "text_encoder")
    monkeypatch.setattr(driver, "elsewhere", lambda model, extra, dtype, device: {})
    monkeypatch.setattr(driver, "check_model_code", lambda model: None)
    monkeypatch.setattr(driver, "memory", lambda: {})
    gguf = fakes.tiny_klein_gguf(tmp_path / "klein" / "q8.bin")  # its name does not decide: its header does
    single = fakes.write_safetensors(tmp_path / "klein2" / "k.gguf", {"x": ("BF16", (2, 2))})
    paired = [("transformer", str(tmp_path / "system" / "transformer"), "system")]
    for path, want in ((gguf, "gguf q8.bin transformer@"), (single, "from_single_file k.gguf")):
        job = {"model": {"layout": "single-file", "path": str(path), "components": str(tmp_path / "system"),
                         "parts": paired}, "loras": []}  # fmt: skip
        for offload, device in ((False, "cuda"), (True, "cpu")):
            calls.clear()
            driver.Flux2Klein(job, Events(), offload=offload)
            assert calls == [("pipeline", want + device if want.endswith("@") else want)]
    calls.clear()
    driver.Flux2Klein({"model": {"layout": "diffusers", "components": "c", "parts": paired}, "loras": []}, Events())
    assert calls == [("pipeline", "folder@cuda")]


def test_the_load_reads_the_file_a_chunk_at_a_time(gguf, tmp_path, monkeypatch, real_matplotlib) -> None:
    """Host RAM holds one chunk of the file's bytes at a time: every read the load makes is at most one chunk."""
    from i_am_the_director_now.imagegen import driver
    from i_am_the_director_now.inference import gguf_decode

    folder = _folder(tmp_path / "official", {k: torch.zeros(s, dtype=torch.bfloat16) for k, s in fakes.TINY_KLEIN.items()})
    real = gguf_decode.decode_pieces
    sizes: list[int] = []

    def counted(handle, *args, **kw):  # noqa: ANN001, ANN002, ANN003, ANN202
        class Handle:
            def seek(self, at):  # noqa: ANN001, ANN202
                return handle.seek(at)

            def readinto(self, view):  # noqa: ANN001, ANN202
                sizes.append(len(view))
                return handle.readinto(view)

        return real(Handle(), *args, **{**kw, "max_elements": 64})

    monkeypatch.setattr(gguf_decode, "decode_pieces", counted)
    driver.klein_gguf_transformer(gguf, folder, Events(), device="cpu")
    # 64 values a chunk: at most 2 Q8_0 blocks (68 bytes), 64 BF16 (128) or 64 F32 values (256)
    assert sizes and max(sizes) <= 256 and len(sizes) > len(fakes.TINY_KLEIN)
