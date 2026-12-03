"""A GGUF FLUX.2 [klein] transformer read as the diffusers transformer's tensors (stdlib only; ADR 0035).

The project owner's decision (#3, ADR 0035): a GGUF is a file the user places in the overlay; it is decoded while the
model loads into the form of today's files, so memory, render speed and LoRAs stay as they are. For the image model that
form is diffusers' ``Flux2Transformer2DModel`` in BF16, and a GGUF transformer is one file, so it is the image overlay's
*single file* (``imagegen/detect.py``): alone in its model folder, paired with an installed klein model for its
configuration, text encoder, VAE, tokenizer and scheduler.

Community GGUF files of klein (unsloth/FLUX.2-klein-4B-GGUF) keep the original FLUX.2 names (``double_blocks.N.img_attn.qkv``,
``single_blocks.N.linear1``, ...). Which tensor of the model each one is, is what diffusers 0.43.0 decides when it loads
a FLUX.2 single file (``Flux2Transformer2DModel.from_single_file``): unless the file's names are exactly the model's
(``single_file_model._should_convert_state_dict_to_diffusers``) it applies
``single_file_utils.convert_flux2_transformer_checkpoint_to_diffusers``. :func:`plan` is that conversion, step for step,
on row runs instead of tensors, so the app can check a file without torch and the driver can read each model tensor
straight from the file:

1. every name has each of :data:`RENAMES` replaced in turn (substrings, in diffusers' order);
2. a name holding ``adaLN_modulation`` and ``.weight`` becomes :data:`ADA_NORM`'s, its two halves swapped
   (``swap_scale_shift``: the original's shift-then-scale becomes scale-then-shift);
3. ``double_blocks.N.<part>.<param>`` becomes ``transformer_blocks.N.<DOUBLE_BLOCK[part]>.<param>`` (``scale`` read as
   ``weight``), a fused ``qkv`` cut in three along its outermost dim (``torch.chunk``) into ``to_q``/``to_k``/``to_v``
   (``img``) or ``add_q_proj``/``add_k_proj``/``add_v_proj`` (``txt``);
4. ``single_blocks.N.<part>.<param>`` becomes ``single_transformer_blocks.N.<SINGLE_BLOCK[part]>.<param>``.

A name diffusers cannot convert (its own code would raise there) is refused here with the reason. The plan is then
compared with the model's names and shapes, the whole set exactly (:func:`structure_diff`). Only the tensor infos are
read; the file's key/value metadata never builds or chooses anything. The cuts are along the outermost dim, so each is a
run of whole rows, and a row of a GGUF tensor is whole blocks (``gguf_blocks.row_slice``).

``tests/contract/test_gguf_image_transformer.py`` checks this plan against diffusers' own conversion of the same tensors
(names, shapes and values); a re-pin of diffusers that changes the conversion fails there.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass

from i_am_the_director_now.models.formats import GgufHeader, GgufTensor
from i_am_the_director_now.models.gguf_blocks import check_decodable, decoded_shape, row_slice
from i_am_the_director_now.models.weight_formats import UnsupportedFormat

# convert_flux2_transformer_checkpoint_to_diffusers (diffusers 0.43.0), in its order.
RENAMES = (
    ("img_in", "x_embedder"),
    ("txt_in", "context_embedder"),
    ("time_in.in_layer", "time_guidance_embed.timestep_embedder.linear_1"),
    ("time_in.out_layer", "time_guidance_embed.timestep_embedder.linear_2"),
    ("guidance_in.in_layer", "time_guidance_embed.guidance_embedder.linear_1"),
    ("guidance_in.out_layer", "time_guidance_embed.guidance_embedder.linear_2"),
    ("double_stream_modulation_img.lin", "double_stream_modulation_img.linear"),
    ("double_stream_modulation_txt.lin", "double_stream_modulation_txt.linear"),
    ("single_stream_modulation.lin", "single_stream_modulation.linear"),
    ("final_layer.linear", "proj_out"),
)
ADA_NORM = {"final_layer.adaLN_modulation.1": "norm_out.linear"}
DOUBLE_BLOCK = {
    "img_attn.norm.query_norm": "attn.norm_q",
    "img_attn.norm.key_norm": "attn.norm_k",
    "img_attn.proj": "attn.to_out.0",
    "img_mlp.0": "ff.linear_in",
    "img_mlp.2": "ff.linear_out",
    "txt_attn.norm.query_norm": "attn.norm_added_q",
    "txt_attn.norm.key_norm": "attn.norm_added_k",
    "txt_attn.proj": "attn.to_add_out",
    "txt_mlp.0": "ff_context.linear_in",
    "txt_mlp.2": "ff_context.linear_out",
}
SINGLE_BLOCK = {
    "linear1": "attn.to_qkv_mlp_proj",
    "linear2": "attn.to_out",
    "norm.query_norm": "attn.norm_q",
    "norm.key_norm": "attn.norm_k",
}
QKV = {"img": ("attn.to_q", "attn.to_k", "attn.to_v"), "txt": ("attn.add_q_proj", "attn.add_k_proj", "attn.add_v_proj")}
SPECIAL = ("adaLN_modulation", "double_blocks", "single_blocks")  # diffusers' TRANSFORMER_SPECIAL_KEYS_REMAP, in order


@dataclass(frozen=True)
class Target:
    """One tensor of the model: its name, its shape (outermost first) and the GGUF tensors or row runs it is made of,
    one after the other along its outermost dim."""

    name: str
    shape: tuple[int, ...]
    pieces: tuple[GgufTensor, ...]


class NotConvertible(UnsupportedFormat):
    """A GGUF tensor name diffusers' FLUX.2 single-file conversion cannot convert (user-facing words)."""


def _chunk(tensor: GgufTensor, count: int) -> list[GgufTensor]:
    """``torch.chunk(t, count, dim=0)`` as row runs: chunks of ``ceil(rows / count)`` rows, the last one shorter."""
    rows = tensor.dims[-1]
    size = -(-rows // count)
    return [row_slice(tensor, first, min(rows, first + size)) for first in range(0, rows, size)] if rows else []


def _parts(key: str) -> tuple[list[str], str]:
    parts = key.split(".")
    return parts, "weight" if parts[-1] == "scale" else parts[-1]


def _convert(key: str, pieces: tuple[GgufTensor, ...]) -> dict[str, tuple[GgufTensor, ...]]:
    """Diffusers' special handlers for one renamed key (step 2, 3 or 4 of the module): what it becomes, ``{key:
    pieces}`` when no handler changes it."""
    same = {key: pieces}
    matched = [s for s in SPECIAL if s in key]
    if len(matched) > 1:
        raise NotConvertible(f"{key}: names both {matched[0]} and {matched[1]}, which diffusers cannot convert")
    if not matched:
        return same
    if matched[0] == "adaLN_modulation":
        if ".weight" not in key:
            return same
        stem, param = key.rsplit(".", 1)
        if stem not in ADA_NORM:
            raise NotConvertible(f"{key}: not {', '.join(ADA_NORM)}, the one such tensor diffusers converts")
        (whole,) = pieces
        if whole.dims[-1] < 2:
            raise NotConvertible(f"{key}: too few rows to swap its shift and scale")
        shift, scale = _chunk(whole, 2)
        return {f"{ADA_NORM[stem]}.{param}": (scale, shift)}
    if ".weight" not in key and ".bias" not in key and ".scale" not in key:
        return same
    prefix = "double_blocks." if matched[0] == "double_blocks" else "single_blocks."
    if prefix not in key:
        return same
    parts, param = _parts(key)
    if len(parts) < 4:
        raise NotConvertible(f"{key}: not a FLUX.2 block's tensor diffusers knows")
    block, within = parts[1], ".".join(parts[2:-1])
    if prefix == "single_blocks.":
        if within not in SINGLE_BLOCK:
            raise NotConvertible(f"{key}: {within} is no part of a FLUX.2 single block")
        return {f"single_transformer_blocks.{block}.{SINGLE_BLOCK[within]}.{param}": pieces}
    if "qkv" in within:
        modality = parts[2]
        kind = "img" if "img" in modality else "txt" if "txt" in modality else None
        if kind is None:
            raise NotConvertible(f"{key}: a fused qkv of neither the image nor the text stream")
        (whole,) = pieces
        cut = _chunk(whole, 3)
        if len(cut) != 3:
            raise NotConvertible(f"{key}: too few rows to cut into q, k and v")
        return {f"transformer_blocks.{block}.{name}.{param}": (piece,) for name, piece in zip(QKV[kind], cut, strict=True)}
    if within not in DOUBLE_BLOCK:
        raise NotConvertible(f"{key}: {within} is no part of a FLUX.2 double block")
    return {f"transformer_blocks.{block}.{DOUBLE_BLOCK[within]}.{param}": pieces}


def plan(header: GgufHeader, model_names: Collection[str]) -> dict[str, Target]:
    """The model tensors a GGUF with ``header`` becomes for a model whose tensors are ``model_names`` (see the module).

    Raises ``UnsupportedFormat`` naming a block type the app does not decode, and :class:`NotConvertible` for a name
    diffusers' conversion cannot convert or two tensors it would put under one name (diffusers would keep one of them
    silently). Whether the result is exactly the model's tensors is the caller's check (:func:`structure_diff`)."""
    for tensor in header.tensors:
        check_decodable(tensor)
    state: dict[str, tuple[GgufTensor, ...]] = {t.name: (t,) for t in header.tensors}
    if set(state) != set(model_names):  # diffusers converts unless the names are exactly the model's
        renamed: dict[str, tuple[GgufTensor, ...]] = {}
        for key, pieces in state.items():
            new = key
            for old, rep in RENAMES:
                new = new.replace(old, rep)
            if new in renamed:
                raise NotConvertible(f"{key}: diffusers would put two tensors under {new}")
            renamed[new] = pieces
        state = renamed
        for key in list(state):
            produced = _convert(key, state[key])
            if produced == {key: state[key]}:
                continue
            del state[key]
            clash = sorted(set(produced) & set(state))
            if clash:
                raise NotConvertible(f"{key}: diffusers would put two tensors under {clash[0]}")
            state.update(produced)
    out: dict[str, Target] = {}
    for name, pieces in state.items():
        shapes = [decoded_shape(p) for p in pieces]
        if len({s[1:] for s in shapes}) != 1:  # the halves of one swapped tensor: never, unless the file is odd
            raise NotConvertible(f"{name}: its parts have different shapes")
        shape = shapes[0] if len(shapes) == 1 else (sum(s[0] for s in shapes), *shapes[0][1:])
        out[name] = Target(name, shape, tuple(pieces))
    return out


def structure(targets: Mapping[str, Target]) -> dict[str, tuple[int, ...]]:
    return {name: t.shape for name, t in targets.items()}


def structure_diff(want: Mapping[str, tuple[int, ...]], got: Mapping[str, tuple[int, ...]]) -> str:
    """How ``got`` (name -> shape) differs from ``want`` in plain words, or ``""``: the same names and shapes."""
    missing = sorted(set(want) - set(got))
    extra = sorted(set(got) - set(want))
    parts = []
    if missing:
        parts.append(f"{len(missing)} of the transformer's tensors missing (e.g. {missing[0]})")
    if extra:
        parts.append(f"{len(extra)} tensors the transformer does not have (e.g. {extra[0]})")
    if parts:
        return "; ".join(parts)
    shaped = sorted(n for n in want if tuple(want[n]) != tuple(got[n]))
    if shaped:
        n = shaped[0]
        return f"{len(shaped)} tensors of another shape (e.g. {n}: {list(got[n])} instead of {list(want[n])})"
    return ""
