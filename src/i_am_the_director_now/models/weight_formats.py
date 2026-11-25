"""Weight formats an LTX override may use, detected from the safetensors header (stdlib only).

Every supported format decodes, tensor by tensor, to the default component's names, shapes and
dtypes; the locked recipe (fp8-cast of the transformer, disk streaming of the Gemma encoder,
retention) then applies unchanged. This module decides, from the header and the tiny
``comfy_quant`` blobs, what each stored tensor decodes to; ``inference.weight_decode`` runs it
inside the pinned ltx-core loader. A fixed table, one decoder per format:

==============================  ===============================================================
Descriptor                      Stored form -> default tensor (float32 math, then the default dtype)
==============================  ===============================================================
``native <dtypes>``             the default's dtypes: nothing is decoded (today's load path)
``<F16|F32|F64> cast to <D>``   another float dtype: ``w.to(D)``
``plain F8_E4M3|F8_E5M2``       an unscaled FP8 tensor: ``w.to(D)``
``prequant scaled fp8``         ``X.weight`` + scalar ``X.weight_scale`` (+ ``X.bias_scale``,
                                ``X.input_scale``): ltx-core's own prequant convention,
                                ``quantization/fp8_cast.py`` ``_fold_unit_scale``:
                                ``(w.float() * s.float())``; ``input_scale`` is dropped
                                (``_drop_activation_scale``)
``comfy float8_e4m3fn|e5m2``    ``comfy_quant`` ``{"format": "float8_e4m3fn"}`` + scalar
                                ``weight_scale``: comfy-kitchen ``dequantize_per_tensor_fp8``
                                ``w * s``; ``input_scale`` (an activation scale) is dropped
``comfy scaled_fp8``            ComfyUI's legacy marker tensor ``scaled_fp8`` + per-layer scalar
                                ``scale_weight`` (``scale_input`` dropped): comfy/utils.py
                                ``convert_old_quants`` turns it into ``float8_e4m3fn`` layers
``comfy int8_tensorwise ...``   ``comfy_quant`` INT8 (optionally ConvRot g256): :mod:`.comfy_int8`
``comfy asym_w4a8_int8 ...``    ``comfy_quant`` 4-bit codes + ``weight_codebook`` / ``weight_s_rel``
                                / ``weight_s_channel`` (g16, ConvRot g256): :mod:`.comfy_int8`
==============================  ===============================================================

Sources: ComfyUI comfy/ops.py and comfy/utils.py @ 491bf3b928db565328292f83268d00af57867786 and
@ 1f13e29b267f051b84e5c5476ee7a65badb28288 (``asym_w4a8_int8``, ``_quantization_metadata``),
comfy-kitchen @ a0fd1b8497867730f791aff998fb6f2520b3e45b (``tensor/fp8.py``
``TensorCoreFP8Layout.dequantize``, ``backends/eager/quantization.py``) and
@ 6022b48b7e39fdd31f0124de268a8267af46d4e0 (``backends/eager/w4a8_int8.py``), ltx-core 1.6.2
``quantization/fp8_cast.py:298-324``.

ComfyUI's ``_quantization_metadata`` header (``{"format_version": "1.0", "layers": {L: config}}``)
becomes ``L.comfy_quant`` on load, replacing any stored one (comfy/utils.py ``convert_old_quants``).
It is read only when every layer it names also stores a ``comfy_quant`` blob with the same config
(they may differ only in the writer's ``orig_dtype`` / ``per_row``, which no ComfyUI loader reads),
so either reading gives the same plan. Anything else (another ``comfy_quant`` format, a header
config that disagrees with or lacks its blob, per-row FP8 scales, integer tensors without a layer
config, GGUF) is refused with the format named.

Decoding happens where a value operation of the loader can find the companions of a weight by
name: ``X.weight`` with ``X.weight_scale`` / ``X.comfy_quant`` / ``X.input_scale`` /
``X.scale_weight`` / ``X.scale_input`` / ``X.weight_s_rel`` / ``X.weight_s_channel`` /
``X.weight_codebook``, ``X.bias`` with ``X.bias_scale`` (:data:`AUXILIARY`).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from i_am_the_director_now.models import comfy_int8
from i_am_the_director_now.models.formats import SafeTensor, SafetensorsHeader, read_safetensors_header

DECODER_VERSION = "1"
NATIVE = "native"
CAST, SCALED, INT8, W4A8 = "cast", "scaled", "int8", "w4a8"
FLOAT_DTYPES = ("BF16", "F16", "F32", "F64")
FP8_DTYPES = ("F8_E4M3", "F8_E5M2")
COMFY_FP8 = {"float8_e4m3fn": "F8_E4M3", "float8_e5m2": "F8_E5M2"}  # comfy/quant_ops.py QUANT_ALGOS storage_t
LEGACY_MARKER = "scaled_fp8"
# Primary suffix -> the companion suffixes a decode of that primary may read (replacing the suffix).
AUXILIARY: dict[str, tuple[str, ...]] = {
    ".weight": (".weight_scale", ".comfy_quant", ".input_scale", ".scale_weight", ".scale_input",
                ".weight_s_rel", ".weight_s_channel", ".weight_codebook"),  # fmt: skip
    ".bias": (".bias_scale",),
}
_MAX_BLOB = 4096
_COMFY_FP8_KEYS = {"format", "full_precision_matrix_mult"}
_W4A8_COMPANIONS = (".weight_s_rel", ".weight_s_channel", ".weight_codebook")
_QUANT_METADATA = "_quantization_metadata"
_QUANT_METADATA_VERSION = "1.0"


class UnsupportedFormat(ValueError):
    """The file's weight format is not one this decoder table reads; the message names it."""


@dataclass(frozen=True)
class TensorDecode:
    """How one default tensor is produced from stored tensors of the same file."""

    name: str  # the default tensor's name; also the stored primary tensor
    kind: str  # CAST | SCALED | INT8 | W4A8
    stored_dtype: str
    dtype: str  # the default's dtype
    shape: tuple[int, ...]  # the decoded (default) shape
    scale: str | None = None  # SCALED / INT8: the scale tensor; W4A8: the s_rel group scales
    int8: comfy_int8.QuantSpec | None = None
    channel_scale: str | None = None  # W4A8: s_channel
    codebook: str | None = None  # W4A8: the codebook, if stored

    def key(self) -> tuple:
        spec = self.int8.describe() if self.int8 else ""
        base = (self.name, self.kind, self.stored_dtype, self.dtype, list(self.shape), self.scale or "", spec)
        return (*base, self.channel_scale or "", self.codebook or "") if self.kind == W4A8 else base


@dataclass(frozen=True)
class WeightFormat:
    """One file's format: its descriptor, what is decoded, and which stored tensors only serve decoding."""

    descriptor: str
    decodes: Mapping[str, TensorDecode] = field(default_factory=dict)
    auxiliary: frozenset[str] = frozenset()  # scales, configs, activation scales, markers
    stored: Mapping[str, tuple[str, tuple[int, ...]]] = field(default_factory=dict)

    @property
    def native(self) -> bool:
        return not self.decodes and not self.auxiliary

    def structure(self) -> dict[str, tuple[str, tuple[int, ...]]]:
        """Name -> (dtype, shape) this file loads as, after decoding (compare with the default)."""
        out = {}
        for name, (dtype, shape) in self.stored.items():
            if name in self.auxiliary:
                continue
            decode = self.decodes.get(name)
            out[name] = (decode.dtype, decode.shape) if decode else (dtype, shape)
        return out

    @property
    def markers(self) -> frozenset[str]:
        """Auxiliary tensors that belong to no decoded tensor (ComfyUI's legacy ``scaled_fp8`` marker)."""
        return frozenset(n for n in self.auxiliary if n == LEGACY_MARKER or n.endswith("." + LEGACY_MARKER))

    def digest(self) -> str:
        """A stable hash of the decode plan (it names the loader stage that runs it)."""
        plan = {"descriptor": self.descriptor, "decoder": DECODER_VERSION,
                "decodes": sorted(d.key() for d in self.decodes.values()), "auxiliary": sorted(self.auxiliary)}  # fmt: skip
        return hashlib.sha256(json.dumps(plan, sort_keys=True).encode("utf-8")).hexdigest()[:12]


def primary_suffix(name: str) -> str:
    """The suffix a decode operation for ``name`` matches: ``.weight``, ``.bias`` or the last name part."""
    for suffix in AUXILIARY:
        if name.endswith(suffix):
            return suffix
    return "." + name.rsplit(".", 1)[1] if "." in name else name


def _companion(owner: str, suffix: str) -> str:
    """The companion name the loader derives for ``owner`` (``str.replace`` of its primary suffix)."""
    return owner.replace(primary_suffix(owner), suffix)


def _scalar(shape: tuple[int, ...]) -> bool:
    return shape in ((), (1,))


def detect(
    header: SafetensorsHeader,
    default: Mapping[str, tuple[str, tuple[int, ...]]],
    read_blob: Callable[[str], bytes],
) -> WeightFormat:
    """The weight format of a file with ``header`` against the default structure ``default``.

    ``read_blob(name)`` returns the bytes of a small ``comfy_quant`` tensor. Raises
    :class:`UnsupportedFormat` for a format outside the table. Whether the decoded structure
    equals the default is the caller's check (:meth:`WeightFormat.structure`).
    """
    tensors = header.tensors
    extra = {n for n in tensors if n not in default}  # only these can be companions or markers
    header_configs = _header_layer_configs(header)
    decodes: dict[str, TensorDecode] = {}
    auxiliary: set[str] = set()
    parts: set[str] = set()

    def default_float(name: str, what: str) -> str:
        if name not in default:
            raise UnsupportedFormat(f"{what} {name} is not a tensor of the default component")
        dtype = default[name][0]
        if dtype not in FLOAT_DTYPES:
            raise UnsupportedFormat(f"{what} {name} decodes to the default's {dtype}, which is not a float dtype")
        return dtype

    def scaled(weight: str, scale: str, kind_dtypes: tuple[str, ...], part: str, *, ndim0: bool = False) -> None:
        w, s = tensors[weight], tensors[scale]
        if w.dtype not in kind_dtypes:
            raise UnsupportedFormat(f"{weight}: a {part} tensor is stored as {'/'.join(kind_dtypes)}, not {w.dtype}")
        if s.dtype not in FLOAT_DTYPES or (s.shape != () if ndim0 else not _scalar(s.shape)):
            raise UnsupportedFormat(f"{scale}: {part} needs one float scale per tensor, not {s.dtype}{list(s.shape)}")
        decodes[weight] = TensorDecode(weight, SCALED, w.dtype, default_float(weight, part), w.shape, scale=scale)
        auxiliary.add(scale)
        parts.add(part)

    configs = sorted(n for n in extra if n.endswith(".comfy_quant"))
    markers = sorted(n for n in extra if n == LEGACY_MARKER or n.endswith("." + LEGACY_MARKER))
    if configs and markers:
        raise UnsupportedFormat("the file mixes ComfyUI comfy_quant layers with the legacy scaled_fp8 marker")
    missing = sorted(f"{layer}.comfy_quant" for layer in header_configs if f"{layer}.comfy_quant" not in tensors)
    if missing:
        raise UnsupportedFormat(
            f"{_QUANT_METADATA} configures {len(missing)} layer(s) without a stored comfy_quant blob, e.g. {missing[0]}"
        )
    for config in configs:
        stem = config.removesuffix(".comfy_quant")
        info = tensors[config]
        if info.dtype != "U8" or len(info.shape) != 1 or info.end - info.start > _MAX_BLOB:
            raise UnsupportedFormat(f"{config} is not a comfy_quant config blob (U8 [n], at most {_MAX_BLOB} bytes)")
        weight, scale = stem + ".weight", stem + ".weight_scale"
        try:
            conf = comfy_int8.decode_config(read_blob(config), layer=stem)
            if stem in header_configs:  # ComfyUI reads the header's config; the blob must say the same
                head = header_configs[stem]
                differ = sorted(k for k in set(head) & set(conf) if head[k] != conf[k])
                differ += sorted((set(head) ^ set(conf)) - comfy_int8.WRITER_ONLY_KEYS)
                if differ:
                    raise UnsupportedFormat(
                        f"{stem}: the {_QUANT_METADATA} config disagrees with the stored comfy_quant blob on {', '.join(differ)}"
                    )
                conf = {**conf, **head}
            fmt = conf.get("format")
            if fmt == comfy_int8.FORMAT_ASYM_W4A8:
                auxiliary.add(config)
                _w4a8(stem, comfy_int8.w4a8_spec(conf, layer=stem), tensors, extra, default_float, decodes, auxiliary)
                parts.add(f"comfy {decodes[weight].int8.describe()}")
                continue
            if weight not in tensors or scale not in extra:
                raise UnsupportedFormat(f"{stem}: comfy_quant without {stem}.weight and {stem}.weight_scale")
            if fmt == comfy_int8.FORMAT_INT8_TENSORWISE:
                spec = comfy_int8.int8_spec(conf, layer=stem)
            elif fmt in COMFY_FP8:
                unknown = sorted(set(conf) - _COMFY_FP8_KEYS)
                if unknown:
                    raise UnsupportedFormat(f"{stem}: comfy_quant has unsupported key(s) {', '.join(unknown)}")
                spec = None
            else:
                raise UnsupportedFormat(
                    f"{stem}: ComfyUI quantization format {fmt!r} is not supported (supported: "
                    f"{comfy_int8.FORMAT_INT8_TENSORWISE}, {comfy_int8.FORMAT_ASYM_W4A8}, {', '.join(COMFY_FP8)})"
                )
        except comfy_int8.ComfyQuantRefused as exc:
            raise UnsupportedFormat(str(exc)) from None
        auxiliary.add(config)
        if spec is None:
            scaled(weight, scale, (COMFY_FP8[fmt],), f"comfy {fmt}")
        else:
            w, s = tensors[weight], tensors[scale]
            if w.dtype != "I8" or len(w.shape) != 2:
                raise UnsupportedFormat(f"{weight}: an int8_tensorwise weight is I8 [out, in], not {w.dtype}{list(w.shape)}")
            if s.dtype not in FLOAT_DTYPES or not (_scalar(s.shape) or s.shape == (w.shape[0], 1)):
                raise UnsupportedFormat(f"{scale}: expected a float [{w.shape[0]}, 1] or scalar scale, not {s.dtype}{list(s.shape)}")
            if spec.per_row is not None and spec.per_row != (s.shape == (w.shape[0], 1)):
                raise UnsupportedFormat(f"{stem}: comfy_quant per_row is {spec.per_row}, but its scale is {list(s.shape)}")
            if spec.convrot and w.shape[1] % comfy_int8.CONVROT_GROUP_SIZE:
                raise UnsupportedFormat(
                    f"{weight}: {w.shape[1]} input features are not a multiple of the ConvRot group size "
                    f"{comfy_int8.CONVROT_GROUP_SIZE}"
                )
            target = default_float(weight, "comfy int8")
            decodes[weight] = TensorDecode(weight, INT8, "I8", target, w.shape, scale=scale, int8=spec)
            auxiliary.add(scale)
            parts.add(f"comfy {spec.describe()}")
    if markers:
        auxiliary.update(markers)
        parts.add("comfy scaled_fp8")
        for scale in sorted(n for n in extra if n.endswith(".scale_weight")):
            weight = scale.removesuffix(".scale_weight") + ".weight"
            if weight not in tensors:
                raise UnsupportedFormat(f"{scale} has no {weight}")
            # convert_old_quants marks every scale_weight layer float8_e4m3fn (comfy/utils.py).
            scaled(weight, scale, ("F8_E4M3",), "comfy scaled_fp8")
    # ltx-core's prequant convention: any remaining X.weight_scale / X.bias_scale folds into its parent.
    for scale in sorted(n for n in extra if n.endswith((".weight_scale", ".bias_scale")) and n not in auxiliary):
        parent = scale.removesuffix("_scale")
        if parent not in tensors:
            raise UnsupportedFormat(f"{scale} has no {parent}")
        scaled(parent, scale, (*FP8_DTYPES, *FLOAT_DTYPES), "prequant scaled fp8", ndim0=True)
    for name in sorted(n for n in extra if n.endswith((".input_scale", ".scale_input"))):
        weight = name.rsplit(".", 1)[0] + ".weight"
        if weight not in decodes or decodes[weight].kind != SCALED:
            raise UnsupportedFormat(f"activation scale {name} without a scaled FP8 weight {weight}")
        auxiliary.add(name)  # activations stay BF16 (ltx-core _drop_activation_scale; ComfyUI input_scale)
    stray = sorted(
        n for n in extra if n.endswith((".comfy_quant", "_scale", ".scale_weight", *_W4A8_COMPANIONS)) and n not in auxiliary
    )
    if stray:
        raise UnsupportedFormat(f"{len(stray)} scale/config tensor(s) of no supported format, e.g. {stray[0]}")
    for name, info in tensors.items():
        if name in auxiliary or name in decodes or name not in default:
            continue
        want = default[name][0]
        if info.dtype == want:
            continue
        if info.dtype in FP8_DTYPES and want in FLOAT_DTYPES:
            decodes[name] = TensorDecode(name, CAST, info.dtype, want, info.shape)
            parts.add(f"plain {info.dtype}")
        elif info.dtype in FLOAT_DTYPES and want in FLOAT_DTYPES:
            decodes[name] = TensorDecode(name, CAST, info.dtype, want, info.shape)
            parts.add(f"{info.dtype} cast to {want}")
        else:  # no decoder: the caller's structure check names the dtypes
            parts.add(f"{info.dtype} without a decoder")
    owners = {}
    for weight, decode in decodes.items():
        for suffix in AUXILIARY.get(primary_suffix(weight), ()):
            owners[_companion(weight, suffix)] = weight
        for scale in (decode.scale, decode.channel_scale, decode.codebook):
            if scale is not None and _companion(weight, _scale_suffix(scale)) != scale:
                raise UnsupportedFormat(f"{weight}: its scale {scale} cannot be found by name at load time")
    for name in auxiliary:
        if name not in markers and name not in owners:
            raise UnsupportedFormat(f"{name} cannot be read together with its tensor at load time")
    taken = sorted(n for n in owners if n in tensors and n not in auxiliary)
    if taken:
        raise UnsupportedFormat(f"{taken[0]} would be read as a companion of {owners[taken[0]]} at load time")
    suffixes = {primary_suffix(n) for n in decodes}
    clash = sorted(n for n in auxiliary if n not in markers and n.endswith(tuple(suffixes)))
    if clash:
        raise UnsupportedFormat(f"{clash[0]} has the name form of a decoded tensor")
    descriptor = " + ".join(sorted(parts)) if parts else f"{NATIVE} {'/'.join(sorted({t.dtype for t in tensors.values()}))}"
    stored = {n: (t.dtype, t.shape) for n, t in tensors.items()}
    return WeightFormat(descriptor, decodes, frozenset(auxiliary), stored)


def _header_layer_configs(header: SafetensorsHeader) -> dict[str, dict]:
    """ComfyUI's ``_quantization_metadata`` layer configs (layer -> config), ``{}`` without one."""
    raw = header.metadata.get(_QUANT_METADATA)
    if raw is None:
        return {}
    try:
        data = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        raise UnsupportedFormat(f"ComfyUI {_QUANT_METADATA} is not JSON") from None
    if not isinstance(data, dict) or not isinstance(data.get("layers"), dict) or set(data) - {"format_version", "layers"}:
        raise UnsupportedFormat(f"ComfyUI {_QUANT_METADATA} is not {{\"format_version\", \"layers\"}}")
    if data.get("format_version", _QUANT_METADATA_VERSION) != _QUANT_METADATA_VERSION:
        raise UnsupportedFormat(f"ComfyUI {_QUANT_METADATA} format_version {data['format_version']!r} is not supported")
    layers = data["layers"]
    bad = sorted(k for k, v in layers.items() if not isinstance(v, dict))
    if bad:
        raise UnsupportedFormat(f"ComfyUI {_QUANT_METADATA} layer {bad[0]} is not a JSON object")
    return layers


def _w4a8(
    stem: str,
    spec: comfy_int8.QuantSpec,
    tensors: Mapping[str, SafeTensor],
    extra: set[str],
    default_float: Callable[[str, str], str],
    decodes: dict[str, TensorDecode],
    auxiliary: set[str],
) -> None:
    """Plan one ``asym_w4a8_int8`` layer (stored tensors checked against comfy-kitchen's operand rules)."""
    weight = stem + ".weight"
    s_rel, channel, codebook = (stem + suffix for suffix in _W4A8_COMPANIONS)
    for name in (stem + ".weight_scale", stem + ".input_scale"):
        if name in tensors:
            raise UnsupportedFormat(f"{stem}: an {spec.format} layer has no {name.rsplit('.', 1)[1]}, but {name} is stored")
    if weight not in tensors or s_rel not in extra or channel not in extra:
        raise UnsupportedFormat(f"{stem}: {spec.format} needs {weight}, {s_rel} and {channel}")
    w, r, c = tensors[weight], tensors[s_rel], tensors[channel]
    if w.dtype != "I8" or len(w.shape) != 2:
        raise UnsupportedFormat(f"{weight}: {spec.format} codes are I8 [out, in/2], not {w.dtype}{list(w.shape)}")
    n, k = w.shape[0], w.shape[1] * 2
    group = spec.scale_group or comfy_int8.W4A8_GROUP_SIZE
    if r.dtype not in ("F8_E4M3", "F32") or r.shape != (n, k // group) or k % group:
        raise UnsupportedFormat(f"{s_rel}: expected F8_E4M3 or F32 [{n}, {k // group}], not {r.dtype}{list(r.shape)}")
    if c.dtype != "F32" or c.shape != (n,):
        raise UnsupportedFormat(f"{channel}: expected F32 [{n}], not {c.dtype}{list(c.shape)}")
    if k % (spec.group_size or comfy_int8.CONVROT_GROUP_SIZE):
        raise UnsupportedFormat(f"{weight}: {k} input features are not a multiple of the ConvRot group size {spec.group_size}")
    target = default_float(weight, f"comfy {spec.format}")
    used = {s_rel, channel}
    if codebook in tensors:
        b = tensors[codebook]
        if b.dtype != "F32" or b.shape != (comfy_int8.W4A8_LEVELS,):
            raise UnsupportedFormat(f"{codebook}: a 4-bit codebook is F32 [{comfy_int8.W4A8_LEVELS}], not {b.dtype}{list(b.shape)}")
        used.add(codebook)
    decodes[weight] = TensorDecode(
        weight, W4A8, "I8", target, (n, k), scale=s_rel, int8=spec, channel_scale=channel,
        codebook=codebook if codebook in used else None,
    )  # fmt: skip
    auxiliary.update(used)


def _scale_suffix(scale: str) -> str:
    for suffixes in AUXILIARY.values():
        for suffix in suffixes:
            if scale.endswith(suffix):
                return suffix
    return ""


def detect_file(
    path: Path, default: Mapping[str, tuple[str, tuple[int, ...]]], header: SafetensorsHeader | None = None
) -> WeightFormat:
    """:func:`detect` for a file on disk (header plus the small ``comfy_quant`` blobs)."""
    header = header if header is not None else read_safetensors_header(path)
    base = 8 + header.header_bytes
    with open(path, "rb") as handle:

        def read_blob(name: str) -> bytes:
            info = header.tensors[name]
            handle.seek(base + info.start)
            return handle.read(info.end - info.start)

        return detect(header, default, read_blob)
