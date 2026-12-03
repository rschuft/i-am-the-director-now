"""A hand-placed GGUF in the video transformer's overlay slot (ADR 0035): recognised by its header, checked against the
default transformer exactly, picked like any candidate, shown in plain words, refused with a plain reason elsewhere.
Tiny synthetic files (``tests/unit/test_model_overrides.py``'s clone of verified defaults); no torch."""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path

import pytest

from i_am_the_director_now.models import containment, gguf_checkpoint
from i_am_the_director_now.models import overrides as ov
from i_am_the_director_now.models.formats import GGML_TYPES, read_gguf_header, read_safetensors_header
from i_am_the_director_now.models.resolver import select_bundle
from i_am_the_director_now.models.weight_formats import plain_words, short_words
from tests.unit.test_model_overrides import ROLE, STRUCTURES, Site, _report, write_gguf, write_model

NUMBER = {name: number for number, (name, _, _) in GGML_TYPES.items()}
# The default transformer's tensors (tests/unit/test_model_overrides.py STRUCTURES) as a GGUF stores them: names without
# the default's prefix, dims innermost first; a Q4_K weight, an F32 weight the default holds as BF16, an F32 as F32.
TENSORS = [("block.0.w", (4, 4), NUMBER["F32"]), ("scale", (4,), NUMBER["F32"]),
           ("block.0.attn1.to_q.weight", (256, 2), NUMBER["Q4_K"])]  # fmt: skip
KV = {"general.architecture": (8, "ltxv"), "config": (8, '{"other": 1}')}  # key/values: never read


def gguf(path: Path, tensors=TENSORS, kv=KV, cut: int = 0) -> Path:
    return write_gguf(path, kv, list(tensors), cut)


@pytest.fixture
def site(tmp_path) -> Site:
    return Site(tmp_path / "clone")


def test_a_gguf_in_the_transformer_slot_is_selected_and_decoded_into_the_defaults_structure(site) -> None:
    default = select_bundle(site.settings, "ltx")
    gguf(site.slot("transformer") / "small.gguf")
    gpu = select_bundle(site.settings, "ltx")
    report = _report(gpu, "transformer")
    assert report.status == "selected" and report.chosen == "small.gguf" and report.format == "gguf Q4_K/F32"
    assert dict(report.formats)["small.gguf"] == "GGUF (Q4_K and F32), expanded at load"
    assert dict(report.short_formats)["small.gguf"] == "GGUF Q4_K" and report.usable[0] == "small.gguf"
    f = next(f for f in gpu.identity if f.role == ROLE["transformer"])
    assert f.source == "override" and f.path.name == "small.gguf" and f.decoded and f.weight_format.gguf
    assert f.metadata_from == site.default("transformer")  # its configuration and version: the default file's
    assert f.identity_entry()[-2:] == ["gguf Q4_K/F32", "decoder 1"]
    assert f.to_json()["metadata"] == ov.METADATA_NOTE == "weights: override (GGUF); configuration and version: default"
    assert f.weight_format.structure() == read_safetensors_header(site.default("transformer")).structure()
    kinds = {name: d.kind for name, d in f.weight_format.decodes.items()}
    assert kinds == {"model.diffusion_model.block.0.w": "cast", "model.diffusion_model.block.0.attn1.to_q.weight": "gguf"}
    assert gpu.bundle_id != default.bundle_id and select_bundle(site.settings, "ltx").bundle_id == gpu.bundle_id
    # Every other file keeps its five-field identity and no borrowed metadata, so their part of the id is as before.
    others = [g for g in gpu.identity if g is not f]
    assert all(g.metadata_from is None and "metadata" not in g.to_json() for g in others)
    assert all(g.identity_entry() == [g.role, g.source, g.ref, g.bytes, g.sha256] for g in others)


def test_a_gguf_with_the_defaults_prefixed_names_is_read_too(site) -> None:
    prefixed = [("model.diffusion_model." + name, dims, kind) for name, dims, kind in TENSORS]
    gguf(site.slot("transformer") / "prefixed.gguf", prefixed)
    assert _report(select_bundle(site.settings, "ltx"), "transformer").status == "selected"


def test_a_gguf_is_picked_like_any_candidate_beside_a_safetensors_file(site) -> None:
    from i_am_the_director_now.models.overrides import SELECTED
    from tests.unit.test_model_overrides import write_safetensors

    gguf(site.slot("transformer") / "b.gguf")
    write_safetensors(site.slot("transformer") / "a.safetensors", STRUCTURES["transformer"])
    unpicked = select_bundle(site.settings, "ltx")
    assert _report(unpicked, "transformer").chosen == "a.safetensors"  # name order, as for any two candidates
    picked = select_bundle(site.settings, "ltx", picks={"transformer": "b.gguf"})
    report = _report(picked, "transformer")
    assert report.status == SELECTED and report.chosen == "b.gguf" and report.picked == "b.gguf"
    assert {"a.safetensors", "b.gguf"} <= set(report.usable)


def test_key_value_metadata_never_builds_or_chooses_anything(tmp_path) -> None:
    default = read_safetensors_header(Site(tmp_path / "clone").default("transformer")).structure()
    one = gguf_checkpoint.detect(read_gguf_header(gguf(tmp_path / "a.gguf")), default)
    two = gguf_checkpoint.detect(read_gguf_header(gguf(tmp_path / "b.gguf", kv={"model_version": (8, "9.9")})), default)
    assert one == two and one.digest() == two.digest()


def _renamed(tensors, old: str, new: str):
    return [(new if name == old else name, dims, kind) for name, dims, kind in tensors]


@pytest.mark.parametrize(
    ("slot", "make", "reason"),
    [
        ("video_vae", lambda d: gguf(d / "vae.gguf"),
         "vae.gguf is a GGUF file; a GGUF is read in the transformer slot only, and the video vae slot takes a "
         "safetensors checkpoint"),
        ("text_encoder", lambda d: write_model(d / "gemma.gguf"), "a GGUF is read in the transformer slot only"),
        ("transformer", lambda d: gguf(d / "cut.gguf", cut=40), "cut.gguf: truncated or partial"),
        ("transformer", lambda d: gguf(d / "renamed.gguf", _renamed(TENSORS, "scale", "blk.scale")),
         "renamed.gguf (GGUF) does not match the transformer of the locked recipe: 1 expected tensor(s) missing "
         "(e.g. model.diffusion_model.scale); 1 unexpected tensor(s) (e.g. model.diffusion_model.blk.scale)"),
        ("transformer", lambda d: gguf(d / "missing.gguf", TENSORS[:2]), "1 expected tensor(s) missing"),
        ("transformer", lambda d: gguf(d / "extra.gguf", [*TENSORS, ("block.1.w", (4, 4), NUMBER["F32"])]),
         "1 unexpected tensor(s) (e.g. model.diffusion_model.block.1.w)"),
        ("transformer", lambda d: gguf(d / "shape.gguf", [("block.0.w", (2, 8), NUMBER["F32"]), *TENSORS[1:]]),
         "1 tensor(s) have another shape, e.g. model.diffusion_model.block.0.w: [8, 2] instead of [4, 4]"),
        ("transformer", lambda d: gguf(d / "iq.gguf", [*TENSORS[:2], ("block.0.attn1.to_q.weight", (256, 2),
                                                                     NUMBER["IQ2_XXS"])]),
         "iq.gguf uses an unsupported weight format: block.0.attn1.to_q.weight is stored as IQ2_XXS, a GGUF type this "
         "app cannot decode"),
        ("transformer", lambda d: gguf(d / "i8.gguf", [*TENSORS[:2], ("block.0.attn1.to_q.weight", (256, 2),
                                                                     NUMBER["I8"])]),
         "is stored as I8, a GGUF type this app cannot decode"),
        ("transformer", lambda d: write_model(d / "gemma.gguf"), "gemma.gguf (GGUF) does not match the transformer"),
    ],  # fmt: skip
)
def test_a_gguf_elsewhere_incomplete_or_not_the_defaults_tensors_is_refused(site, slot, make, reason) -> None:
    default_id = select_bundle(site.settings, "ltx").bundle_id
    make(site.slot(slot))
    gpu = select_bundle(site.settings, "ltx")
    report = _report(gpu, slot)
    assert report.status == "rejected" and reason in report.reason, report.reason
    assert gpu.bundle_id == default_id and gpu.files[ROLE[slot]] == site.default(slot)  # the default is kept


def test_a_gguf_is_refused_when_the_loader_is_not_the_one_it_was_written_for(site, monkeypatch) -> None:
    """A re-pinned ltx-core trips the guard of the header replacement: GGUF is refused, the default still loads."""
    assert gguf_checkpoint.loader_refusal() is None
    default_id = select_bundle(site.settings, "ltx").bundle_id
    gguf(site.slot("transformer") / "small.gguf")
    monkeypatch.setattr(gguf_checkpoint, "LTX_CORE_VERSION", "1.7.0")
    gpu = select_bundle(site.settings, "ltx")
    report = _report(gpu, "transformer")
    assert report.status == "rejected" and gpu.bundle_id == default_id
    assert report.reason == ("small.gguf: a GGUF cannot be read: this app reads GGUF through the video model loader "
                             "ltx-core 1.7.0 as it was pinned, and the installed one (ltx-core 1.6.2) differs")  # fmt: skip


def test_the_words_for_a_gguf_in_settings() -> None:
    assert plain_words("gguf Q2_K/Q4_K/Q6_K/Q8_0/BF16/F32") == ("GGUF (Q2_K, Q4_K, Q6_K, Q8_0, BF16 and F32), expanded "
                                                                 "at load")  # fmt: skip
    assert short_words("gguf Q2_K/Q4_K/Q6_K/Q8_0/BF16/F32") == "GGUF Q2_K to Q8_0"
    assert short_words("gguf Q4_K/F32") == "GGUF Q4_K" and plain_words("gguf Q4_K") == "GGUF (Q4_K), expanded at load"
    assert short_words("gguf BF16/F32") == "GGUF BF16 to F32"  # no block type: the float types


def test_the_settings_option_of_a_gguf_names_it_in_plain_words(site) -> None:
    from i_am_the_director_now.application import models_in_use

    gguf(site.slot("transformer") / "small.gguf")
    report = _report(select_bundle(site.settings, "ltx"), "transformer")
    label = models_in_use.option_label("small.gguf", report.source, dict(report.short_formats)["small.gguf"],
                                       dict(report.sizes)["small.gguf"])  # fmt: skip
    assert label.startswith("small.gguf · ") and " · GGUF Q4_K · " in label


def test_a_gguf_video_transformer_s_family_is_read_from_its_tensor_names(tmp_path) -> None:
    ltx = write_gguf(tmp_path / "ltx.gguf", KV, [("transformer_blocks.0.attn1.to_q.weight", (256, 2), NUMBER["Q4_K"]),
                                                 ("adaln_single.linear.weight", (4, 4), NUMBER["F32"])])  # fmt: skip
    wan = write_gguf(tmp_path / "wan.gguf", KV, [("blocks.0.self_attn.q.weight", (256, 2), NUMBER["Q4_K"])])
    assert containment.video_family_of(ltx) == "ltx" and containment.video_family_of(wan) == "wan"
    os.truncate(wan, 10)
    assert containment.video_family_of(wan) is None


def test_identity_and_bundle_of_files_read_as_stored_are_unchanged() -> None:
    f = ov.FileIdentity("r", "default", "downloaded/ltx/r", Path("r.safetensors"), 1, "0" * 64)
    assert f.to_json() == {"role": "r", "source": "default", "ref": "downloaded/ltx/r", "bytes": 1, "sha256": "0" * 64,
                           "format": "native"}  # fmt: skip
    assert dataclasses.replace(f, metadata_from=None).identity_entry() == ["r", "default", "downloaded/ltx/r", 1, "0" * 64]


def test_bundles_without_a_gguf_keep_the_ids_the_build_before_gguf_gave_them(site) -> None:
    """The worker's requests name the bundle id; with no GGUF picked it is the id f65478a computed for the same files
    (the default alone, then a safetensors transformer in the overlay), so those requests are byte for byte as before."""
    from tests.unit.test_model_overrides import write_safetensors

    assert select_bundle(site.settings, "ltx").bundle_id == "ltx25-distilled@ebc518f234b6"
    write_safetensors(site.slot("transformer") / "a.safetensors", STRUCTURES["transformer"])
    assert select_bundle(site.settings, "ltx").bundle_id == "ltx25-distilled@122fdccd23f8"
