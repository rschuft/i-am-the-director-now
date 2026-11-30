"""Identity hold (post-S13 I5): the adapter contract, the request, the runtime's choice and its record, the API.

Torch-free. The runtime and app run as in test_references_api.py (fake director and renderer); the
reference adapter is a header-checked ``ReferenceAdapterInfo`` (the GPU port itself: test_msr_port.py).
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import i_am_the_director_now.domain.references as refs
from i_am_the_director_now.domain.coordinator import job_seed
from i_am_the_director_now.inference import recipe
from i_am_the_director_now.inference.engine import BadRequest
from i_am_the_director_now.inference.protocol import (
    Conditioning,
    ProtocolError,
    ReferenceAdapterRef,
    ReferenceInput,
    RenderRequest,
    decode_server_message,
    encode,
)
from i_am_the_director_now.inference.worker import check_reference_adapter
from i_am_the_director_now.models.reference_adapter import (
    SLOT_TENSORS,
    UNAVAILABLE_NO_ADAPTER,
    ReferenceAdapterInfo,
    ReferenceAdapterRejected,
    check_adapter,
    find_reference_adapter,
)

from .test_api import BASE, SEED, Rig, _seed
from .test_references_api import RefDirector, _direct, _seed_refs

SHA = "7cf982168d4f77f44b02943fb458f937f90c89335dcf7cf71b2f425e78bab713"
PREFIX = "diffusion_model.reference_slot_embedding."
SHAPES = {"frequencies": (16,), "net.0.weight": (256, 33), "net.0.bias": (256,), "net.2.weight": (128, 256), "net.2.bias": (128,)}
META = {"reference_slot_embedding_enabled": "True", "reference_slot_embedding_dim": "128",
        "reference_slot_embedding_type": "fourier_mlp", "reference_token_order": "prepend",
        "reference_slot_time_offsets": "pic1_based_negative_time"}  # fmt: skip


def _check(shapes=SHAPES, metadata=META, extras=None):  # noqa: ANN001
    names = extras if extras is not None else [PREFIX + k for k in shapes]
    return check_adapter(lora_id="licon-msr-v2", sha256=SHA, ref="overrides/lora/licon-msr-v2/x.safetensors",
                         extras=names, shapes={PREFIX + k: v for k, v in shapes.items()}, metadata=metadata)  # fmt: skip


# --- the adapter contract (header only) -------------------------------------------------------------


def test_a_licon_msr_header_is_usable() -> None:
    info = _check()
    assert info.embedding_dim == 128 and info.frequencies == 16
    assert [name for name, _ in info.embedding_keys] == list(SLOT_TENSORS)
    assert _check(metadata={}).id == "licon-msr-v2"  # metadata defaults are the plugin's
    unprefixed = check_adapter(lora_id="x", sha256=SHA, ref="r", extras=[f"reference_slot_embedding.{k}" for k in SHAPES],
                               shapes={f"reference_slot_embedding.{k}": v for k, v in SHAPES.items()}, metadata={})  # fmt: skip
    assert unprefixed.embedding_keys[0] == ("frequencies", "reference_slot_embedding.frequencies")


@pytest.mark.parametrize(("change", "match"), [
    ({"extras": []}, "not an MSR adapter"),
    ({"extras": [PREFIX + "frequencies"]}, "incomplete"),
    ({"shapes": {**SHAPES, "net.0.weight": (256, 32)}}, "input shape"),
    ({"shapes": {**SHAPES, "net.2.weight": (64, 256), "net.2.bias": (64,)}}, "embeds into 64"),
    ({"metadata": {**META, "reference_slot_time_offsets": "absolute"}}, "reference_slot_time_offsets"),
    ({"metadata": {**META, "reference_downscale_factor": "2"}}, "downscale"),
    ({"metadata": {**META, "reference_slot_embedding_type": "table"}}, "fourier_mlp"),
    ({"metadata": {**META, "reference_slot_embedding_enabled": "false"}}, "disabled"),
])  # fmt: skip
def test_headers_the_port_cannot_reproduce_are_refused(change: dict, match: str) -> None:
    with pytest.raises(ReferenceAdapterRejected, match=match):
        _check(**change)


def _safetensors(path: Path, tensors: dict[str, tuple[int, ...]], metadata: dict[str, str]) -> None:
    header, offset = {"__metadata__": metadata}, 0
    for name, shape in tensors.items():
        n = 2
        for d in shape:
            n *= d
        header[name] = {"dtype": "BF16", "shape": list(shape), "data_offsets": [offset, offset + n]}
        offset += n
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + bytes(offset))


def test_find_reference_adapter_reads_the_slot_lora(tmp_path: Path) -> None:
    assert find_reference_adapter([]) == (None, UNAVAILABLE_NO_ADAPTER)
    path = tmp_path / "msr.safetensors"
    _safetensors(path, {PREFIX + k: v for k, v in SHAPES.items()}, META)
    lora = SimpleNamespace(id="licon-msr-v2", kind="reference-adapter", path=path, sha256=SHA, ref="overrides/lora/x",
                           format=SimpleNamespace(extras=tuple(PREFIX + k for k in SHAPES)))  # fmt: skip
    identity = SimpleNamespace(kind="identity")
    info, note = find_reference_adapter([identity, lora])
    assert info is not None and info.id == "licon-msr-v2" and "loaded" in note
    broken = SimpleNamespace(**{**vars(lora), "format": SimpleNamespace(extras=())})
    info, note = find_reference_adapter([broken])
    assert info is None and note.startswith("Identity hold is unavailable:")


# --- prompt, slots, record, status ---------------------------------------------------------------------


def _img(ref_id: str, role: str, label: str, sha: str = "a" * 64):  # noqa: ANN202
    return SimpleNamespace(ref_id=ref_id, role=role, label=label, sha256=sha)


def test_msr_slots_put_the_background_last_and_fall_back_to_the_starting_image() -> None:
    user = [(SimpleNamespace(path="C:\\m\\bg.png"), _img("upload_1", "background", "Kitchen")),
            (SimpleNamespace(path="C:\\m\\a.png"), _img("upload_2", "subject", "Anna"))]  # fmt: skip
    slots = refs.msr_slots(user, ("C:\\m\\start.png", "b" * 64))
    assert [(s["slot"], s["label"], s["role"], s["source"]) for s in slots] == [
        (1, "Anna", "subject", "user"), (2, "Kitchen", "background", "user")]
    implicit = refs.msr_slots([], ("C:\\m\\uploads\\upload_00aa.png", "b" * 64))
    assert implicit == [{"slot": 1, "source": "implicit", "role": "subject", "label": refs.IMPLICIT_LABEL,
                         "path": "C:\\m\\uploads\\upload_00aa.png", "ref_id": "upload_00aa", "sha256": "b" * 64}]  # fmt: skip
    assert refs.msr_slots([], None) == []


def test_reference_prompt_names_each_slot() -> None:
    user = [{"slot": 1, "source": "user", "role": "subject", "label": "Anna"},
            {"slot": 2, "source": "user", "role": "background", "label": "Kitchen"}]  # fmt: skip
    prompt, prefix = refs.reference_prompt("Anna: a woman. She waves.", user)
    assert prefix == "Image 1: Anna. Image 2: the setting, Kitchen."
    assert prompt == "Image 1: Anna. Image 2: the setting, Kitchen. Anna: a woman. She waves."
    implicit = [{"slot": 1, "source": "implicit", "role": "subject", "label": refs.IMPLICIT_LABEL}]
    assert refs.reference_prompt("One man is visible. He nods.", implicit) == ("Image 1: One man is visible. He nods.", "Image 1:")
    assert refs.reference_prompt("x" * 3995, implicit) == ("x" * 3995, None)  # never over the prompt bound
    assert refs.MAX_PROMPT_CHARS == recipe.MAX_LTX_PROMPT_CHARS


def test_status_lines() -> None:
    assert refs.identity_hold_status(True, False, UNAVAILABLE_NO_ADAPTER).startswith(
        "Identity hold is unavailable: No reference adapter is installed:")
    assert refs.identity_hold_status(True, True, "x").startswith("Identity hold is on")
    assert refs.identity_hold_status(False, True, "x").startswith("Identity hold is off")


# --- the protocol and the worker's check ---------------------------------------------------------------


def _request(tmp_path: Path, **kw):  # noqa: ANN202
    root = str(tmp_path).replace("/", "\\")
    base = dict(job_id="j1", revision=2, model_bundle_id="ltx25-distilled@0123456789ab", prompt="Image 1: a man.",
                seed=1, output_dir=root, anchor_path=root + "\\anchor.png")  # fmt: skip
    base.update(kw)
    return RenderRequest.continuation(**base)


def _refs(root: str, roles=("subject",)) -> tuple[ReferenceInput, ...]:  # noqa: ANN001
    return tuple(ReferenceInput(f"{root}\\r{i}.png", role, f"L{i}", i) for i, role in enumerate(roles, 1))


def test_reference_adapter_key_round_trips_and_is_checked(tmp_path: Path) -> None:
    root = str(tmp_path).replace("/", "\\")
    adapter = ReferenceAdapterRef("licon-msr-v2", SHA)
    req = _request(tmp_path, references=_refs(root, ("subject", "background")), reference_adapter=adapter)
    line = encode(req)
    assert json.loads(line)["reference_adapter"] == {"id": "licon-msr-v2", "sha256": SHA}
    assert decode_server_message(line) == req
    plain = _request(tmp_path, references=_refs(root))
    assert "reference_adapter" not in json.loads(encode(plain))  # absent: the request it always was
    with pytest.raises(ProtocolError, match="needs the references"):
        _request(tmp_path, reference_adapter=adapter)
    with pytest.raises(ProtocolError, match="last slot"):
        _request(tmp_path, references=_refs(root, ("background", "subject")), reference_adapter=adapter)
    with pytest.raises(ProtocolError, match="no scene reference guide"):
        _request(tmp_path, references=_refs(root), reference_adapter=adapter, reference_path=root + "\\ref.png")
    for bad in (("", SHA), ("ok", "XYZ"), ("../x", SHA)):
        with pytest.raises(ProtocolError):
            ReferenceAdapterRef(*bad)
    assert req.conditioning == (Conditioning(root + "\\anchor.png", 0, "replace", 1.0),)


def test_the_worker_refuses_an_adapter_it_does_not_hold(tmp_path: Path) -> None:
    root = str(tmp_path).replace("/", "\\")
    req = _request(tmp_path, references=_refs(root), reference_adapter=ReferenceAdapterRef("licon-msr-v2", SHA))
    check_reference_adapter(req, SimpleNamespace(reference_adapter_id=("licon-msr-v2", SHA)))
    check_reference_adapter(_request(tmp_path), SimpleNamespace())  # no adapter asked: nothing to check
    with pytest.raises(BadRequest, match="loaded none"):
        check_reference_adapter(req, SimpleNamespace())
    with pytest.raises(BadRequest, match="holds other"):
        check_reference_adapter(req, SimpleNamespace(reference_adapter_id=("other", SHA)))


# --- the runtime and the app ----------------------------------------------------------------------------

INFO = ReferenceAdapterInfo(
    id="licon-msr-v2", sha256=SHA, ref="overrides/lora/licon-msr-v2/LTX-2.5-Licon-MSR-V2.safetensors",
    method="Licon MSR (Multiple Subject Reference) for LTX-2.5",
    embedding_keys=tuple((k, PREFIX + k) for k in SLOT_TENSORS), embedding_dim=128, frequencies=16,
)  # fmt: skip


class AdapterRig(Rig):
    def __init__(self, root: Path, adapter: ReferenceAdapterInfo | None = INFO) -> None:
        super().__init__(root)
        self.director = RefDirector()
        self.adapter = adapter
        self.persistent = True

    def factory(self, settings):  # noqa: ANN001, ANN201
        runtime = super().factory(settings)
        runtime.reference_adapter = self.adapter
        if self.adapter is not None:
            runtime.reference_adapter_note = f"Reference adapter {self.adapter.id} (Licon MSR) is loaded."
        return runtime


@pytest.fixture
def arig(tmp_path):  # noqa: ANN001, ANN201
    return AdapterRig(tmp_path)


def _client(rig: Rig):  # noqa: ANN202
    c = TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE)
    return c


def test_identity_hold_is_off_by_default_and_changes_nothing(arig: AdapterRig) -> None:
    with _client(arig) as c:
        assert c.get("/").status_code == 200
        hold = c.get("/api/settings").json()["identity_hold"]
        assert hold["enabled"] is refs.IDENTITY_HOLD_DEFAULT and hold["available"] is True
        assert hold["adapter"]["id"] == "licon-msr-v2" and hold["applies_to"] == "the next segment"
        if refs.IDENTITY_HOLD_DEFAULT:
            assert c.put("/api/settings/identity-hold", json={"enabled": False}).status_code == 200
        record = arig.wait_published(_seed(c, prompt=SEED).json()["revision"])
        second = _direct(arig, c, "pour the wine")
    first, cont = arig.renderer.requests[-2:]
    assert first.reference_adapter is None and cont.reference_adapter is None and cont.reference is not None
    # Post-S13 T1: every recipe also records the tone hold (its own record; tests/unit/test_tone_hold.py).
    assert {k: v for k, v in record.recipe.items() if k not in ("tone_hold", "hold", "length")} == {
        "reference_mode": "none", "identity_hold": False, "adapter_available": True}  # fmt: skip
    assert set(record.recipe["tone_hold"]) >= {"enabled", "action"}
    assert second.recipe["reference_mode"] == "guide" and second.conditioning["reference"]["mode"] == "guide"


def test_identity_hold_sends_the_starting_image_and_replaces_the_guide(arig: AdapterRig) -> None:
    with _client(arig) as c:
        assert c.get("/").status_code == 200
        on = c.put("/api/settings/identity-hold", json={"enabled": True})
        assert on.status_code == 200 and on.json()["identity_hold"]["active"] is True
        state = c.get("/api/state").json()
        assert state["references"]["attached"] is True and state["references"]["status"].startswith("Identity hold is on")
        opening = arig.wait_published(_seed(c, prompt=SEED).json()["revision"])
        cont = _direct(arig, c, "pour the wine")
        stored = arig.runtime.store_record(cont.revision)  # persisted in scenes.recipe_json
        assert stored is not None and stored.recipe == cont.recipe
    first, second = arig.renderer.requests[-2:]
    preview = arig.runtime.snapshot().preview
    for request, record in ((first, opening), (second, cont)):
        assert request.reference_adapter == ReferenceAdapterRef("licon-msr-v2", SHA)
        assert [(r.slot, r.role, r.label) for r in request.references] == [(1, "subject", refs.IMPLICIT_LABEL)]
        assert request.prompt == f"Image 1: {record.resolved_prompt}"  # the slot convention; the record keeps the director's
        assert record.recipe["reference_mode"] == "msr" and record.recipe["adapter"]["id"] == "licon-msr-v2"
        assert record.recipe["slots"] == [{"slot": 1, "source": "implicit", "role": "subject",
                                           "ref_id": Path(preview.path).stem, "sha256": preview.sha256}]  # fmt: skip
        assert record.recipe["reference_frames"] == 33 and record.recipe["stage_2_sigmas"] is None
    assert second.reference is None and len(second.conditioning) == 1  # the scene reference guide is replaced
    assert cont.conditioning["reference"] == {"mode": "none", "reason": "replaced by the reference adapter (identity hold)"}
    assert cont.recipe["replaced_guide"] is True
    # The seed comes from the director's prompt, so a run with identity hold keeps the job seeds of one without.
    assert first.seed == job_seed(first.job_id, opening.resolved_prompt)
    assert second.seed == job_seed(second.job_id, cont.resolved_prompt)


def test_identity_hold_sends_exactly_the_users_set_in_msr_order(arig: AdapterRig) -> None:
    with _client(arig) as c:
        assert c.get("/").status_code == 200
        assert c.put("/api/settings/identity-hold", json={"enabled": True}).status_code == 200
        response = _seed_refs(c, [("Kitchen", "background"), ("Anna", "subject")])
        opening = arig.wait_published(response.json()["revision"])
    request = arig.renderer.requests[-1]
    assert [(r.slot, r.role, r.label) for r in request.references] == [(1, "subject", "Anna"), (2, "background", "Kitchen")]
    assert request.prompt.startswith("Image 1: Anna. Image 2: the setting, Kitchen. ")
    assert [s["source"] for s in opening.recipe["slots"]] == ["user", "user"]
    assert opening.references["attached"] is True and opening.references["adapter"] == "licon-msr-v2"
    assert "Kitchen" not in json.dumps(opening.recipe["slots"])  # labels stay in references_json only


def test_without_an_adapter_the_switch_is_refused_with_the_reason(tmp_path: Path) -> None:
    rig = AdapterRig(tmp_path, adapter=None)
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        response = c.put("/api/settings/identity-hold", json={"enabled": True})
        assert response.status_code == 409 and response.json()["detail"] == UNAVAILABLE_NO_ADAPTER
        hold = c.get("/api/settings").json()["identity_hold"]
        assert hold["available"] is False and hold["active"] is False
        assert c.get("/api/references").json()["status"].startswith("Identity hold is unavailable: No reference adapter")
        assert c.put("/api/settings/identity-hold", json={"enabled": "yes"}).status_code == 422


def test_the_preference_survives_a_restart(arig: AdapterRig) -> None:
    with _client(arig) as c:
        assert c.get("/").status_code == 200
        assert c.put("/api/settings/identity-hold", json={"enabled": True}).status_code == 200
    with _client(arig) as c:
        assert c.get("/").status_code == 200
        assert c.get("/api/settings").json()["identity_hold"]["enabled"] is True


# --- I5b: the adapter is fused only into the identity-hold bundle ----------------------------------------

HOLD = "ltx25-distilled@feedfacecafe"


class HoldRig(AdapterRig):
    """The runtime as start_scene_runtime builds it: a plain bundle and an identity-hold bundle."""

    def factory(self, settings):  # noqa: ANN001, ANN201
        from i_am_the_director_now.application.runtime import SceneRuntime
        from i_am_the_director_now.persistence.store import MediaRoots, SqliteSceneStore
        from i_am_the_director_now.steering.prompts import PromptCatalog

        from .test_api import GPU, REPO

        store = SqliteSceneStore.open(settings.state_db_file, MediaRoots.of(self.media))
        prompts = PromptCatalog.open(settings.config_dir, REPO / "config" / "director.system.default.md")
        self.runtime = SceneRuntime(director=self.director, renderer=self.renderer, media=self.media, gpu_bundle_id=GPU,
                                    store=store, prompts=prompts, reference_adapter=INFO,
                                    hold_bundles={False: GPU, True: HOLD},
                                    fixed_length=recipe.SEGMENT_FRAMES)  # fmt: skip
        return self.runtime


def test_switching_identity_hold_switches_the_bundle_between_transactions(tmp_path: Path) -> None:
    from .test_api import GPU

    rig = HoldRig(tmp_path)
    gate = __import__("threading").Event()
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        hold = c.get("/api/settings").json()["identity_hold"]
        assert hold["bundles"] == {"off": GPU, "on": HOLD, "current": GPU} and hold["reload_s"] > 0
        assert "reloads the video model" in hold["reload_note"]
        opening = rig.wait_published(_seed(c, prompt=SEED).json()["revision"])
        # Switch ON while a continuation renders: that render keeps the plain bundle; the next one switches.
        rig.renderer.gates["continuation"] = gate
        revision = c.post("/api/scene", json={"instruction": "pour the wine"}).json()["revision"]
        while not any(r.mode == "continuation" for r in rig.renderer.requests):
            __import__("time").sleep(0.01)
        on = c.put("/api/settings/identity-hold", json={"enabled": True}).json()["identity_hold"]
        assert on["bundles"]["current"] == GPU  # a transaction is active: the switch waits for it
        gate.set()
        during = rig.wait_published(revision)
        assert c.get("/api/settings").json()["identity_hold"]["bundles"]["current"] == HOLD
        held = _direct(rig, c, "she smiles")
        assert c.put("/api/settings/identity-hold", json={"enabled": False}).status_code == 200
        plain = _direct(rig, c, "she nods")
        assert c.put("/api/settings/identity-hold", json={"enabled": True}).status_code == 200
        again = _direct(rig, c, "she waves")
    r = {req.revision: req for req in rig.renderer.requests}
    assert [r[x.revision].model_bundle_id for x in (opening, during, held, plain, again)] == [GPU, GPU, HOLD, GPU, HOLD]
    assert r[during.revision].reference_adapter is None and r[during.revision].reference is not None
    assert during.recipe["reference_mode"] == "guide"
    for x in (held, again):
        assert r[x.revision].reference_adapter == ReferenceAdapterRef("licon-msr-v2", SHA)
        assert x.recipe["reference_mode"] == "msr" and x.gpu_bundle_id == HOLD
    assert r[plain.revision].reference_adapter is None and plain.recipe["reference_mode"] == "guide"
    assert plain.gpu_bundle_id == GPU


def test_identity_hold_on_at_launch_starts_with_the_hold_bundle(tmp_path: Path) -> None:
    rig = HoldRig(tmp_path)
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        assert c.put("/api/settings/identity-hold", json={"enabled": True}).status_code == 200
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        assert c.get("/api/settings").json()["identity_hold"]["bundles"]["current"] == HOLD
        rig.wait_published(_seed(c, prompt=SEED).json()["revision"])
    assert rig.renderer.requests[-1].model_bundle_id == HOLD
