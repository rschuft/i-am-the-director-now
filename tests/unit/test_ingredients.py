"""Identity hold through IC-LoRA Ingredients (post-S13 I7): the reference sheet, the two-part prompt, the LoRA
contract, the request key, the worker's checks, the runtime's mechanism choice and its record.

Torch-free. The runtime and app run as in test_identity_hold.py (fake director and renderer, real normalized
uploads); the GPU side (upstream's reference path): test_ingredients_port.py.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

import i_am_the_director_now.domain.references as refs
from i_am_the_director_now.inference import recipe
from i_am_the_director_now.inference.engine import BadRequest
from i_am_the_director_now.inference.protocol import (
    ProtocolError,
    ReferenceAdapterRef,
    ReferenceSheetRef,
    decode_server_message,
    encode,
)
from i_am_the_director_now.inference.worker import check_reference_adapter, check_request_paths
from i_am_the_director_now.media import reference_sheet as rs
from i_am_the_director_now.models.reference_sheet import (
    UNAVAILABLE_NO_SHEET_LORA,
    ReferenceSheetInfo,
    ReferenceSheetRejected,
    check_sheet_lora,
    find_reference_sheet,
)

from .test_api import BASE, GPU, SEED, _seed
from .test_identity_hold import INFO, SHA, AdapterRig, _client, _request, _safetensors
from .test_references_api import _direct, _seed_refs

SHEET_SHA = "ff873a5beada3c579a8137c7c53343916f78bcc9a529ba910143073fe8715e95"
SHEET = ReferenceSheetInfo(id="ic-lora-ingredients", sha256=SHEET_SHA,
                           ref="overrides/lora/ic-lora-ingredients/ltx-2.5-22b-ic-lora-ingredients-0.9.safetensors",
                           method="LTX-2.5 IC-LoRA Ingredients (reference sheet)", strength=1.0)  # fmt: skip
HOLD_MSR = "ltx25-distilled@feedfacecafe"
HOLD_SHEET = "ltx25-distilled@5ee7c0ffee00"


# --- the sheet ----------------------------------------------------------------------------------------


def _png(path: Path, size: tuple[int, int], color: tuple[int, int, int]) -> str:
    image = Image.new("RGB", size, color)
    for x in range(0, size[0], 7):  # some structure, so a wrong crop or resize changes the bytes
        image.putpixel((x, (x * 3) % size[1]), (255 - color[0], 30, 200))
    image.save(path)
    return str(path)


def _source(path: str, slot: int = 1, role: str = "subject", source: str = "user", label: str = "Anna") -> rs.SheetSource:
    return rs.SheetSource(slot, role, source, label, path, hashlib.sha256(Path(path).read_bytes()).hexdigest())


def test_face_crop_is_a_centred_top_square() -> None:
    assert rs.face_crop_box(768, 448) == (249, 0, 518, 269)  # side round(0.6 x 448) = 269, left (768 - 269) // 2
    assert rs.face_crop_box(426, 640) == (21, 0, 405, 384)  # side 0.6 x 640 = 384 (within the width)
    assert rs.face_crop_box(300, 1000) == (0, 0, 300, 300)  # never wider than the image


def test_layout_keeps_reading_order_inside_the_canvas_without_overlap() -> None:
    for aspects in ([1.0, 768 / 448], [1.0, 1.5, 1.0, 0.7, 1.7], [1.0] * 9):
        boxes = rs.layout(aspects, 768, 448)
        assert len(boxes) == len(aspects)
        for (l1, t1, w1, h1), aspect in zip(boxes, aspects):
            assert 0 <= l1 and 0 <= t1 and l1 + w1 <= 768 and t1 + h1 <= 448
            assert abs(w1 / h1 - aspect) < 0.05
        for i, a in enumerate(boxes):
            for b in boxes[i + 1 :]:
                assert a[0] + a[2] <= b[0] or b[0] + b[2] <= a[0] or a[1] + a[3] <= b[1] or b[1] + b[3] <= a[1]
        order = sorted(range(len(boxes)), key=lambda i: (boxes[i][1] // 10, boxes[i][0]))
        assert order == list(range(len(boxes)))  # left to right, top to bottom
    assert rs.layout([1.0, 768 / 448], 768, 448) == [(9, 88, 273, 273), (291, 88, 468, 273)]  # one row wins


def test_the_sheet_is_deterministic_black_and_cached_by_content(tmp_path: Path) -> None:
    start = _png(tmp_path / "start.png", (768, 448), (120, 90, 60))
    sources = [_source(start, source="implicit", label=refs.IMPLICIT_LABEL)]
    image, panels = rs.compose(sources, 768, 448)
    again, _ = rs.compose(sources, 768, 448)
    assert rs.png_bytes(image) == rs.png_bytes(again)
    assert [(p.slot, p.kind) for p in panels] == [(1, "face"), (1, "full")]
    inside = {(x, y) for p in panels for x in range(p.box[0], p.box[0] + p.box[2]) for y in range(p.box[1], p.box[1] + p.box[3])}
    outside = [image.getpixel((x, y)) for x in range(0, 768, 5) for y in range(0, 448, 5) if (x, y) not in inside]
    assert outside and set(outside) == {(0, 0, 0)}  # black background, nothing written on it

    cache = rs.SheetCache(tmp_path / "sheets", entries=2)
    first = cache.sheet(sources, 768, 448)
    second = cache.sheet(sources, 768, 448)
    assert first.reused is False and second.reused is True and first.sha256 == second.sha256
    assert first.sha256 == hashlib.sha256(first.path.read_bytes()).hexdigest() == hashlib.sha256(rs.png_bytes(image)).hexdigest()
    assert first.path.name == f"{rs.sheet_key(sources, 768, 448)}.png" and second.panels == first.panels
    # The key follows the content: another image, another size or another role is another sheet.
    other = _png(tmp_path / "other.png", (768, 448), (10, 200, 60))
    assert rs.sheet_key([_source(other)], 768, 448) != rs.sheet_key(sources, 768, 448)
    assert rs.sheet_key(sources, 1024, 576) != rs.sheet_key(sources, 768, 448)
    assert cache.sheet(sources, 1024, 576).width == 1024
    cache.sheet([_source(other)], 768, 448)  # a third sheet: the oldest goes (entries=2)
    assert len(list((tmp_path / "sheets").glob("*.png"))) == 2 and not first.path.exists()


def test_subjects_get_a_face_and_a_full_panel_and_the_background_comes_last(tmp_path: Path) -> None:
    a = _source(_png(tmp_path / "a.png", (600, 800), (200, 10, 10)), 1, "subject", "user", "Anna")
    bg = _source(_png(tmp_path / "bg.png", (1200, 700), (10, 10, 200)), 2, "background", "user", "Kitchen")
    b = _source(_png(tmp_path / "b.png", (500, 500), (10, 200, 10)), 3, "subject", "user", "Ben")
    order = rs.panel_order([a, bg, b])
    assert [(s.label, kind) for s, kind in order] == [("Anna", "face"), ("Anna", "full"), ("Ben", "face"),
                                                      ("Ben", "full"), ("Kitchen", "full")]  # fmt: skip
    _, panels = rs.compose([a, bg, b], 768, 448)
    assert [(p.slot, p.kind) for p in panels] == [(1, "face"), (1, "full"), (3, "face"), (3, "full"), (2, "full")]
    assert rs.sheet_description([a, bg, b]) == (
        "Black background, no text. Panel 1: Anna, a close-up of the face. Panel 2: Anna, full view. "
        "Panel 3: Ben, a close-up of the face. Panel 4: Ben, full view. Panel 5: the location, Kitchen.")


def test_a_subject_with_several_views_gets_one_panel_per_view_in_sheet_order(tmp_path: Path) -> None:
    """For the Cast slice: N supplied views per subject (face, three-quarter, profile, full), no crop; a subject with
    one image keeps exactly the single-view sheet (same key and bytes as before views existed)."""
    paths = {k: _png(tmp_path / f"{k}.png", size, color) for k, size, color in (
        ("face", (400, 400), (200, 150, 120)), ("three_quarter", (420, 500), (180, 140, 110)),
        ("profile", (380, 480), (160, 130, 100)), ("full", (300, 700), (90, 90, 140)))}  # fmt: skip
    sha = {k: hashlib.sha256(Path(v).read_bytes()).hexdigest() for k, v in paths.items()}
    given = (rs.SheetView("full", paths["full"], sha["full"]), rs.SheetView("face", paths["face"], sha["face"]),
             rs.SheetView("profile", paths["profile"], sha["profile"]))  # fmt: skip
    anna = rs.SheetSource(1, "subject", "user", "Anna", paths["face"], sha["face"], given)
    image, panels = rs.compose([anna], 768, 448)
    assert [(p.kind, p.supplied) for p in panels] == [("face", True), ("profile", True), ("full", True)]
    for panel, kind in zip(panels, ("face", "profile", "full")):  # each view whole, at its own aspect ratio
        w, h = Image.open(paths[kind]).size
        assert abs(panel.box[2] / panel.box[3] - w / h) < 0.05
    assert rs.sheet_description([anna]) == ("Black background, no text. Panel 1: Anna, a close-up of the face. "
                                            "Panel 2: Anna, profile view. Panel 3: Anna, full view.")  # fmt: skip
    cache = rs.SheetCache(tmp_path / "sheets")
    first, again = cache.sheet([anna], 768, 448), cache.sheet([anna], 768, 448)
    assert again.reused and again.panels == first.panels and first.record()["views"] == "multi"
    assert rs.png_bytes(image) == first.path.read_bytes()
    with_three_quarter = rs.SheetSource(1, "subject", "user", "Anna", paths["face"], sha["face"],
                                        (*given, rs.SheetView("three_quarter", paths["three_quarter"], sha["three_quarter"])))
    assert rs.sheet_key([with_three_quarter], 768, 448) != first.key
    assert [k for _, k in rs.panel_order([with_three_quarter])] == ["face", "three_quarter", "profile", "full"]
    single = rs.SheetSource(1, "subject", "user", "Anna", paths["face"], sha["face"])
    assert rs.sheet_key([single], 768, 448) != first.key and "views" not in cache.sheet([single], 768, 448).record()
    assert rs.SheetSource.from_slot({"slot": 1, "role": "subject", "source": "user", "label": "A", "path": "p",
                                     "sha256": "s", "views": [{"kind": "face", "path": "f", "sha256": "x"}]}).views[0].kind == "face"
    with pytest.raises(ValueError, match="one of"):
        rs.SheetView("back", "p", "s")
    with pytest.raises(ValueError, match="only a subject"):
        rs.SheetSource(2, "background", "user", "Room", "p", "s", (rs.SheetView("full", "p", "s"),))
    with pytest.raises(ValueError, match="at most one view of each kind"):
        rs.SheetSource(1, "subject", "user", "A", "p", "s", (rs.SheetView("face", "p", "s"), rs.SheetView("face", "q", "t")))


def test_single_view_sheets_are_unchanged_by_the_view_support() -> None:
    """The arm I run measured sheets made before views existed: the I7 table sheet's key is still the same."""
    source = rs.SheetSource(1, "subject", "implicit", refs.IMPLICIT_LABEL, "x.png", "b" * 64)
    identity = {"version": rs.SHEET_VERSION, "size": [768, 448], "face_crop": recipe.SHEET_FACE_CROP_FRACTION,
                "panels": [[1, "subject", "b" * 64]]}  # fmt: skip
    expected = hashlib.sha256(json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest()[:32]
    assert rs.sheet_key([source], 768, 448) == expected


def test_the_two_part_prompt(tmp_path: Path) -> None:
    start = _source(_png(tmp_path / "s.png", (768, 448), (1, 2, 3)), source="implicit", label=refs.IMPLICIT_LABEL)
    prompt, prefix = rs.two_part_prompt([start], "One woman is visible. She waves.", 4000)
    assert prefix == ("Reference sheet: Black background, no text. Panel 1: the main character, a close-up of the face. "
                      "Panel 2: the main character, full view.")  # fmt: skip
    assert prompt == f"{prefix} Generated video: One woman is visible. She waves."
    long = "x" * 3900
    short_prompt, short_prefix = rs.two_part_prompt([start], long, 4000)
    assert short_prefix == "Reference sheet: the characters and the setting shown on the sheet."
    assert short_prompt.endswith(f"Generated video: {long}") and len(short_prompt) <= 4000
    assert rs.two_part_prompt([start], "x" * 3990, 4000) is None


# --- the LoRA contract ----------------------------------------------------------------------------------


def test_the_reference_sheet_lora_contract(tmp_path: Path) -> None:
    ok = check_sheet_lora(lora_id="ic", sha256=SHEET_SHA, ref="r", strength=1.0, extras=(),
                          metadata={"reference_downscale_factor": "1", "model_version": "2.5"})  # fmt: skip
    assert ok.id == "ic" and ok.to_json()["mode"] == "ingredients"
    assert check_sheet_lora(lora_id="ic", sha256=SHEET_SHA, ref="r", strength=1.0, extras=(), metadata={}).id == "ic"
    for metadata, match in (({"reference_downscale_factor": "2"}, "reference_downscale_factor 2"),
                            ({"reference_temporal_scale_factor": "4"}, "reference_temporal_scale_factor 4"),
                            ({"reference_downscale_factor": "half"}, "invalid")):  # fmt: skip
        with pytest.raises(ReferenceSheetRejected, match=match):
            check_sheet_lora(lora_id="ic", sha256=SHEET_SHA, ref="r", strength=1.0, extras=(), metadata=metadata)
    with pytest.raises(ReferenceSheetRejected, match="extra tensors"):
        check_sheet_lora(lora_id="ic", sha256=SHEET_SHA, ref="r", strength=1.0, extras=("x",), metadata={})
    assert find_reference_sheet([]) == (None, UNAVAILABLE_NO_SHEET_LORA)
    path = tmp_path / "ic.safetensors"
    _safetensors(path, {"diffusion_model.transformer_blocks.0.attn1.to_q.lora_A.weight": (4, 8)},
                 {"reference_downscale_factor": "1"})  # fmt: skip
    lora = SimpleNamespace(id="ic", kind="reference-sheet", path=path, sha256=SHEET_SHA, ref="r", strength=1.0,
                           format=SimpleNamespace(extras=()))  # fmt: skip
    info, note = find_reference_sheet([SimpleNamespace(kind="identity"), lora])
    assert info is not None and info.id == "ic" and "loaded" in note
    _safetensors(path, {"x.lora_A.weight": (4, 8)}, {"reference_downscale_factor": "2"})
    info, note = find_reference_sheet([lora])
    assert info is None and note.startswith("Identity hold (Ingredients) is unavailable:")


# --- the request key and the worker's checks --------------------------------------------------------------


def test_the_reference_sheet_key_round_trips_and_excludes_the_adapter(tmp_path: Path) -> None:
    root = str(tmp_path).replace("/", "\\")
    sheet = ReferenceSheetRef(root + "\\sheets\\k.png", "a" * 64, "ic-lora-ingredients", SHEET_SHA)
    req = _request(tmp_path, reference_sheet=sheet, reference_path=root + "\\ref.png")  # the guide stays
    line = encode(req)
    assert json.loads(line)["reference_sheet"] == {"path": root + "\\sheets\\k.png", "sha256": "a" * 64,
                                                   "lora": {"id": "ic-lora-ingredients", "sha256": SHEET_SHA}}  # fmt: skip
    assert decode_server_message(line) == req and req.reference is not None
    assert "reference_sheet" not in json.loads(encode(_request(tmp_path)))  # absent: the request it always was
    from i_am_the_director_now.inference.protocol import ReferenceInput

    with pytest.raises(ProtocolError, match="not both"):
        _request(tmp_path, reference_sheet=sheet, references=(ReferenceInput(root + "\\r.png", "subject", "A", 1),),
                 reference_adapter=ReferenceAdapterRef("licon-msr-v2", SHA))  # fmt: skip
    for bad in ((root + "\\k.jpg", "a" * 64, "ic", SHEET_SHA), (root + "\\k.png", "A" * 64, "ic", SHEET_SHA),
                (root + "\\k.png", "a" * 64, "../x", SHEET_SHA), ("k.png", "a" * 64, "ic", SHEET_SHA)):  # fmt: skip
        with pytest.raises(ProtocolError):
            ReferenceSheetRef(*bad)
    data = json.loads(line)
    data["reference_sheet"]["lora"]["extra"] = 1
    with pytest.raises(ProtocolError):
        decode_server_message(json.dumps(data).encode())


def test_the_worker_checks_the_sheet_lora_and_the_sheet_file(tmp_path: Path) -> None:
    root = str(tmp_path).replace("/", "\\")
    (tmp_path / "anchor.png").write_bytes(b"png")
    sheet_path = tmp_path / "k.png"
    req = _request(tmp_path, reference_sheet=ReferenceSheetRef(root + "\\k.png", "a" * 64, "ic", SHEET_SHA))
    check_reference_adapter(req, SimpleNamespace(reference_sheet_lora_id=("ic", SHEET_SHA)))
    with pytest.raises(BadRequest, match="loaded none"):
        check_reference_adapter(req, SimpleNamespace())
    with pytest.raises(BadRequest, match="holds other"):
        check_reference_adapter(req, SimpleNamespace(reference_sheet_lora_id=("other", SHEET_SHA)))
    with pytest.raises(BadRequest, match="reference sheet does not exist"):
        check_request_paths(req, (root,))
    sheet_path.write_bytes(b"png")
    assert check_request_paths(req, (root,)) == tmp_path
    with pytest.raises(BadRequest, match="outside the managed media roots"):
        check_request_paths(req, (root + "\\elsewhere",))


# --- the runtime and the app ------------------------------------------------------------------------------


class BothRig(AdapterRig):
    """The runtime as start_scene_runtime builds it with both identity-hold LoRAs offered."""

    def __init__(self, root: Path, *, sheet: ReferenceSheetInfo | None = SHEET, adapter=INFO) -> None:  # noqa: ANN001
        super().__init__(root, adapter=adapter)
        self.sheet = sheet

    def factory(self, settings):  # noqa: ANN001, ANN201
        from i_am_the_director_now.domain.runtime import SceneRuntime
        from i_am_the_director_now.persistence.store import MediaRoots, SqliteSceneStore
        from i_am_the_director_now.steering.prompts import PromptCatalog

        from .test_api import REPO

        store = SqliteSceneStore.open(settings.state_db_file, MediaRoots.of(self.media))
        prompts = PromptCatalog.open(settings.config_dir, REPO / "config" / "director.system.default.md")
        bundles = {False: GPU}
        if self.adapter is not None:
            bundles["msr"] = HOLD_MSR
        if self.sheet is not None:
            bundles["ingredients"] = HOLD_SHEET
        self.runtime = SceneRuntime(director=self.director, renderer=self.renderer, media=self.media, gpu_bundle_id=GPU,
                                    store=store, prompts=prompts, reference_adapter=self.adapter,
                                    reference_sheet=self.sheet, hold_bundles=bundles)  # fmt: skip
        return self.runtime


def test_both_installed_ingredients_is_preferred_and_the_owner_can_choose(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    """The design path when its measurement makes Ingredients the preferred mechanism (INGREDIENTS_PREFERRED)."""
    monkeypatch.setattr(recipe, "INGREDIENTS_PREFERRED", True)
    rig = BothRig(tmp_path)
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        hold = c.get("/api/settings").json()["identity_hold"]
        assert hold["mechanism"] == "ingredients" and hold["available"] is True and hold["enabled"] is False
        assert [(m["id"], m["available"]) for m in hold["mechanisms"]] == [("ingredients", True), ("msr", True)]
        assert hold["reference_sheet"]["id"] == "ic-lora-ingredients" and hold["adapter"]["id"] == "licon-msr-v2"
        assert hold["bundles"] == {"off": GPU, "on": HOLD_SHEET, "current": GPU}
        on = c.put("/api/settings/identity-hold", json={"enabled": True}).json()["identity_hold"]
        assert on["active"] is True and on["status"].startswith("Identity hold is on: these references (with none")
        opening = rig.wait_published(_seed(c, prompt=SEED).json()["revision"])
        msr = c.put("/api/settings/identity-hold", json={"enabled": True, "mechanism": "msr"}).json()["identity_hold"]
        assert msr["mechanism"] == "msr" and msr["bundles"]["on"] == HOLD_MSR
        # Post-S13 I8: an Ingredients scene keeps its bundle (and Ingredients) until it ends.
        assert msr["applies_to"] == "the next scene" and msr["bundles"]["current"] == HOLD_SHEET
        cont = _direct(rig, c, "pour the wine")
        nxt = rig.wait_published(_seed(c, prompt=SEED).json()["revision"])  # the next scene: MSR
        bad = c.put("/api/settings/identity-hold", json={"enabled": True, "mechanism": "magic"})
        assert bad.status_code == 409 and "one of" in bad.json()["detail"]
    with _client(rig) as c:  # the choice survives a restart
        assert c.get("/").status_code == 200
        assert c.get("/api/settings").json()["identity_hold"]["mechanism"] == "msr"
    first, second, third = rig.renderer.requests[:3]
    assert first.model_bundle_id == HOLD_SHEET and first.reference_sheet is not None and first.reference_adapter is None
    assert second.model_bundle_id == HOLD_SHEET and second.reference_sheet is not None and second.reference_adapter is None
    assert third.model_bundle_id == HOLD_MSR and third.reference_adapter is not None and third.reference_sheet is None
    assert opening.recipe["reference_mode"] == "ingredients" and cont.recipe["reference_mode"] == "ingredients"
    assert nxt.recipe["reference_mode"] == "msr"


def test_as_measured_ingredients_is_experimental_and_msr_stays_the_default(tmp_path: Path) -> None:
    """I7 FAIL with the supervisor's amendment: offered, labelled experimental, never the default; off by default."""
    assert (recipe.INGREDIENTS_OFFERED, recipe.INGREDIENTS_EXPERIMENTAL, recipe.INGREDIENTS_PREFERRED) == (True, True, False)
    assert refs.IDENTITY_HOLD_DEFAULT is False
    rig = BothRig(tmp_path)
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        hold = c.get("/api/settings").json()["identity_hold"]
        assert hold["enabled"] is False and hold["mechanism"] == "msr" and hold["caveat"] is None
        labels = {m["id"]: (m["label"], m["experimental"]) for m in hold["mechanisms"]}
        assert labels == {"ingredients": ("Reference sheet (IC-LoRA Ingredients) - experimental", True),
                          "msr": ("Reference adapter (Licon MSR)", False)}  # fmt: skip
        chosen = c.put("/api/settings/identity-hold", json={"enabled": False, "mechanism": "ingredients"}).json()
        assert chosen["identity_hold"]["mechanism"] == "ingredients" and chosen["identity_hold"]["enabled"] is False
        assert chosen["identity_hold"]["caveat"] == recipe.INGREDIENTS_CAVEAT and "one photo per person" in recipe.INGREDIENTS_CAVEAT
    only = BothRig(tmp_path / "only", adapter=None)  # Ingredients alone: it is the mechanism, still experimental
    with _client(only) as c:
        assert c.get("/").status_code == 200
        hold = c.get("/api/settings").json()["identity_hold"]
        assert hold["mechanism"] == "ingredients" and hold["enabled"] is False and hold["caveat"] == recipe.INGREDIENTS_CAVEAT


def test_ingredients_sends_the_sheet_the_two_part_prompt_and_keeps_the_guide(tmp_path: Path) -> None:
    rig = BothRig(tmp_path, adapter=None)
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        assert c.put("/api/settings/identity-hold", json={"enabled": True}).status_code == 200
        opening = rig.wait_published(_seed(c, prompt=SEED).json()["revision"])
        cont = _direct(rig, c, "pour the wine")
        stored = rig.runtime.store_record(cont.revision)
        assert stored is not None and stored.recipe == cont.recipe
    first, second = rig.renderer.requests[-2:]
    preview = rig.runtime.snapshot().preview
    for request, record in ((first, opening), (second, cont)):
        sheet = request.reference_sheet
        assert (sheet.lora_id, sheet.lora_sha256) == ("ic-lora-ingredients", SHEET_SHA)
        assert sheet.sha256 == hashlib.sha256(Path(sheet.path).read_bytes()).hexdigest()
        assert Path(sheet.path).parent == Path(rig.media.uploads_root).parent / "sheets"
        with Image.open(sheet.path) as im:
            assert im.size == (request.width, request.height)
        assert request.prompt.startswith("Reference sheet: Black background, no text. Panel 1: the main character")
        assert request.prompt.endswith(f" Generated video: {record.resolved_prompt}")
        assert request.reference_adapter is None
        r = record.recipe
        assert r["reference_mode"] == "ingredients" and r["identity_hold"] is True and r["stages"] == "both"
        assert r["adapter"] == {"id": "ic-lora-ingredients", "sha256": SHEET_SHA, "method": SHEET.method,
                                "lora_strength": 1.0}  # fmt: skip
        assert r["sheet"]["sha256"] == sheet.sha256 and r["strength"] == recipe.INGREDIENTS_STRENGTH == 1.0
        assert r["reference_frames"] == "render" and r["prompt_convention"] == recipe.INGREDIENTS_PROMPT_CONVENTION
        assert r["slots"] == [{"slot": 1, "source": "implicit", "role": "subject", "ref_id": Path(preview.path).stem,
                               "sha256": preview.sha256}]  # fmt: skip
        assert r["prompt_prefix"] and request.prompt.startswith(r["prompt_prefix"])
    assert first.reference_sheet == second.reference_sheet  # one sheet per scene: built once, then reused
    assert cont.recipe["sheet"]["reused"] is True
    # The continuation keeps the scene reference guide (only MSR replaces it).
    assert second.reference is not None and cont.recipe["guide_mode"] == "guide"
    assert cont.conditioning["reference"]["mode"] == "guide"


def test_ingredients_composes_the_users_references(tmp_path: Path) -> None:
    rig = BothRig(tmp_path, adapter=None)
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        assert c.put("/api/settings/identity-hold", json={"enabled": True}).status_code == 200
        opening = rig.wait_published(_seed_refs(c, [("Kitchen", "background"), ("Anna", "subject")]).json()["revision"])
    request = rig.renderer.requests[-1]
    assert request.prompt.startswith("Reference sheet: Black background, no text. Panel 1: Anna, a close-up of the face. "
                                     "Panel 2: Anna, full view. Panel 3: the location, Kitchen. Generated video: ")  # fmt: skip
    assert [(p["slot"], p["kind"]) for p in opening.recipe["sheet"]["panels"]] == [(1, "face"), (1, "full"), (2, "full")]
    assert opening.references["attached"] is True and opening.references["adapter"] == "ic-lora-ingredients"
    assert "Kitchen" not in json.dumps(opening.recipe["slots"]) and "Kitchen" not in json.dumps(opening.recipe["sheet"])


def test_off_the_requests_carry_nothing_new(tmp_path: Path) -> None:
    rig = BothRig(tmp_path)
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        rig.wait_published(_seed(c, prompt=SEED).json()["revision"])
        _direct(rig, c, "pour the wine")
    for request in rig.renderer.requests:
        assert request.model_bundle_id == GPU and request.reference_sheet is None and request.reference_adapter is None
        data = json.loads(encode(request))
        assert "reference_sheet" not in data and "reference_adapter" not in data
        assert not request.prompt.startswith(("Reference sheet:", "Image 1:"))
    assert not (Path(rig.media.uploads_root).parent / "sheets").exists()  # nothing is composed with identity hold off


def test_a_withheld_or_missing_sheet_lora_leaves_msr_as_it_was(tmp_path: Path) -> None:
    rig = BothRig(tmp_path, sheet=None)
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        hold = c.get("/api/settings").json()["identity_hold"]
        assert hold["mechanism"] == "msr" and hold["reference_sheet"] is None
        assert hold["bundles"] == {"off": GPU, "on": HOLD_MSR, "current": GPU}
        bad = c.put("/api/settings/identity-hold", json={"enabled": True, "mechanism": "ingredients"})
        assert bad.status_code == 409 and bad.json()["detail"] == UNAVAILABLE_NO_SHEET_LORA
    neither = BothRig(tmp_path / "n", sheet=None, adapter=None)
    neither.factory = AdapterRig.factory.__get__(neither)  # the plain launch: no hold bundles at all
    neither.adapter = None
    with _client(neither) as c:
        assert c.get("/").status_code == 200
        refused = c.put("/api/settings/identity-hold", json={"enabled": True})
        assert refused.status_code == 409 and "No reference adapter" in refused.json()["detail"]


def test_identity_hold_options_withhold_an_unmeasured_mechanism(monkeypatch, tmp_path: Path) -> None:
    from i_am_the_director_now.domain import runtime as rt_mod
    from i_am_the_director_now.models import reference_sheet as ms

    gpu = SimpleNamespace(bundle_id=GPU, reference_adapter=None, reference_sheet=SimpleNamespace(id="ic"))
    monkeypatch.setattr(ms, "find_reference_sheet", lambda loras: (SHEET, "loaded"))
    calls = []

    def select(settings, name, **kw):  # noqa: ANN001, ANN202
        calls.append(kw)
        return SimpleNamespace(bundle_id=HOLD_SHEET)

    from i_am_the_director_now.models import resolver

    monkeypatch.setattr(resolver, "select_bundle", select)
    monkeypatch.setattr(recipe, "INGREDIENTS_OFFERED", False)
    withheld = rt_mod.identity_hold_options(None, gpu, frozenset())
    assert withheld.sheet is None and withheld.sheet_note == recipe.INGREDIENTS_WITHHELD and withheld.hold_bundles is None
    assert calls == []  # never selected (never fused)
    monkeypatch.setattr(recipe, "INGREDIENTS_OFFERED", True)
    offered = rt_mod.identity_hold_options(None, gpu, frozenset())
    assert offered.sheet is SHEET and offered.hold_bundles == {False: GPU, "ingredients": HOLD_SHEET}
    picks = ("IATDN_MODEL_PICKS", "{}")  # post-S13 U5: each variant's worker selects with the app's video picks
    assert offered.variants == {GPU: (("IATDN_REFERENCE_ADAPTER", "0"), picks),
                                HOLD_SHEET: (("IATDN_REFERENCE_ADAPTER", "ingredients"), picks)}  # fmt: skip
    # Post-S13 I8: the reference-sheet bundle is the official transformer's (resolver.select_ingredients_bundle).
    assert calls == [{"disabled": frozenset(), "reference_sheet": True, "official_transformer": True, "picks": {},
                      "cast_loras": ()}]  # fmt: skip


def test_choosing_ingredients_mid_scene_waits_for_the_next_scene(tmp_path: Path) -> None:
    """Post-S13 I8 (supersedes I7's "switches between transactions"): an MSR scene never switches to the official
    transformer midway; its next segments render on the default bundle with the reason, the next scene on Ingredients."""
    rig = BothRig(tmp_path)
    gate = threading.Event()
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        assert c.put("/api/settings/identity-hold", json={"enabled": True, "mechanism": "msr"}).status_code == 200
        rig.wait_published(_seed(c, prompt=SEED).json()["revision"])
        rig.renderer.gates["continuation"] = gate
        revision = c.post("/api/scene", json={"instruction": "pour the wine"}).json()["revision"]
        while not any(r.mode == "continuation" for r in rig.renderer.requests):
            time.sleep(0.01)
        switched = c.put("/api/settings/identity-hold", json={"enabled": True, "mechanism": "ingredients"}).json()
        assert switched["identity_hold"]["bundles"]["current"] == HOLD_MSR  # a transaction is active: it waits
        assert switched["identity_hold"]["applies_to"] == "the next scene"
        gate.set()
        during = rig.wait_published(revision)
        after = _direct(rig, c, "she smiles")
        nxt = rig.wait_published(_seed(c, prompt=SEED).json()["revision"])
    by_rev = {r.revision: r for r in rig.renderer.requests}
    assert by_rev[during.revision].model_bundle_id == HOLD_MSR and during.recipe["reference_mode"] == "msr"
    assert by_rev[after.revision].model_bundle_id == GPU and by_rev[after.revision].reference_sheet is None
    assert after.recipe["reference_mode"] == "guide" and after.recipe["reason"].startswith("Ingredients starts with")
    assert by_rev[nxt.revision].model_bundle_id == HOLD_SHEET and nxt.recipe["reference_mode"] == "ingredients"


def test_status_lines_name_the_mechanism() -> None:
    assert refs.identity_hold_status(True, True, "x", "ingredients").startswith(
        "Identity hold is on: these references (with none, the starting image) are composed into a reference sheet")
    assert refs.identity_hold_status(True, True, "x", "msr").startswith("Identity hold is on: these references condition")
    assert refs.identity_hold_status(True, False, "Identity hold (Ingredients) is unavailable: no.") == (
        "Identity hold is unavailable: no.")
    assert refs.HOLD_MECHANISMS == ("ingredients", "msr")
    assert BASE.startswith("http://127.0.0.1")
