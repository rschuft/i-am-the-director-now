"""Reference sheets through the API (post-S13 L1c): make, progress, Use, Redo, cancel, the pause, and the exclusions."""

from __future__ import annotations

import importlib.util
import shutil
import sys
import threading
import time
from pathlib import Path

from i_am_the_director_now.imagegen import detect, jobs, recipe
from i_am_the_director_now.imagegen.sheets import SheetLibrary

from .test_api import SEED, TIMEOUT, _seed
from .test_training import TrainRig, _client, _ready_actor

_spec = importlib.util.spec_from_file_location("imagegen_fakes", Path(__file__).with_name("imagegen_fakes.py"))
fakes = importlib.util.module_from_spec(_spec)
sys.modules["imagegen_fakes"] = fakes
_spec.loader.exec_module(fakes)


class SheetRig(TrainRig):
    """The training API rig plus the sheet job (fake driver) over a fake image slot."""

    def __init__(self, root: Path, *, models: bool = True) -> None:
        super().__init__(root)
        # post-S13 C2b: the sheet prompts are the clone's shipped files (this rig's repo root is the test folder)
        shutil.copytree(Path(__file__).resolve().parents[2] / "config" / "guidance", root / "config" / "guidance")
        self.slot = fakes.image_slot(root / "models") if models else root / "models" / "image"
        self.drivers: list = []
        self.gate: threading.Event | None = None
        self.sheet_script = fakes.renders_all

    def factory(self, settings):
        runtime = super().factory(settings)
        library = SheetLibrary(runtime.cast.root, runtime.store)
        runtime.cast.sheets = library

        def spawn(args, **kw):
            proc = fakes.FakeDriver(args, script=self.sheet_script, gate=self.gate, **kw)
            self.drivers.append(proc)
            return proc

        runtime.sheets = jobs.SheetRunner(settings, library, runtime, spawn=spawn, scan=lambda s: detect.scan(self.slot),
                                          poll_s=0.01, store=runtime.store)  # fmt: skip
        fakes.original_photos(runtime.sheets)  # no BiRefNet in this rig: the Owner's choice (W16)
        return runtime


def _wait_sheet(c, timeout: float = TIMEOUT) -> dict:
    deadline = time.monotonic() + timeout
    while True:
        view = c.get("/api/cast").json()
        if view["sheets"]["running"] is None:
            return view
        assert time.monotonic() < deadline
        threading.Event().wait(0.02)


def _actor(view: dict, aid: str) -> dict:
    return next(a for a in view["actors"] if a["actor_id"] == aid)


def test_make_use_and_the_accepted_sheet_through_the_api(tmp_path) -> None:
    rig = SheetRig(tmp_path)
    rig.gate = threading.Event()
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        aid = _ready_actor(c, photos=2)["actor_id"]
        view = c.get("/api/cast").json()
        assert view["sheets"]["available"] and view["sheets"]["model"]["id"] == "qwen-image-edit-2511"
        assert view["sheets"]["model"]["lora"] == "qwen-angles"
        assert [v["made"] for v in _actor(view, aid)["sheet"]["views"]] == [False] * 5
        r = c.post(f"/api/cast/actors/{aid}/sheet")
        assert r.status_code == 202, r.text
        deadline = time.monotonic() + TIMEOUT
        while c.get("/api/cast").json()["sheets"]["running"]["state"] != "rendering":
            assert time.monotonic() < deadline
            threading.Event().wait(0.01)
        view = c.get("/api/cast").json()
        assert "reference sheet" in view["renders_paused"] and "Ada" in view["sheets"]["paused_note"]
        refused = _seed(c, prompt="she smiles")  # rendering is paused
        assert refused.status_code in (409, 422) and "reference sheet" in refused.json()["detail"]
        assert c.post(f"/api/cast/actors/{aid}/train").status_code == 409  # one GPU job at a time
        assert c.post(f"/api/cast/actors/{aid}/sheet").status_code == 409
        assert c.request("DELETE", f"/api/cast/actors/{aid}", json={}).status_code == 409
        assert c.post(f"/api/cast/actors/{aid}/sheet/views/face/use").status_code == 409  # not while it renders
        rig.gate.set()
        view = _wait_sheet(c)
        assert view["renders_paused"] is None and rig.renderer.stopped == 1
        sheet = _actor(view, aid)["sheet"]
        assert all(v["made"] and v["status"] == "proposed" for v in sheet["views"])
        assert sheet["card"]["status"] == "draft" and not sheet["accepted"]
        assert view["sheets"]["last"][aid]["state"] == "done"
        image = c.get(sheet["views"][0]["url"])
        assert image.status_code == 200 and image.headers["content-type"] == "image/png"
        assert c.get(sheet["card"]["url"]).status_code == 200
        assert c.get(f"/cast/{aid}/sheet-face-00000000.png").status_code == 404
        r = c.post(f"/api/cast/actors/{aid}/sheet/views/face/use")  # one view by hand ...
        assert r.status_code == 200, r.text
        assert _actor(r.json(), aid)["sheet"]["used"] == 1
        r = c.post(f"/api/cast/actors/{aid}/sheet/use-all")  # ... then the rest in one action
        assert r.status_code == 200, r.text
        sheet = _actor(r.json(), aid)["sheet"]
        assert sheet["accepted"] and sheet["card"]["status"] == "accepted" and sheet["used"] == 5
        material = rig.runtime.cast.scene_material(aid)
        assert material.sheet is not None and material.sheet[1] == sheet["card"]["sha256"]
        # References -> Add actor: the accepted sheet is the subject's one view (the Ingredients sheet's panel).
        rig.wait_published(_seed(c, prompt=SEED).json()["revision"])
        r = c.post("/api/references/actor", json={"actor": aid})
        assert r.status_code == 200, r.text
        assert r.json()["slots"][0]["views"] == ["sheet"]


def test_the_sheet_photos_setting_through_the_api(tmp_path) -> None:
    """Post-S13 C2f: original or cut out, stored in the preferences; without BiRefNet the panel says what happens."""
    rig = SheetRig(tmp_path)
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        sources = c.get("/api/cast").json()["sheets"]["sources"]
        assert sources["mode"] == "original" and sources["default"] == "cutout" and not sources["available"]  # the rig's
        assert "asks to download it first" in sources["note"]  # W16: never "use the original photos" silently
        r = c.put("/api/cast/sheets/sources", json={"mode": "original"})
        assert r.status_code == 200, r.text
        assert r.json()["sheets"]["sources"]["mode"] == "original"
        assert rig.runtime.store.load_preferences()["sheet_sources"] == "original"
        r = c.put("/api/cast/sheets/sources", json={"mode": "cutout"})
        assert r.status_code == 200 and rig.runtime.store.load_preferences()["sheet_sources"] == "cutout"
        assert c.put("/api/cast/sheets/sources", json={"mode": "grey"}).status_code == 422
        assert c.put("/api/cast/sheets/sources", json={"mode": "cutout", "x": 1}).status_code == 422
        aid = _ready_actor(c, photos=1)["actor_id"]  # without the model (and no download service in this rig) ...
        assert c.post(f"/api/cast/actors/{aid}/sheet/views/face/redo").status_code == 202
        view = _wait_sheet(c)
        last = view["sheets"]["last"][aid]  # ... the job fails plainly: never the original photos instead (W16)
        assert last["state"] == "failed" and jobs.NO_CUTOUT in last["message"]
        assert rig.drivers == []


def test_redo_renders_one_view_again_and_makes_the_sheet_a_draft(tmp_path) -> None:
    rig = SheetRig(tmp_path)
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        aid = _ready_actor(c, photos=1)["actor_id"]
        assert c.post(f"/api/cast/actors/{aid}/sheet").status_code == 202
        _wait_sheet(c)
        for kind in recipe.VIEWS:
            c.post(f"/api/cast/actors/{aid}/sheet/views/{kind}/use")
        assert c.post(f"/api/cast/actors/{aid}/sheet/views/left/redo").status_code == 409
        r = c.post(f"/api/cast/actors/{aid}/sheet/views/side/redo")
        assert r.status_code == 202, r.text
        view = _wait_sheet(c)
        sheet = _actor(view, aid)["sheet"]
        side = next(v for v in sheet["views"] if v["kind"] == "side")
        assert side["status"] == "proposed" and side["attempt"] == 1 and side["seed"] == recipe.seed_for("side", 1)
        assert not sheet["accepted"] and sheet["card"]["status"] == "draft"
        assert rig.drivers[-1].job["views"][0]["kind"] == "side" and len(rig.drivers[-1].job["views"]) == 1


def test_a_redo_from_picked_photos_through_the_api_records_and_shows_them(tmp_path) -> None:
    rig = SheetRig(tmp_path)
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        actor = _ready_actor(c, photos=3)
        aid, photos = actor["actor_id"], [p["photo_id"] for p in actor["photos"]]
        assert c.post(f"/api/cast/actors/{aid}/sheet").status_code == 202
        view = _wait_sheet(c)
        front = next(v for v in _actor(view, aid)["sheet"]["views"] if v["kind"] == "front")
        assert front["sources_recorded"] and [s["role"] for s in front["sources"]] == ["face", "outfit"]  # every photo counts
        assert all(s["url"] and not s["picked"] for s in front["sources"])
        bad = c.post(f"/api/cast/actors/{aid}/sheet/views/front/redo", json={"face": "photo_ffffffffffffffff"})
        assert bad.status_code == 409 and "cropped photos" in bad.json()["detail"]
        assert c.post(f"/api/cast/actors/{aid}/sheet/views/front/redo", json={"outfit": photos[0]}).status_code == 422
        assert c.post(f"/api/cast/actors/{aid}/sheet/views/front/redo", json={"face": photos[2], "x": 1}).status_code == 422
        r = c.post(f"/api/cast/actors/{aid}/sheet/views/front/redo", json={"face": photos[2], "outfit": None})
        assert r.status_code == 202, r.text
        view = _wait_sheet(c)
        (job_view,) = rig.drivers[-1].job["views"]
        assert [(s["photo_id"], s["picked"]) for s in job_view["sources"]] == [(photos[2], True)]
        front = next(v for v in _actor(view, aid)["sheet"]["views"] if v["kind"] == "front")
        assert [(s["role"], s["photo_id"], s["picked"]) for s in front["sources"]] == [("face", photos[2], True)]
        assert front["attempt"] == 1 and front["status"] == "proposed"


def test_cancel_and_no_model_through_the_api(tmp_path) -> None:
    rig = SheetRig(tmp_path)
    rig.gate = threading.Event()
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        aid = _ready_actor(c, photos=1)["actor_id"]
        assert c.post("/api/cast/sheets/cancel").status_code == 409
        assert c.post(f"/api/cast/actors/{aid}/sheet").status_code == 202
        assert c.post("/api/cast/sheets/cancel").status_code == 200
        view = _wait_sheet(c)
        assert view["sheets"]["last"][aid]["state"] == "cancelled" and view["renders_paused"] is None
        assert c.post("/api/cast/actors/actor_ffffffffffffffff/sheet").status_code == 404
    bare = SheetRig(tmp_path / "bare", models=False)
    with _client(bare) as c:
        assert c.get("/").status_code == 200
        aid = _ready_actor(c, photos=1)["actor_id"]
        view = c.get("/api/cast").json()
        assert not view["sheets"]["available"] and view["sheets"]["note"] == jobs.NO_MODEL
        r = c.post(f"/api/cast/actors/{aid}/sheet")
        assert r.status_code == 409 and "No image model is installed" in r.json()["detail"]
