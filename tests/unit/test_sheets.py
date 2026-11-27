"""Reference sheets, storage and the card (post-S13 L1c): views stored with the actor, Use, the composed card, the
accepted card in a scene's Ingredients sheet, and migration 12."""

from __future__ import annotations

import hashlib
import importlib.util
import sqlite3
import sys
import threading
import time
from pathlib import Path

import pytest
from PIL import Image

from i_am_the_director_now.cast.library import CastLibrary
from i_am_the_director_now.domain.runtime import _with_verified_views
from i_am_the_director_now.domain.types import ReferenceImage, ReferenceView
from i_am_the_director_now.imagegen import jobs, recipe
from i_am_the_director_now.imagegen import sheet as cards
from i_am_the_director_now.imagegen.sheets import SheetChangeRejected, SheetLibrary
from i_am_the_director_now.media import reference_sheet as rs
from i_am_the_director_now.persistence.migrations import SCHEMA_VERSION
from i_am_the_director_now.persistence.sheets import SheetRows
from i_am_the_director_now.persistence.store import MediaRoots, SqliteSceneStore

from .schema_undo import UNDO_V23, UNDO_V22, UNDO_V21, UNDO_V20, UNDO_V19, UNDO_V18, UNDO_V12, UNDO_V13, UNDO_V14, UNDO_V15, UNDO_V16, UNDO_V17
from .test_cast import FakeDetector, PORTRAIT

_spec = importlib.util.spec_from_file_location("imagegen_fakes", Path(__file__).with_name("imagegen_fakes.py"))
fakes = importlib.util.module_from_spec(_spec)
sys.modules["imagegen_fakes"] = fakes
_spec.loader.exec_module(fakes)


def _store(tmp_path: Path) -> SqliteSceneStore:
    media = tmp_path / "media"
    return SqliteSceneStore.open(tmp_path / "data" / "state.sqlite3",
                                 MediaRoots(media / "uploads", media / "staging", media / "published", tmp_path / "cast"))  # fmt: skip


@pytest.fixture
def site(tmp_path):
    store = _store(tmp_path)
    cast = CastLibrary(tmp_path / "cast", store, detector=FakeDetector(), caption_thread=False)
    sheets = SheetLibrary(tmp_path / "cast", store)
    actor = cast.create_actor("Ada")["actor_id"]
    cast.add_photo(actor, PORTRAIT)
    yield cast, sheets, actor, store, tmp_path
    cast.close()
    store.close()


def view_png(path: Path, kind: str, shade: int = 150) -> Path:
    """A studio view: a figure (a coloured block) on the studio grey."""
    w, h = recipe.SIZES[kind]
    image = Image.new("RGB", (w, h), recipe.BACKGROUND)
    if kind == recipe.FACE:
        image.paste((shade, 110, 90), (w // 4, h // 8, 3 * w // 4, h))
    else:
        image.paste((shade, 110, 90), (w // 3, h // 10, 2 * w // 3, h - h // 20))
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    return path


def _record(kind: str, attempt: int = 0) -> dict:
    return {"attempt": attempt, "seed": recipe.seed_for(kind, attempt), "prompt": f"{kind} prompt",
            "model": {"id": "qwen-image-edit-2511", "family": "qwen-image-edit", "revision": fakes.COMMIT}, "seconds": 2.0}


def make_all(sheets: SheetLibrary, actor: str, tmp: Path, shade: int = 150) -> None:
    for kind in recipe.VIEWS:
        sheets.save_view(actor, kind, view_png(tmp / "out" / f"{kind}.png", kind, shade), _record(kind))


# --- the card ------------------------------------------------------------------------------------------------


def test_the_card_has_the_face_first_then_four_bodies_on_grey_with_black_gutters(tmp_path) -> None:
    views = {k: view_png(tmp_path / f"{k}.png", k, 120 + 20 * i) for i, k in enumerate(recipe.VIEWS)}
    card, boxes = cards.compose(views)
    assert card.size == cards.CARD_SIZE and card.size[0] * 7 == card.size[1] * 12  # 12:7, the 768x448 aspect
    assert list(boxes) == list(recipe.VIEWS)
    face = boxes[recipe.FACE]
    assert face[:2] == [cards.FRAME, cards.FRAME] and face[2] == round(0.5 * face[3])
    widths = {boxes[k][2] for k in recipe.BODY_VIEWS}
    assert max(widths) - min(widths) <= 1
    assert boxes[recipe.BACK][0] + boxes[recipe.BACK][2] == card.width - cards.FRAME
    assert card.getpixel((2, 2)) == (0, 0, 0)  # the frame
    gutter_x = face[0] + face[2] + cards.GUTTER // 2
    assert card.getpixel((gutter_x, card.height // 2)) == (0, 0, 0)
    left, top, w, h = boxes[recipe.FRONT]
    assert card.getpixel((left + 2, top + 2)) == recipe.BACKGROUND  # the panel's studio grey
    assert card.getpixel((left + w // 2, top + h // 2))[1:] == (110, 90)  # the figure, centred
    again, _ = cards.compose(views)
    assert cards.png_bytes(again) == cards.png_bytes(card)
    with pytest.raises(ValueError, match="missing: back"):
        cards.compose({k: v for k, v in views.items() if k != recipe.BACK})


def test_a_body_figure_is_fitted_whole_and_stands_on_the_floor_line(tmp_path) -> None:
    image = Image.new("RGB", (704, 1408), recipe.BACKGROUND)
    image.paste((40, 40, 40), (300, 400, 420, 1000))  # a small figure in a large frame
    assert cards.figure_box(image) == (300, 400, 420, 1000)
    panel = cards._body_panel(image, 300, 880)
    left, top, right, bottom = cards.figure_box(panel, recipe.BACKGROUND)
    pad = round(0.02 * 1408)  # the figure box's own margin
    scale = 880 * (1 - 2 * cards.BODY_MARGIN) / (600 + 2 * pad)  # height-limited: the whole figure fits
    assert bottom - top == pytest.approx(600 * scale, abs=2)
    assert bottom == pytest.approx(round(880 * (1 - cards.BODY_MARGIN)) - pad * scale, abs=2)  # on the floor line
    assert (left + right) / 2 == pytest.approx(150, abs=2)


# --- storage -------------------------------------------------------------------------------------------------


def test_views_are_stored_with_the_actor_and_the_card_is_a_draft_until_every_view_is_used(site) -> None:
    cast, sheets, actor, store, tmp = site
    sheets.save_view(actor, "face", view_png(tmp / "out" / "face.png", "face"), _record("face"))
    view = sheets.actor_view(actor)
    assert [v["made"] for v in view["views"]] == [True, False, False, False, False]
    assert view["card"] is None and not view["accepted"]
    face = view["views"][0]
    assert face["status"] == "proposed" and face["url"].startswith(f"/cast/{actor}/sheet-face-")
    assert face["model"] == "qwen-image-edit-2511" and face["seed"] == recipe.seed_for("face")
    row = SheetRows(store).view(actor, "face")
    assert row["prompt"] == "face prompt" and row["record"]["model"]["revision"] == fakes.COMMIT
    for kind in recipe.VIEWS[1:]:
        sheets.save_view(actor, kind, view_png(tmp / "out" / f"{kind}.png", kind), _record(kind))
    view = sheets.actor_view(actor)
    assert view["card"]["status"] == "draft" and (view["card"]["width"], view["card"]["height"]) == cards.CARD_SIZE
    assert sheets.accepted_card(actor) is None
    for kind in recipe.VIEWS:
        view = sheets.use_view(actor, kind)
    assert view["accepted"] and view["used"] == 5 and view["card"]["status"] == "accepted"
    path, sha = sheets.accepted_card(actor)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == sha and path.parent == tmp / "cast" / actor
    assert sheets.file(actor, path.name) == (path, sha)
    assert sheets.file(actor, "sheet-card-00000000.png") is None and sheets.file(actor, "../x.png") is None


def test_a_redo_replaces_the_view_and_its_file_and_makes_the_card_a_draft_again(site) -> None:
    _, sheets, actor, _, tmp = site
    make_all(sheets, actor, tmp)
    for kind in recipe.VIEWS:
        sheets.use_view(actor, kind)
    old_view = next(v for v in sheets.actor_view(actor)["views"] if v["kind"] == "side")
    old_card = sheets.actor_view(actor)["card"]
    sheets.save_view(actor, "side", view_png(tmp / "out" / "side2.png", "side", 200), _record("side", 1))
    view = sheets.actor_view(actor)
    side = next(v for v in view["views"] if v["kind"] == "side")
    assert side["status"] == "proposed" and side["attempt"] == 1 and side["url"] != old_view["url"]
    assert not (tmp / "cast" / actor / old_view["url"].rsplit("/", 1)[1]).exists()
    assert view["card"]["status"] == "draft" and view["card"]["sha256"] != old_card["sha256"]
    assert not (tmp / "cast" / actor / old_card["url"].rsplit("/", 1)[1]).exists()
    assert sheets.accepted_card(actor) is None
    assert sheets.attempts(actor)["side"] == 1


def test_use_all_accepts_every_view_in_one_action(site) -> None:
    _, sheets, actor, _, tmp = site
    with pytest.raises(SheetChangeRejected, match="no view"):
        sheets.use_all(actor)
    sheets.save_view(actor, "face", view_png(tmp / "out" / "face.png", "face"), _record("face"))
    view = sheets.use_all(actor)  # only the views that exist; no card without all five
    assert view["used"] == 1 and view["card"] is None and not view["accepted"]
    make_all(sheets, actor, tmp)
    view = sheets.use_all(actor)
    assert view["used"] == 5 and view["accepted"] and view["card"]["status"] == "accepted"
    assert sheets.accepted_card(actor) is not None


def test_use_needs_a_made_view_and_deleting_the_actor_removes_everything(site) -> None:
    cast, sheets, actor, store, tmp = site
    with pytest.raises(SheetChangeRejected, match="not been made"):
        sheets.use_view(actor, "back")
    with pytest.raises(KeyError):
        sheets.use_view("actor_ffffffffffffffff", "back")
    make_all(sheets, actor, tmp)
    cast.delete_actor(actor)
    assert SheetRows(store).views(actor) == [] and SheetRows(store).sheet(actor) is None
    assert not (tmp / "cast" / actor).exists()


def test_the_runner_stores_into_the_library(site) -> None:
    cast, sheets, actor, _, tmp = site
    slot = fakes.image_slot(tmp / "models")
    settings = type("S", (), {"venv_dir": tmp, "logs_dir": tmp / "logs", "models_overrides_dir": slot.parent})()
    runner = fakes.original_photos(jobs.SheetRunner(settings, sheets, fakes.Host(), spawn=fakes.spawner(), poll_s=0.01,
                                                    cutout_installed=fakes.no_cutout_model,
                                                    cutout_model=fakes.no_cutout_state))  # fmt: skip
    runner.start(actor)
    deadline = time.monotonic() + 10
    while runner.running and time.monotonic() < deadline:
        threading.Event().wait(0.01)
    view = sheets.actor_view(actor)
    assert all(v["made"] for v in view["views"]) and view["card"]["status"] == "draft"
    assert not (tmp / "cast" / actor / jobs.JOBS_DIR / runner.view()["last"][actor]["job_id"]).exists()


# --- the accepted card in a scene ----------------------------------------------------------------------------


def test_an_accepted_card_is_the_actor_material_and_the_ingredients_sheet_uses_it_whole(site) -> None:
    cast, sheets, actor, _, tmp = site
    cast.sheets = sheets
    assert cast.scene_material(actor).sheet is None
    make_all(sheets, actor, tmp)
    assert cast.scene_material(actor).sheet is None  # a draft is never used
    for kind in recipe.VIEWS:
        sheets.use_view(actor, kind)
    material = cast.scene_material(actor)
    path, sha = sheets.accepted_card(actor)
    assert material.sheet == (str(path), sha)
    assert [v.kind for v in material.views] == [rs.CARD] and material.views[0].sha256 == sha
    image = ReferenceImage("upload_" + "1" * 16, "subject", "Ada", str(material.primary), "a" * 64, 448, 768,
                           actor_id=actor, views=material.views)  # fmt: skip
    assert _with_verified_views(image).views == material.views  # a card alone is kept (crops need two views)
    source = rs.SheetSource(1, "subject", "user", "Ada", str(material.primary), "a" * 64,
                            (rs.SheetView(rs.CARD, str(path), sha),))  # fmt: skip
    composed, panels = rs.compose([source], 768, 448)
    assert [p.kind for p in panels] == [rs.CARD] and panels[0].supplied
    left, top, w, h = panels[0].box
    assert abs(w / h - 12 / 7) < 0.02 and h >= 448 - 2 * 10  # the card fills the canvas, aspect kept
    assert "Panel 1: Ada, a reference card" in rs.sheet_description([source])
    plain = rs.SheetSource(1, "subject", "user", "Ada", str(material.primary), "a" * 64)
    assert rs.sheet_key([source], 768, 448) != rs.sheet_key([plain], 768, 448)
    assert composed.size == (768, 448)


def test_a_changed_card_file_is_left_out(site) -> None:
    _, sheets, actor, _, tmp = site
    make_all(sheets, actor, tmp)
    for kind in recipe.VIEWS:
        sheets.use_view(actor, kind)
    path, sha = sheets.accepted_card(actor)
    image = ReferenceImage("upload_" + "1" * 16, "subject", "Ada", str(path), "a" * 64, 448, 768, actor_id=actor,
                           views=(ReferenceView(rs.CARD, str(path), sha),))  # fmt: skip
    path.write_bytes(path.read_bytes() + b"x")
    assert _with_verified_views(image).views == ()
    assert sheets.accepted_card(actor) is None


# --- migration 12 --------------------------------------------------------------------------------------------


def test_migration_12_adds_the_sheet_tables_to_a_schema_11_database(tmp_path) -> None:
    store = _store(tmp_path)
    assert store.schema_version() == SCHEMA_VERSION == 23
    store.close()
    conn = sqlite3.connect(tmp_path / "data" / "state.sqlite3", isolation_level=None)
    for statement in (*UNDO_V23, *UNDO_V22, *UNDO_V21, *UNDO_V20, *UNDO_V19, *UNDO_V18, *UNDO_V17, *UNDO_V16, *UNDO_V15, *UNDO_V14, *UNDO_V13, *UNDO_V12):
        conn.execute(statement)
    conn.close()
    store = _store(tmp_path)
    try:
        assert store.migration.from_version == 11 and store.migration.applied == (12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23)
        assert store.migration.backup is not None and store.migration.backup.name.startswith("state.sqlite3.v11-")
        tables = {r[0] for r in store._query("SELECT name FROM sqlite_master WHERE type = 'table'")}
        assert {"actor_sheet_views", "actor_sheets"} <= tables
    finally:
        store.close()


def test_a_studio_gradient_or_vignette_is_not_taken_for_the_figure() -> None:
    import numpy as np

    w, h = 704, 1408
    x = np.linspace(0, 1, w)[None, :, None]
    y = np.linspace(0, 1, h)[:, None, None]
    studio = 150 + 50 * x + 20 * y  # darker on the left (a vignette), brighter towards the floor (a sweep)
    a = np.broadcast_to(studio, (h, w, 3)).copy()
    a[200:1300, 300:420] = (60, 70, 80)  # the figure
    image = Image.fromarray(a.astype(np.uint8))
    assert cards.figure_box(image) == (300, 200, 420, 1300)
