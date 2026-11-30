"""The starting image's crop over the loopback API (post-S13 U4, the Owner's request of 2026-11-24).

``POST /api/seed/frame`` proposes the window (around the faces the Cast's detector finds, else centred) without
keeping anything; ``POST /api/seed`` cuts there, or exactly where the ``frame`` part says (checked), and the scene
keeps where and why (``sessions.framing_json``, the scene list's ``framing``). The detector here is a fake that
finds one face near the top of a tall image; the cut is the real ``normalize_upload``.
"""

import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from i_am_the_director_now.application.runtime import SceneRuntime
from i_am_the_director_now.media import anchors
from i_am_the_director_now.media import framing as fr
from i_am_the_director_now.application.runtime_ports import CastCannot

from .test_api import BASE, Rig

FACE = SimpleNamespace(x=300.0, y=300.0, w=200.0, h=250.0, score=0.95, landmarks=())  # the centred cut misses it


def _tall(width=800, height=2000) -> bytes:
    """A tall image whose rows differ (each cut is distinguishable)."""
    image = Image.new("RGB", (width, height))
    image.putdata([(y % 256, (y // 256) * 30, 60) for y in range(height) for _ in range(width)])
    buf = io.BytesIO()
    image.save(buf, "PNG")
    return buf.getvalue()


class FaceCast(CastCannot):
    """The part of the cast the seed uses: its face detector."""

    def __init__(self, faces) -> None:
        self.faces = faces
        self.seen = 0

    def detector(self):
        def detect(image):
            self.seen += 1
            return list(self.faces)

        return SimpleNamespace(detect=detect)

    def close(self, timeout_s=None) -> None:
        pass


class CastRig(Rig):
    def __init__(self, root: Path, cast) -> None:
        super().__init__(root)
        self.cast = cast

    def factory(self, settings) -> SceneRuntime:
        runtime = super().factory(settings)
        runtime.cast = self.cast
        return runtime


@pytest.fixture
def rig(tmp_path):
    return CastRig(tmp_path, FaceCast([FACE]))


@pytest.fixture
def client(rig):
    with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE) as c:
        assert c.get("/").status_code == 200
        yield c


def _seed(client, image: bytes, frame: dict | None = None):
    data = {} if frame is None else {"frame": json.dumps(frame)}
    return client.post("/api/seed", files={"image": ("tall.png", image, "image/png")}, data=data)


def _framing(client, rig, response) -> dict:
    assert response.status_code == 202, response.text
    rig.wait_published(response.json()["revision"])
    scenes = client.get("/api/scenes").json()["scenes"]
    current = next(s for s in scenes if s["epoch"] == response.json()["epoch"])
    assert rig.runtime.store.session(current["epoch"]).framing == current["framing"]
    return current["framing"]


def test_the_proposed_window_holds_the_face_and_nothing_is_kept(client, rig) -> None:
    uploads = sorted(p.name for p in rig.media.uploads_root.iterdir())
    proposed = client.post("/api/seed/frame", files={"image": ("tall.png", _tall(), "image/png")})
    assert proposed.status_code == 200, proposed.text
    body = proposed.json()
    width, height = body["size"]
    assert body["reason"] == "faces" and body["image"] == [800, 2000] and body["axis"] == "y"
    assert body["faces"] == [{"x": 300.0, "y": 300.0, "w": 200.0, "h": 250.0}] and body["kept"] == 1
    box = body["box"]
    assert box["x"] == 0 and box["w"] == 800 and abs(box["h"] - 800 * height / width) < 0.01
    assert box["y"] <= FACE.y - fr.HEADROOM * FACE.h and FACE.y + FACE.h <= box["y"] + box["h"]
    assert sorted(p.name for p in rig.media.uploads_root.iterdir()) == uploads  # nothing kept
    bad = client.post("/api/seed/frame", files={"image": ("x.png", b"not an image", "image/png")})
    assert bad.status_code == 422 and "unusable image" in bad.json()["detail"]
    assert client.post("/api/seed/frame", files={}).status_code == 415  # not multipart


def test_a_photo_sized_upload_is_accepted_by_the_frame_route(client) -> None:
    import os

    noisy = Image.frombytes("RGB", (700, 1100), os.urandom(700 * 1100 * 3))  # ~2 MB PNG: above the 64 KiB JSON cap
    buf = io.BytesIO()
    noisy.save(buf, "PNG")
    assert len(buf.getvalue()) > 1 << 20
    proposed = client.post("/api/seed/frame", files={"image": ("big.png", buf.getvalue(), "image/png")})
    assert proposed.status_code == 200, proposed.text


def test_the_scene_is_cut_around_the_face_or_where_it_was_dragged(client, rig, tmp_path) -> None:
    image = _tall()
    framing = _framing(client, rig, _seed(client, image))
    assert framing["reason"] == "faces" and framing["kept"] == 1 and framing["faces"] == 1
    width, height = framing["size"]

    # Dragged to the bottom: exactly that window, recorded as the user's.
    box = {**framing["box"], "y": 2000 - framing["box"]["h"]}
    response = _seed(client, image, box)
    dragged = _framing(client, rig, response)
    assert dragged["reason"] == "user" and "faces" not in dragged and abs(dragged["box"]["y"] - box["y"]) < 1
    source = tmp_path / "tall.png"
    source.write_bytes(image)
    expected = anchors.normalize_upload(source, tmp_path / "expected.png", width=width, height=height,
                                        framing=fr.user_framing(800, 2000, width, height, box))  # fmt: skip
    first_frame = rig.runtime.snapshot().preview
    assert first_frame.sha256 == expected.sha256
    with Image.open(first_frame.path) as stored:
        assert stored.size == (width, height)

    # Refused: another shape, outside the image, not {x, y, w, h}; nothing starts.
    epoch = rig.runtime.snapshot().epoch
    for frame, words in (({**box, "h": box["h"] * 0.5}, "shape"), ({**box, "y": 2000.0}, "inside the image")):
        refused = _seed(client, image, frame)
        assert refused.status_code == 422 and words in refused.json()["detail"], refused.text
    for raw in ("[1, 2]", '{"x": 0, "y": 0, "w": 1}', '{"x": 0, "y": 0, "w": true, "h": 1}', "nope"):
        refused = client.post("/api/seed", files={"image": ("tall.png", image, "image/png")}, data={"frame": raw})
        assert refused.status_code == 422 and "frame" in refused.json()["detail"]
    assert rig.runtime.snapshot().epoch == epoch


def test_without_a_face_or_a_cast_the_cut_is_centred_as_before(tmp_path) -> None:
    for cast, note in ((FaceCast([]), "no face was found"), (None, None)):
        rig = CastRig(tmp_path / ("cast" if cast else "none"), cast)
        with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE) as client:
            assert client.get("/").status_code == 200
            image = _tall()
            proposed = client.post("/api/seed/frame", files={"image": ("tall.png", image, "image/png")}).json()
            assert proposed["reason"] == "center" and proposed["note"] == (note or "no face detector is installed")
            response = _seed(client, image)
            assert response.status_code == 202
            rig.wait_published(response.json()["revision"])
            session = rig.runtime.store.session(response.json()["epoch"])
            if cast is None:
                assert session.framing is None  # a runtime without a cast records nothing (the centred cut)
            else:
                assert session.framing["reason"] == "center" and session.framing["note"] == note
            source = rig.settings.repo_root / "tall.png"
            source.write_bytes(image)
            width, height = proposed["size"]
            plain = anchors.normalize_upload(source, rig.settings.repo_root / "plain.png", width=width, height=height)
            assert rig.runtime.snapshot().preview.sha256 == plain.sha256  # byte for byte the cut of before


def test_migration_18_adds_the_framing_with_a_backup_and_old_scenes_read_none(tmp_path) -> None:
    import sqlite3

    from i_am_the_director_now.persistence.migrations import SCHEMA_VERSION
    from i_am_the_director_now.persistence.store import MediaRoots, SqliteSceneStore

    from .schema_undo import UNDO_V26, UNDO_V25, UNDO_V24, UNDO_V23, UNDO_V22, UNDO_V21, UNDO_V20, UNDO_V19, UNDO_V18

    db = tmp_path / "data" / "state.sqlite3"
    roots = MediaRoots(tmp_path / "u", tmp_path / "s", tmp_path / "p")
    SqliteSceneStore.open(db, roots).close()
    conn = sqlite3.connect(db)
    for statement in (*UNDO_V26, *UNDO_V25, *UNDO_V24, *UNDO_V23, *UNDO_V22, *UNDO_V21, *UNDO_V20, *UNDO_V19, *UNDO_V18):
        conn.execute(statement)
    conn.commit()
    conn.close()
    store = SqliteSceneStore.open(db, roots)
    try:
        assert store.schema_version() == SCHEMA_VERSION == 26
        assert store.migration.from_version == 17 and store.migration.applied == (18, 19, 20, 21, 22, 23, 24, 25, 26)
        assert store.migration.backup is not None and Path(store.migration.backup).is_file()
        assert store.set_scene_framing(1, {"reason": "center"}) is False  # no such scene: nothing changes
    finally:
        store.close()
