"""W86 (ADR 0033, ruling C4): a finished Fit or Generate picture is the next new scene's kept starting picture.

Over the API with the real starting-image runner and its fake image driver (``test_start_images.StartRig``): the picture
made in the starting-image panel becomes the ``new`` storyboard row's ``start`` before the job says it is done; it
survives a restart, Start scene starts from it (the scene's upload has the same SHA-256, and the video worker's
request is byte for byte the one a start from the runner's result builds), and Remove clears it.
"""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path

from fastapi.testclient import TestClient

from i_am_the_director_now.inference import protocol

from .test_api import BASE
from .test_start_images import StartRig, _photo, _png, _wait, mp

TIMEOUT = 30.0  # a hang bound, not an expected duration


def _client(rig: StartRig) -> TestClient:
    return TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE)


def _kept(client: TestClient) -> dict:
    start = client.get("/api/storyboard", params={"scope": "new"}).json()["start"]
    assert start is not None and start["source"] == "start"
    return {**start["made"]["start_record"], "id": start["id"], "url": start["url"], "kept_sha256": start["sha256"]}


def _made(client: TestClient, rig: StartRig, **form: str) -> dict:
    assert client.post("/api/seed/start-image", files=mp(**form)).status_code == 202
    _wait(rig.runtime.start_images)
    return _kept(client)


def test_the_panels_picture_is_kept_across_a_restart_and_start_scene_uses_it(tmp_path: Path) -> None:
    rig = StartRig(tmp_path)
    rig.persistent = True
    photo = _png(_photo(tmp_path / "tall.png", (720, 1280)))
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        made = c.post("/api/seed/start-image", files=mp(photo, mode="fit", attempt="0"))  # blurred sides: at once
        assert made.status_code == 202 and made.json()["result"] is None, made.text
        kept = _kept(c)
        assert kept["mode"] == "fit" and kept["fit_mode"] == "blurred"
        generated = _made(c, rig, mode="generate", text="A red barn in snow.", attempt="1")  # it replaces the Fit one
        assert generated["text"] == "A red barn in snow." and generated["id"] != kept["id"]
    with _client(rig) as c:  # a restart: the runner's folder is gone, the kept picture is not
        assert c.get("/").status_code == 200
        after = _kept(c)
        assert after["id"] == generated["id"] and after["text"] == "A red barn in snow."
        assert c.get("/api/seed/start-image").json()["result"] is None
        shown = c.get(after["url"])
        assert shown.status_code == 200
        response = c.post("/api/seed", files=mp(start_picture=after["id"], seed_prompt="she waves"))
        assert response.status_code == 202, response.text
        rig.wait_published(response.json()["revision"])
        upload = rig.runtime.snapshot().preview
        assert upload.sha256 == hashlib.sha256(shown.content).hexdigest() == after["kept_sha256"]  # the same picture
        session = rig.runtime.store.session(response.json()["epoch"])
        assert session.framing["mode"] == "generate" and session.framing["text"] == "A red barn in snow."
        assert c.get("/api/storyboard", params={"scope": "new"}).json()["start"] is None  # used: it left the row


def test_another_page_never_sees_the_started_scene_beside_the_used_starting_picture(tmp_path: Path) -> None:
    """#47: the kept starting picture leaves the next new scene's row, and every page is told (``pictures.changed``,
    ``pictures_seq``), before any page can see the scene it started. A reader waits for the events as another tab's
    feed does; the start is held right after its critical section until the reader has read the row, so the reader
    reads it at the first moment the scene start can be seen."""
    rig = StartRig(tmp_path)
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        photo = _png(_photo(tmp_path / "tall.png", (720, 1280)))
        assert c.post("/api/seed/start-image", files=mp(photo, mode="fit", attempt="0")).status_code == 202
        kept = _kept(c)
        rt = rig.runtime
        before = max(e.seq for e in rt.events_after(0))
        seq_before = rt.pictures_seq
        seen: dict = {}
        read = threading.Event()

        def another_page() -> None:
            after = before
            while (events := rt.events_after(after, timeout_s=TIMEOUT)):
                after = events[-1].seq
                if any(e.kind == "scene.epoch" for e in events):
                    seen.update(kinds=[e.kind for e in events], start=rt.storyboard_view("new")["start"],
                                pictures_seq=rt.pictures_seq)  # fmt: skip
                    read.set()
                    return

        real = rt._stop_replaced_pictures  # noqa: SLF001 - the first step after the start's critical section

        def held(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
            assert read.wait(TIMEOUT), "the other page never saw the scene start"
            return real(*args, **kwargs)

        rt._stop_replaced_pictures = held  # noqa: SLF001
        reader = threading.Thread(target=another_page, name="another-page", daemon=True)
        reader.start()
        response = c.post("/api/seed", files=mp(start_picture=kept["id"], seed_prompt="she waves"))
        assert response.status_code == 202, response.text
        reader.join(TIMEOUT)
        assert seen["start"] is None, seen  # the used picture is gone from the row the page reads
        assert seen["pictures_seq"] > seq_before and "pictures.changed" in seen["kinds"], seen  # and every page is told
        rig.wait_published(response.json()["revision"])


def test_remove_clears_the_kept_picture_and_start_scene_refuses_it_then(tmp_path: Path) -> None:
    rig = StartRig(tmp_path)
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        photo = _png(_photo(tmp_path / "tall.png", (720, 1280)))
        assert c.post("/api/seed/start-image", files=mp(photo, mode="fit", attempt="0")).status_code == 202
        kept = _kept(c)
        removed = c.post("/api/storyboard/start/remove", json={})
        assert removed.status_code == 200 and removed.json()["start"] is None
        assert c.post("/api/storyboard/start/remove", json={"x": 1}).status_code == 422
        refused = c.post("/api/seed", files=mp(start_picture=kept["id"]))
        assert refused.status_code == 409 and "not kept any more" in refused.json()["detail"]
        for form in ({"start_picture": "../x"}, {"start_picture": kept["id"], "start_image": "start_0000000000000000"}):
            assert c.post("/api/seed", files=mp(**form)).status_code == 422
        assert c.post("/api/seed", files=mp(b"x", start_picture=kept["id"])).status_code == 422


def _request_bytes(rig: StartRig, request: protocol.RenderRequest) -> str:
    """The request as the worker reads it, each file named by its content and the output folder by the rig's root."""
    data = json.loads(protocol.encode(request))
    for item in data["conditioning"]:
        item["path"] = hashlib.sha256(Path(item["path"]).read_bytes()).hexdigest()
    data["output_dir"] = Path(data["output_dir"]).relative_to(rig.settings.repo_root).as_posix()
    return json.dumps(data, sort_keys=True)


def test_a_scene_started_from_the_kept_picture_sends_the_worker_the_request_a_start_from_the_result_sends(
        tmp_path: Path) -> None:  # fmt: skip
    photo = _png(_photo(tmp_path / "tall.png", (720, 1280)))
    sent = []
    for name, kept in (("before", False), ("kept", True)):
        rig = StartRig(tmp_path / name)
        with _client(rig) as c:
            assert c.get("/").status_code == 200
            if kept:  # W86: the panel's picture is kept, and Start scene starts from it
                assert c.post("/api/seed/start-image", files=mp(photo, mode="fit", attempt="0")).status_code == 202
                start = {"start_picture": _kept(c)["id"]}
            else:  # as before W86: the runner's own result (a job started without a keeper)
                incoming = tmp_path / "before.png"
                incoming.write_bytes(photo)
                job = rig.runtime.start_images.start("fit", size=(768, 448), image=incoming)
                _wait(rig.runtime.start_images)
                start = {"start_image": job["job_id"]}
            response = c.post("/api/seed", files=mp(seed_prompt="she waves", **start))
            assert response.status_code == 202, response.text
            record = rig.wait_published(response.json()["revision"])
            sent.append(_request_bytes(rig, next(r for r in rig.renderer.requests if r.revision == record.revision)))
    assert sent[0] == sent[1]


def test_the_openings_end_picture_is_edited_from_the_kept_starting_picture(tmp_path: Path) -> None:
    """The opening's end picture made with the image model starts from the kept starting picture (``start_picture``):
    the edit's base is that picture, byte for byte, as it was from the runner's result."""
    from .test_end_hold import FakeStills

    class EditRig(StartRig):
        def factory(self, settings):  # noqa: ANN001, ANN202
            runtime = super().factory(settings)
            runtime.stills = FakeStills()
            return runtime

    rig = EditRig(tmp_path)
    photo = _png(_photo(tmp_path / "tall.png", (720, 1280)))
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        assert c.post("/api/seed/start-image", files=mp(photo, mode="fit", attempt="0")).status_code == 202
        kept = _kept(c)
        job = c.post("/api/keyframes/edit", files=mp(base="start", description="she stands up", opening="true",
                                                     start_picture=kept["id"]))  # fmt: skip
        assert job.status_code == 202, job.text
        done = rig.runtime.wait_keyframe_job(job.json()["id"], 30.0)
        assert done["state"] == "done" and done["result"]["made"]["base"]["sha256"] == kept["kept_sha256"]
        assert c.get("/api/keyframes/place", params={"scope": "new"}).json()["result"]["id"] == done["result"]["id"]
        bad = c.post("/api/keyframes/edit", files=mp(base="start", description="x", start_picture=kept["id"]))
        assert bad.status_code == 422  # a starting picture goes with an opening only
