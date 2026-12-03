"""W87 (#26): Train trains the video LoRA, then the picture LoRA, under one GPU hold; "Train the picture LoRA" trains the
picture LoRA alone. The parts' rows, their order and their ends, the pictures cut again from the stored photos, the
backgrounds at the picture size, the export into the image model's trained folder in one id space with the video LoRAs,
the with/without pair and the result; and (#72) both parts check free commit.

No GPU, no trainer, no image model: every driver process is ``training_fakes.FakeChild`` (``picture_fakes`` scripts),
the picture part's tools are ``picture_fakes.tools``.
"""

from __future__ import annotations

import json
import threading
from types import SimpleNamespace
from pathlib import Path

import pytest
from PIL import Image

from i_am_the_director_now.device_memory import Card
from i_am_the_director_now.models.formats import read_safetensors_header
from i_am_the_director_now.persistence.training import TrainingRows
from i_am_the_director_now.training import backgrounds, export, handoff, jobs, picture_part, picture_recipe, recipe

from . import picture_fakes
from .test_api import TIMEOUT
from .test_training import JobRig
from .test_training_backgrounds import FAKE_MODEL
from .training_fakes import FakeChild, fake_detect, no_downloads, train_ok

PICTURE_STEPS = 5


class PictureRig(JobRig):
    """The job rig with the picture part (its fakes) and the children's commands as they start."""

    def __init__(self, tmp_path: Path, script=picture_fakes.train_both, model=None) -> None:
        self.tool_calls: list[str] = []
        self.root = tmp_path
        self.model = model
        self.spawned: list[tuple[str, str, list[str]]] = []  # (command, kind, host calls so far)
        self.before_spawn = None
        super().__init__(tmp_path, script=script)

    def make_runner(self) -> jobs.TrainingRunner:
        def spawn(args, **kw):
            child = FakeChild(args, script=self.script, **kw)
            kind = "picture" if picture_fakes.is_picture_train(child) else "image" if picture_fakes.is_render(child) \
                else "video"  # fmt: skip
            if self.before_spawn is not None:
                self.before_spawn(child, kind)
            self.spawned.append((child.command, kind, list(self.host.calls)))
            self.children.append(child)
            return child

        model = self.model
        return jobs.TrainingRunner(
            self.settings, self.store, self.cast, self.host, spawn=spawn, environment=lambda s, log: Path("python.exe"),
            assets=lambda s: Path("dev.safetensors"), base_files=lambda s: (Path("te"), Path("vae")), detect=fake_detect,
            measure=self.measure, steps=self.steps, checkpoint_every=3, poll_s=0.01,
            backgrounds_model=(lambda s: model) if model is not None else jobs.default_backgrounds_model,
            picture=picture_fakes.tools(self.root / "assets", calls=self.tool_calls), picture_steps=PICTURE_STEPS,
            downloads=no_downloads(self.settings),
        )  # fmt: skip

    def rows(self) -> list[dict]:
        return list(reversed(TrainingRows(self.store).jobs(limit=50)))  # oldest first

    def actor_row(self, aid: str) -> dict:
        return self.cast.rows.actor(aid)

    def kinds(self) -> list[str]:
        return [f"{kind}:{command}" for command, kind, _calls in self.spawned]


@pytest.fixture
def rig(tmp_path):
    made = PictureRig(tmp_path)
    made.runner.set_background_mode("keep")
    yield made
    made.close()


def _parts(rows: list[dict]) -> list[tuple[str, str]]:
    return [(jobs.part_of(r["recipe"]), r["state"]) for r in rows]


# --- one press: the video LoRA, then the picture LoRA -------------------------------------------------------------


def test_train_trains_the_video_lora_then_the_picture_lora_under_one_hold(rig) -> None:
    aid = rig.actor()
    trigger = rig.actor_row(aid)["trigger"]
    seen: list[tuple[str, str | None, str | None, list[str]]] = []

    def at_spawn(child, kind) -> None:  # what is true when each process starts
        if kind == "picture":
            video = rig.rows()[0]
            seen.append((video["state"], rig.actor_row(aid)["lora_id"], video["finished_at"], list(rig.host.calls)))

    rig.before_spawn = at_spawn
    rig.host.loaded = []
    view = rig.runner.start(aid)
    assert view["part"] == "video" and view["then"] == "picture"
    rig.wait()
    rows = rig.rows()
    assert _parts(rows) == [("video", "done"), ("picture", "done")], [r["message"] for r in rows]
    video, picture = rows
    # The video LoRA's part ended completely (exported, bound, models selected again) before the picture part started.
    ((state, bound, finished, calls),) = seen
    assert state == "done" and bound == video["lora_id"] and finished is not None and calls == ["pause", "stop", "reload"]
    assert rig.kinds() == ["video:preprocess", "video:train", "picture:train", "image:render", "image:render"]
    assert rig.host.calls == ["pause", "stop", "reload", "resume"]  # one hold; the GPU given back once, at the end
    assert picture["recipe"]["id"] == picture_recipe.RECIPE_ID and video["recipe"]["id"] == recipe.RECIPE_ID
    assert picture["message"] == f"Bound: {picture['lora_id']}. Pictures with Ada use it from the next one."
    # The picture LoRA: in the image model's trained folder, its header the app's, bound to the actor.
    folder = rig.settings.trained_picture_lora_dir / picture["lora_id"]
    meta = read_safetensors_header(folder / f"{picture['lora_id']}.safetensors").metadata
    assert (meta["iatdn.kind"], meta["iatdn.actor_id"], meta["iatdn.trigger"]) == ("identity", aid, trigger)
    assert (meta["iatdn.base_image_model"], meta["iatdn.transformer_blocks"], meta["iatdn.transformer_width"]) == (
        "flux2-klein-4b", "20", "3072")  # fmt: skip
    assert meta["iatdn.base_model"] == picture_recipe.BASE_MODEL_LABEL
    assert rig.settings.trained_picture_lora_dir == (rig.settings.state_root / "models" / "overrides" / "image" /
                                                     "flux2-klein-4b" / "trained")  # fmt: skip
    actor = rig.actor_row(aid)
    assert (actor["lora_id"], actor["image_lora_id"]) == (video["lora_id"], picture["lora_id"])
    assert rig.tool_calls == ["assets"]  # the base verified before the training (picture_assets.verified)
    # Its training set: the video LoRA's photos and captions, the trigger first; cut again at one megapixel.
    job_dir = rig.settings.training_jobs_dir / picture["job_id"]
    video_rows = json.loads((rig.settings.training_jobs_dir / video["job_id"] / "dataset.json").read_text("utf-8"))
    pictures = picture_recipe.read_pictures(job_dir / "pictures.json")
    assert [Path(r["image"]).stem for r in pictures] == [Path(r["video"]).stem for r in video_rows]
    assert [r["text"] for r in pictures] == [f"{trigger} {r['caption']}" for r in video_rows]
    for row in pictures:
        with Image.open(row["image"]) as image:
            assert image.size == (1344, 784)
    assert picture["dataset"]["pictures"] == 9 and picture["dataset"]["backgrounds"] == "keep"
    config = json.loads((job_dir / "config.json").read_text(encoding="utf-8"))
    assert config["args"][config["args"].index("--max_train_steps") + 1] == str(PICTURE_STEPS)


def test_the_picture_lora_s_with_and_without_pair_is_its_result(rig) -> None:
    aid = rig.actor()
    rig.runner.start(aid)
    rig.wait()
    picture = rig.rows()[-1]
    without, with_ = [c for c in rig.children if picture_fakes.is_render(c)]
    assert without.config["loras"] == [] and [x["id"] for x in with_.config["loras"]] == [picture["lora_id"]]
    assert set(with_.config["loras"][0]) == {"id", "role", "path", "strength", "alpha", "sha256", "revision", "use"}
    (a,), (b,) = without.config["views"], with_.config["views"]
    assert {k: v for k, v in a.items() if k != "output"} == {k: v for k, v in b.items() if k != "output"}
    trigger = rig.actor_row(aid)["trigger"]
    # Its words: a training picture's caption as trained (the rig's pictures are all landscape: the first one's).
    trained = picture_recipe.read_pictures(rig.settings.training_jobs_dir / picture["job_id"] / "pictures.json")
    assert trained[0]["text"].startswith(f"{trigger} ") and len(trained[0]["text"]) > len(trigger) + 1
    assert (a["prompt"], a["seed"], a["width"], a["height"]) == (trained[0]["text"], 42, 784, 1344)
    view = rig.runner.result_view(aid, picture["lora_id"])
    c = view["comparison"]
    assert view["kind"] == "picture" and c["media"] == "image" and c["prompt"] == trained[0]["text"]
    assert c["without_url"].split("?")[0] == f"/training/results/{picture['lora_id']}/step-00000.png"
    assert c["with_url"].split("?")[0] == f"/training/results/{picture['lora_id']}/step-{PICTURE_STEPS:05d}.png"
    assert [s["step"] for s in view["samples"]] == [0, PICTURE_STEPS] and len(view["loss"]) == PICTURE_STEPS
    for name, shade in (("step-00000.png", picture_fakes.PAIR_SHADES["without"]),
                        (f"step-{PICTURE_STEPS:05d}.png", picture_fakes.PAIR_SHADES["with"])):  # fmt: skip
        file = export.result_file(rig.settings.training_dir, picture["lora_id"], name)
        with Image.open(file) as image:
            assert image.getpixel((5, 5)) == shade
    # The video LoRA's result is its own (one id space, one result folder each).
    video = rig.rows()[0]
    assert video["lora_id"] != picture["lora_id"] and rig.runner.result_view(aid, video["lora_id"])["kind"] == "video"


def test_the_pair_describes_its_person_with_a_training_caption() -> None:
    def pic(name: str, size: tuple[int, int], caption: str) -> picture_part.Picture:
        return picture_part.Picture(name, Path(f"{name}.png"), "0" * 64, *size, caption)

    wide, tall = picture_part.size_for("landscape"), picture_part.size_for("portrait")
    pictures = [pic("a", wide, "a woman with short grey hair, outdoors"), pic("b", tall, "  "),
                pic("c", tall, "a woman with short grey hair, smiling"), pic("d", tall, "another")]  # fmt: skip
    # The pair's own shape (portrait) first, the first with a caption; else the first picture with one.
    assert picture_part.pair_caption(pictures) == "a woman with short grey hair, smiling"
    assert picture_part.pair_caption([p for p in pictures if p.width > p.height]) == pictures[0].caption
    assert picture_part.pair_caption([pic("e", tall, ""), pic("f", wide, "")]) == ""
    # As the pictures file gives it to the trainer: the trigger first.
    caption = picture_part.pair_caption(pictures)
    as_trained = picture_recipe.pictures_rows([("x.png", caption)], "zqx")[0]["text"]
    assert picture_part.pair_prompt(" zqx ", caption) == as_trained == f"zqx {caption}"
    # Without any caption: the fixed sentence with the trigger.
    assert picture_part.pair_prompt("zqx", "") == picture_part.PAIR_PROMPT.format(trigger="zqx")


def test_the_video_and_picture_loras_share_one_id_space(rig, monkeypatch) -> None:
    suffixes = iter(["aaaa", "aaaa", "bbbb"])
    monkeypatch.setattr(export, "_suffix", lambda: next(suffixes))
    aid = rig.actor()
    rig.runner.start(aid)
    rig.wait()
    assert [r["lora_id"] for r in rig.rows()] == ["ada-aaaa", "ada-bbbb"]  # the picture LoRA skips the video's name


def test_a_picture_pair_that_cannot_be_made_leaves_a_good_lora_without_a_pair(rig) -> None:
    def script(child) -> None:
        if picture_fakes.is_render(child):
            picture_fakes.render(child, fail=True)
        else:
            picture_fakes.train_both(child)

    rig.script = script
    aid = rig.actor()
    rig.runner.start(aid)
    rig.wait()
    picture = rig.rows()[-1]
    assert picture["state"] == "done" and rig.actor_row(aid)["image_lora_id"] == picture["lora_id"]
    view = rig.runner.result_view(aid, picture["lora_id"])
    assert view["comparison"] is None and view["samples"] == [] and view["loss"]


# --- a part that does not end done ----------------------------------------------------------------------------------


def test_a_failed_video_part_starts_no_picture_part(rig) -> None:
    def script(child) -> None:
        if child.command == "train" and not picture_fakes.is_picture_train(child):
            child.exit(1)
            return
        picture_fakes.train_both(child)

    rig.script = script
    aid = rig.actor()
    rig.runner.start(aid)
    rig.wait()
    assert _parts(rig.rows()) == [("video", "failed")]
    assert rig.kinds() == ["video:preprocess", "video:train"] and rig.host.calls == ["pause", "stop", "reload", "resume"]
    assert rig.actor_row(aid)["image_lora_id"] is None and rig.tool_calls == []


def test_a_cancelled_video_part_starts_no_picture_part(rig) -> None:
    gate, at = threading.Event(), threading.Event()

    def script(child) -> None:
        if child.command == "train" and not picture_fakes.is_picture_train(child):
            at.set()
            gate.wait(TIMEOUT)
            return  # killed
        picture_fakes.train_both(child)

    rig.script = script
    aid = rig.actor()
    rig.runner.start(aid)
    assert at.wait(TIMEOUT)
    rig.runner.cancel()
    gate.set()
    rig.wait()
    assert _parts(rig.rows()) == [("video", "cancelled")] and "picture" not in "".join(rig.kinds())


def test_a_cancel_as_the_video_part_ends_starts_no_picture_part(rig) -> None:
    """Cancel pressed after the video LoRA was bound and the models selected again, before the picture part starts."""
    reload = rig.host.reload_models

    def reload_then_cancel():
        loaded = reload()
        rig.runner.cancel()  # the running job is still the video LoRA's, which has nothing left to stop
        return loaded

    rig.host.reload_models = reload_then_cancel
    aid = rig.actor()
    rig.runner.start(aid)
    rig.wait()
    assert _parts(rig.rows()) == [("video", "done")] and "picture" not in "".join(rig.kinds())
    assert rig.actor_row(aid)["lora_id"] == rig.rows()[0]["lora_id"]


def _trained_both(rig) -> tuple[str, dict, dict]:
    aid = rig.actor()
    rig.runner.start(aid)
    rig.wait()
    video, picture = rig.rows()
    assert (video["state"], picture["state"]) == ("done", "done")
    return aid, video, picture


def test_a_failed_picture_part_keeps_the_video_lora_and_the_picture_lora_the_actor_had(rig) -> None:
    aid, _video1, picture1 = _trained_both(rig)

    def script(child) -> None:
        if picture_fakes.is_picture_train(child):
            child.exit(1)
            return
        picture_fakes.train_both(child)

    rig.script = script
    rig.host.calls.clear()
    rig.runner.start(aid)
    rig.wait()
    video2, picture2 = rig.rows()[2:]
    assert (video2["state"], picture2["state"]) == ("done", "failed")
    assert picture2["message"].startswith("Training failed while loading the model.")
    assert "Train the picture LoRA" in picture2["message"]
    actor = rig.actor_row(aid)
    assert actor["lora_id"] == video2["lora_id"]  # the new video LoRA: trained, bound ...
    assert rig.host.calls == ["pause", "stop", "reload", "resume"]  # ... and selected
    assert actor["image_lora_id"] == picture1["lora_id"]  # the picture LoRA the actor had, still there
    assert (rig.settings.trained_picture_lora_dir / picture1["lora_id"]).is_dir()
    last = rig.runner.view()
    assert last["last"][aid]["state"] == "done" and last["last_picture"][aid]["state"] == "failed"


def test_a_picture_lora_the_check_refuses_is_withdrawn_and_the_actor_keeps_theirs(rig) -> None:
    aid, _video1, picture1 = _trained_both(rig)
    refused = rig.runner.picture
    rig.runner.picture = jobs.PictureTools(refused.assets, lambda *a: (_ for _ in ()).throw(
        jobs.TrainingFailed("the saved picture LoRA did not pass the app's checks (made up); train it again")),
        refused.image_model, refused.shape)  # fmt: skip
    rig.runner.start(aid)
    rig.wait()
    picture2 = rig.rows()[-1]
    assert picture2["state"] == "failed" and "(made up)" in picture2["message"]
    folders = sorted(p.name for p in rig.settings.trained_picture_lora_dir.iterdir() if p.is_dir())
    assert folders == [".staging", picture1["lora_id"], "retired"] or folders == [picture1["lora_id"], "retired"]
    assert rig.actor_row(aid)["image_lora_id"] == picture1["lora_id"]


def test_training_again_retires_each_part_s_own_earlier_lora(rig) -> None:
    aid, video1, picture1 = _trained_both(rig)
    rig.runner.start(aid)
    rig.wait()
    video2, picture2 = rig.rows()[2:]
    assert (video2["state"], picture2["state"]) == ("done", "done")
    assert (rig.settings.trained_lora_dir / "retired" / video1["lora_id"]).is_dir()
    assert (rig.settings.trained_picture_lora_dir / "retired" / picture1["lora_id"]).is_dir()
    assert not (rig.settings.trained_picture_lora_dir / "retired" / video1["lora_id"]).exists()
    actor = rig.actor_row(aid)
    assert (actor["lora_id"], actor["image_lora_id"]) == (video2["lora_id"], picture2["lora_id"])



def test_a_picture_lora_whose_earlier_one_cannot_be_retired_is_withdrawn(rig, monkeypatch) -> None:
    """#82: retiring the earlier picture LoRA failing (its folder held) withdraws the new one and fails the part with
    the export's plain words, as the video export does (#80): the actor keeps the picture LoRA they had, in place."""
    aid, _video1, picture1 = _trained_both(rig)
    pictures = rig.settings.trained_picture_lora_dir
    real = export.retire_earlier
    held: list[str] = []

    def retire(loras_dir, actor_id, keep=None, **kw):  # noqa: ANN001, ANN003, ANN202
        if Path(loras_dir) == pictures:
            held.append(str(keep))
            raise PermissionError(13, "made up: the folder is in use")
        return real(loras_dir, actor_id, keep, **kw)

    monkeypatch.setattr(export, "retire_earlier", retire)
    rig.runner.start(aid)
    rig.wait()
    video2, picture2 = rig.rows()[2:]
    assert (video2["state"], picture2["state"]) == ("done", "failed"), picture2["message"]
    # #86: the step's name keeps its spelling ("LoRA"), only its first letter lowercased.
    assert picture2["message"] == (f"Training failed while saving the LoRA: {jobs.PICTURE_SAVING_FAILED}. The video LoRA is "
                                   "kept.")  # fmt: skip
    assert picture2["lora_id"] is None and len(held) == 1  # the new one, withdrawn ...
    assert sorted(p.name for p in pictures.iterdir() if p.is_dir() and not p.name.startswith(".")) == [
        picture1["lora_id"], "retired"]  # fmt: skip
    assert not (pictures / "retired" / picture1["lora_id"]).exists()  # ... the earlier one in place ...
    assert not (rig.settings.training_dir / export.RESULTS / held[0]).exists()  # ... and no result of the new one
    actor = rig.actor_row(aid)
    assert (actor["lora_id"], actor["image_lora_id"]) == (video2["lora_id"], picture1["lora_id"])
    assert rig.runner.view()["last_picture"][aid]["state"] == "failed"

def _add_photos(rig, aid: str, photos: int = 9) -> None:
    """Photos for an existing actor, as ``JobRig.actor`` gives a new one."""
    for i in range(photos):
        path = rig.settings.state_root / f"more{i}.png"
        Image.new("RGB", (1200, 900), (i * 20 % 255, 120, 90)).save(path)
        photo = rig.cast.add_photo(aid, path)
        rig.cast.update_photo(photo["photo_id"], caption=f"a woman with dark hair, picture {i}")


def _with_lora_stores(rig) -> None:
    """The Cast's LoRA stores, as the app's start wires them: "LoRAs without an actor" and Restore actor read them."""
    from i_am_the_director_now.cast import lora_references as lr

    rig.cast.lora_refs = lr.LoraStore(rig.settings.trained_lora_dir, rig.settings.training_dir)
    rig.cast.picture_refs = lr.LoraStore(rig.settings.trained_picture_lora_dir, rig.settings.training_dir)


def test_retraining_a_restored_actor_retires_the_loras_they_were_restored_with(rig) -> None:
    """#83: a restored actor's LoRAs name the actor they were first trained for, so their headers do not find them:
    training again retires the LoRAs the actor was bound to too, video and picture, and none is listed again under
    "LoRAs without an actor"."""
    _with_lora_stores(rig)
    first, video1, picture1 = _trained_both(rig)
    rig.cast.delete_actor(first)  # the actor's records are gone (a cleared cast); their LoRAs stay
    assert sorted((o["lora_id"], o["kind"]) for o in rig.cast.orphan_loras()) == sorted(
        [(video1["lora_id"], "video"), (picture1["lora_id"], "picture")])  # fmt: skip
    restored = rig.cast.restore_lora_actor(video1["lora_id"])["actor_id"]
    actor = rig.actor_row(restored)
    assert (actor["lora_id"], actor["image_lora_id"]) == (video1["lora_id"], picture1["lora_id"])
    assert rig.cast.orphan_loras() == []
    videos, pictures = rig.settings.trained_lora_dir, rig.settings.trained_picture_lora_dir
    assert export.lora_actor_id(videos / video1["lora_id"]) == first != restored  # the header names the first actor
    assert export.lora_actor_id(pictures / picture1["lora_id"]) == first
    _add_photos(rig, restored)
    rig.runner.start(restored)
    rig.wait()
    video2, picture2 = rig.rows()[2:]
    assert (video2["state"], picture2["state"]) == ("done", "done"), (video2["message"], picture2["message"])
    actor = rig.actor_row(restored)
    assert (actor["lora_id"], actor["image_lora_id"]) == (video2["lora_id"], picture2["lora_id"])
    for root, earlier in ((videos, video1["lora_id"]), (pictures, picture1["lora_id"])):
        assert (root / "retired" / earlier).is_dir() and not (root / earlier).exists()
    assert rig.cast.orphan_loras() == []  # not listed again


def test_training_again_never_retires_a_lora_another_actor_is_bound_to(rig) -> None:
    """#83: an earlier LoRA of the actor (by its header) that another actor is bound to by the time the new one is
    saved stays in place: it is that actor's."""
    _with_lora_stores(rig)
    ada, video1, picture1 = _trained_both(rig)
    bo = rig.actor(name="Bo")

    def at_spawn(child, kind) -> None:  # while Ada trains again, Bo is given her earlier LoRAs
        if kind == "video" and child.command == "train":
            rig.cast.bind_trained_lora(bo, video1["lora_id"])
        if kind == "picture":
            rig.cast.bind_picture_lora(bo, picture1["lora_id"])

    rig.before_spawn = at_spawn
    rig.runner.start(ada)
    rig.wait()
    video2, picture2 = rig.rows()[2:]
    assert (video2["state"], picture2["state"]) == ("done", "done"), (video2["message"], picture2["message"])
    assert (rig.settings.trained_lora_dir / video1["lora_id"]).is_dir()
    assert (rig.settings.trained_picture_lora_dir / picture1["lora_id"]).is_dir()
    assert not (rig.settings.trained_lora_dir / "retired" / video1["lora_id"]).exists()
    assert not (rig.settings.trained_picture_lora_dir / "retired" / picture1["lora_id"]).exists()
    assert (rig.actor_row(bo)["lora_id"], rig.actor_row(bo)["image_lora_id"]) == (video1["lora_id"], picture1["lora_id"])
    actor = rig.actor_row(ada)
    assert (actor["lora_id"], actor["image_lora_id"]) == (video2["lora_id"], picture2["lora_id"])


def _hold_picture(rig) -> tuple[threading.Event, threading.Event]:
    gate, at = threading.Event(), threading.Event()

    def script(child) -> None:
        if picture_fakes.is_picture_train(child):
            at.set()
            gate.wait(TIMEOUT)
            return  # killed
        picture_fakes.train_both(child)

    rig.script = script
    return gate, at


def test_a_cancelled_picture_part_keeps_the_video_lora(rig) -> None:
    gate, at = _hold_picture(rig)
    aid = rig.actor()
    rig.runner.start(aid)
    assert at.wait(TIMEOUT)
    running = rig.runner.view()["running"]
    assert (running["part"], running["then"], running["rendering_paused"]) == ("picture", None, True)
    rig.runner.cancel()
    gate.set()
    rig.wait()
    video, picture = rig.rows()
    assert (video["state"], picture["state"]) == ("done", "cancelled")
    assert picture["message"] == jobs.PICTURE_CANCELLED
    assert rig.actor_row(aid)["lora_id"] == video["lora_id"] and rig.actor_row(aid)["image_lora_id"] is None
    assert rig.host.calls == ["pause", "stop", "reload", "resume"]


def test_the_app_closing_during_the_picture_part_keeps_the_video_lora_and_says_so(rig) -> None:
    gate, at = _hold_picture(rig)
    aid = rig.actor()
    rig.runner.start(aid)
    assert at.wait(TIMEOUT)
    rig.runner.close()
    gate.set()
    video, picture = rig.rows()
    assert (video["state"], picture["state"]) == ("done", "cancelled") and picture["message"] == jobs.PICTURE_INTERRUPTED
    assert rig.actor_row(aid)["lora_id"] == video["lora_id"]


def test_a_cancel_while_the_pair_is_made_withdraws_the_new_picture_lora(rig) -> None:
    aid, _video1, picture1 = _trained_both(rig)
    gate, at = threading.Event(), threading.Event()

    def script(child) -> None:
        if picture_fakes.is_render(child):
            at.set()
            gate.wait(TIMEOUT)
            return
        picture_fakes.train_both(child)

    rig.script = script
    rig.runner.start(aid)
    assert at.wait(TIMEOUT)
    assert rig.runner.view()["running"]["label"] == jobs.PAIR_LABEL
    rig.runner.cancel()
    gate.set()
    rig.wait()
    picture2 = rig.rows()[-1]
    assert picture2["state"] == "cancelled" and rig.actor_row(aid)["image_lora_id"] == picture1["lora_id"]
    assert sorted(p.name for p in rig.settings.trained_picture_lora_dir.iterdir()
                  if p.is_dir() and not p.name.startswith(".")) == [picture1["lora_id"], "retired"]  # fmt: skip


def test_an_interrupted_picture_row_is_marked_with_its_own_words_at_the_next_start(rig) -> None:
    rows = TrainingRows(rig.store)
    aid = rig.actor()
    rows.insert("train_00000000000000a1", aid, picture_recipe.recipe_summary(5))
    rig.runner = rig.make_runner()
    assert rows.job("train_00000000000000a1")["message"] == jobs.PICTURE_INTERRUPTED
    assert rig.runner.view()["last_picture"][aid]["message"] == jobs.PICTURE_INTERRUPTED


# --- Train the picture LoRA -----------------------------------------------------------------------------------------


def test_train_the_picture_lora_needs_the_actor_s_video_lora(rig) -> None:
    aid = rig.actor()
    with pytest.raises(jobs.TrainingRejected, match="has no video LoRA yet: press Train LoRAs"):
        rig.runner.start(aid, picture_only=True)
    assert rig.rows() == [] and rig.host.calls == []


def test_train_the_picture_lora_trains_the_picture_lora_alone(rig) -> None:
    aid, video1, picture1 = _trained_both(rig)
    rig.host.calls.clear()
    rig.spawned.clear()
    view = rig.runner.start(aid, picture_only=True)
    assert (view["part"], view["then"]) == ("picture", None)
    rig.wait()
    picture2 = rig.rows()[-1]
    assert _parts(rig.rows()[2:]) == [("picture", "done")]
    assert rig.kinds() == ["picture:train", "image:render", "image:render"]
    assert rig.host.calls == ["pause", "stop", "reload", "resume"]  # alone: its own hand-off, the models selected again
    actor = rig.actor_row(aid)
    assert (actor["lora_id"], actor["image_lora_id"]) == (video1["lora_id"], picture2["lora_id"])
    assert (rig.settings.trained_picture_lora_dir / "retired" / picture1["lora_id"]).is_dir()
    # Its captions: the caption rule of the setting (no video part to take them from).
    pictures = picture_recipe.read_pictures(rig.settings.training_jobs_dir / picture2["job_id"] / "pictures.json")
    trigger = actor["trigger"]
    captions = {p["photo_id"]: p["caption"] for p in rig.cast.rows.photos(aid)}
    assert all(r["text"] == f"{trigger} {captions[Path(r['image']).stem]}" for r in pictures)
    assert rig.tool_calls == ["assets", "assets"]  # the base verified again before this training


def test_train_the_picture_lora_is_the_retry_after_a_failed_picture_part(rig) -> None:
    def script(child) -> None:
        if picture_fakes.is_picture_train(child) and not retry.is_set():
            child.exit(1)
            return
        picture_fakes.train_both(child)

    retry = threading.Event()
    rig.script = script
    aid = rig.actor()
    rig.runner.start(aid)
    rig.wait()
    assert _parts(rig.rows()) == [("video", "done"), ("picture", "failed")]
    retry.set()
    rig.runner.start(aid, picture_only=True)
    rig.wait()
    assert _parts(rig.rows()) == [("video", "done"), ("picture", "failed"), ("picture", "done")]
    assert rig.actor_row(aid)["image_lora_id"] == rig.rows()[-1]["lora_id"]


def test_the_picture_lora_alone_needs_its_own_card_memory(rig, monkeypatch) -> None:
    aid, _video, _picture = _trained_both(rig)
    monkeypatch.setattr(handoff, "read_card", lambda: Card(19.5, 20.0))  # a 20 GB card
    with pytest.raises(jobs.TrainingRejected, match="training an actor needs 28 GB"):
        rig.runner.start(aid)
    rig.runner.start(aid, picture_only=True)  # 18 GiB is enough for the picture LoRA
    rig.wait()
    assert rig.rows()[-1]["state"] == "done"
    monkeypatch.setattr(handoff, "read_card", lambda: Card(15.5, 16.0))
    with pytest.raises(jobs.TrainingRejected, match="training a picture LoRA needs 18 GB of free video memory"):
        rig.runner.start(aid, picture_only=True)


def test_a_runtime_without_the_picture_part_says_so(tmp_path) -> None:
    made = JobRig(tmp_path)  # the video LoRA's rig (picture=None)
    try:
        aid = made.actor()
        with pytest.raises(jobs.TrainingRejected, match=jobs.NO_PICTURE_PART):
            made.runner.start(aid, picture_only=True)
        assert made.runner.view()["picture"] is False
    finally:
        made.close()


# --- the memory checks (#72), the progress and the parts' views ----------------------------------------------------


def test_the_picture_part_checks_its_needs_again_after_the_video_part_commit_included(rig) -> None:
    readings = iter([{"host_avail_gib": 40.0, "commit_avail_gib": 70.0, "vram_free_gib": 30.0, "vram_total_gib": 31.8},
                     {"host_avail_gib": 44.0, "commit_avail_gib": 70.0, "vram_free_gib": 30.9, "vram_total_gib": 31.8},
                     {"host_avail_gib": 44.0, "commit_avail_gib": 20.0, "vram_free_gib": 30.9, "vram_total_gib": 31.8}])
    rig.measure = lambda: next(readings)
    rig.runner = rig.make_runner()
    aid = rig.actor()
    rig.runner.start(aid)
    rig.wait()
    video, picture = rig.rows()
    assert (video["state"], picture["state"]) == ("done", "failed")
    assert "Windows can give 20.0 GiB more memory (RAM plus page file); training needs 34.7 GiB" in picture["message"]
    assert picture["stats"]["handoff"]["need"] == {"vram_free_gib": 18.0, "host_avail_gib": 17.0,
                                                   "commit_avail_gib": 34.7}  # fmt: skip
    assert "picture:train" not in rig.kinds() and rig.actor_row(aid)["lora_id"] == video["lora_id"]


def test_the_video_part_checks_free_commit_at_the_hand_off(rig) -> None:
    readings = iter([{"host_avail_gib": 40.0, "commit_avail_gib": 70.0, "vram_free_gib": 30.0, "vram_total_gib": 31.8},
                     {"host_avail_gib": 44.0, "commit_avail_gib": 45.0, "vram_free_gib": 30.9, "vram_total_gib": 31.8}])
    rig.measure = lambda: next(readings)
    rig.runner = rig.make_runner()
    rig.runner.start(rig.actor())
    rig.wait()
    assert _parts(rig.rows()) == [("video", "failed")]
    message = rig.rows()[0]["message"]
    assert "not enough memory for the trainer: Windows can give 45.0 GiB more memory" in message and "45.1 GiB" in message
    assert rig.kinds() == []  # refused before any trainer's process


def test_the_progress_names_the_part_and_what_comes_next(rig) -> None:
    gate, at = threading.Event(), threading.Event()

    def script(child) -> None:
        if child.command == "train" and not picture_fakes.is_picture_train(child):
            child.emit("phase", phase="train", total=6)
            child.emit("step", step=3, total=6, loss=0.5, step_s=0.6)
            at.set()
            gate.wait(TIMEOUT)
            child.exit(1)
            return
        picture_fakes.train_both(child)

    rig.script = script
    aid = rig.actor()
    rig.runner.start(aid)
    assert at.wait(TIMEOUT)
    for _ in range(int(TIMEOUT * 100)):
        running = rig.runner.view()["running"]
        if running["step"] == 3:
            break
        threading.Event().wait(0.01)
    assert (running["part"], running["then"], running["state"], running["step"]) == ("video", "picture", "training", 3)
    note = rig.runner.view()["paused_note"]
    expected = jobs.minutes(rig.steps) + jobs.picture_minutes(PICTURE_STEPS)
    assert note == f"Rendering is paused while Ada's LoRA trains (about {expected} min); new segments start after it."
    gate.set()
    rig.wait()


# --- the data: pictures cut again, the backgrounds at the picture size ----------------------------------------------


def test_the_pictures_are_cut_again_from_the_stored_photo_whose_sha256_is_checked_first(rig) -> None:
    aid = rig.actor()
    photos = rig.cast.rows.photos(aid)
    changed = photos[0]
    Path(rig.cast.root, aid, changed["file"]).write_bytes(Path(rig.cast.root, aid, photos[1]["file"]).read_bytes())
    items = [(p["photo_id"], "a woman") for p in photos]
    pictures, left = picture_part.cut_pictures({p["photo_id"]: p for p in photos}, items, Path(rig.cast.root),
                                               rig.root / "job")  # fmt: skip
    assert left == [{"photo_id": changed["photo_id"], "reason": "changed"}] and len(pictures) == 8
    first = photos[1]
    box = json.loads(first["box_json"])
    with Image.open(Path(rig.cast.root, aid, first["file"])) as photo:
        expected = photo.convert("RGB").crop((box["x"], box["y"], box["x"] + box["w"], box["y"] + box["h"]))
        expected = expected.resize((1344, 784), Image.Resampling.LANCZOS)
    with Image.open(pictures[0].path) as cut:
        assert cut.size == (1344, 784) and cut.tobytes() == expected.tobytes()
    assert picture_part.size_for("portrait") == (784, 1344) and picture_part.size_for("landscape") == (1344, 784)


@pytest.mark.parametrize("mode, request_mode, colours", [
    ("grey", "grey", {(128, 128, 128)}),
    ("varied", "varied", {rgb for _name, rgb in backgrounds.PALETTE}),
    ("mask", "grey", {(128, 128, 128)}),
    ("face", "grey", {(128, 128, 128)}),
])
def test_the_background_step_runs_again_at_the_picture_size(tmp_path, mode, request_mode, colours) -> None:
    made = PictureRig(tmp_path, model=FAKE_MODEL)
    try:
        made.runner.set_background_mode(mode)
        aid = made.actor()
        made.runner.start(aid)
        made.wait()
        rows = made.rows()
        assert [r["state"] for r in rows] == ["done", "done"], [r["message"] for r in rows]
        steps = [c for c in made.children if c.command == "backgrounds"]
        assert len(steps) == 2  # the video LoRA's, then the picture LoRA's
        request = steps[-1].config  # the picture part's: at the picture size, the person on plain grey for mask/face
        assert request["mode"] == request_mode and {tuple(i["color"]) for i in request["items"]} <= colours
        job_dir = made.settings.training_jobs_dir / rows[1]["job_id"]
        pictures = picture_recipe.read_pictures(job_dir / "pictures.json")
        assert all(Path(r["image"]).parent == job_dir / "prepared" for r in pictures)
        with Image.open(pictures[0]["image"]) as image:
            assert image.size == (1344, 784)
            if mode == "face":  # outside the head region plain grey, also where the person is; inside: the person
                photo = next(p for p in made.cast.rows.photos(aid) if p["photo_id"] == Path(pictures[0]["image"]).stem)
                left, top, right, bottom = picture_part.head_of(photo, *image.size)
                assert bottom < image.height - 12, (top, bottom)
                below = (image.width // 2, int(bottom) + 6)  # under the chin, inside the fake cut-out's person
                with Image.open(job_dir / "pictures" / Path(pictures[0]["image"]).name) as cut:
                    assert cut.getpixel(below) != (128, 128, 128)
                assert image.getpixel(below) == (128, 128, 128)
                assert image.getpixel((round((left + right) / 2), round((top + bottom) / 2))) != (128, 128, 128)
        assert rows[1]["dataset"]["backgrounds"] == mode
    finally:
        made.close()


def test_face_and_hair_only_paints_everything_outside_the_head_grey(tmp_path) -> None:
    path = tmp_path / "p.png"
    Image.new("RGB", (40, 30), (10, 200, 30)).save(path)
    picture_part.grey_outside(path, (10.0, 5.0, 20.5, 15.0))
    with Image.open(path) as image:
        assert image.getpixel((15, 10)) == (10, 200, 30) and image.getpixel((20, 14)) == (10, 200, 30)
        for xy in ((9, 10), (21, 10), (15, 4), (15, 15)):
            assert image.getpixel(xy) == (128, 128, 128), xy


def test_the_picture_trainer_s_load_shows_how_far_it_is(rig) -> None:
    """The app's positional loader reports ``done`` of ``total`` (the GPU smoke showed "0 of 169" before)."""
    live = jobs._Live("train_00000000000000a2", "actor_00000000000000aa", "Ada", "adarxk", part="picture")
    rig.runner._on_event(live, {"event": "load", "part": "transformer", "done": 100, "total": 169}, {})
    assert (live.step, live.total) == (100, 169)
    rig.runner._on_event(live, {"event": "load", "blocks": 12, "total": 48}, {})  # the video trainer's, as before
    assert (live.step, live.total) == (12, 48)


def test_the_pair_shows_the_picture_lora_at_full_strength_whatever_the_detection_left(monkeypatch, tmp_path) -> None:
    """The export's check (``jobs.default_picture_check``) reads the LoRA as an image job does; the detection leaves its
    strength unset (an image job sets the actor's), so the pair's entry carries 1.0 (a None once stopped the image
    model's fuse in the GPU smoke)."""
    from dataclasses import replace

    from i_am_the_director_now.imagegen import actor_loras, detect

    lora = detect.ImageLora(id="ada-0002", family="flux2-klein", role="identity", path=str(tmp_path / "x.safetensors"),
                            sha256=None, revision=None, bytes=1, evidence="made up",
                            rank=2, alpha=32.0, strength=None)  # fmt: skip
    model = SimpleNamespace(id="flux2-klein-4b", family="flux2-klein")
    monkeypatch.setattr(jobs, "_installed_klein", lambda settings: model)
    monkeypatch.setattr(actor_loras, "shape_of", lambda m: (20, 3072))
    monkeypatch.setattr(actor_loras, "read", lambda trained, member, m, shape: (
        actor_loras.ActorLora(member.actor_id, member.name, "adarxk", replace(lora, id=member.lora_id)), None))
    entry = jobs.default_picture_check(None, tmp_path, "actor_00000000000000aa", "Ada", "ada-0002")
    assert entry["strength"] == 1.0 and entry["alpha"] == 32.0 and entry["role"] == "identity"
    assert set(entry) == {"id", "role", "path", "strength", "alpha", "sha256", "revision", "use"}
    monkeypatch.setattr(actor_loras, "read", lambda *a: (None, "it was trained for another actor"))
    with pytest.raises(jobs.TrainingFailed, match=r"did not pass the app's checks \(it was trained for another actor\)"):
        jobs.default_picture_check(None, tmp_path, "actor_00000000000000aa", "Ada", "ada-0002")
