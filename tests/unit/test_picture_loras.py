"""W87 slice 3: picture jobs use the actors' picture LoRAs.

An actor's picture LoRA (trained for FLUX.2 [klein] 4B, ``overrides\\image\\flux2-klein-4b\\trained\\<id>\\``) is bound
by ``actors.image_lora_id`` (migration 28) and read header-only (``imagegen/actor_loras.py``). Generate fuses the
job's actors' LoRAs, a keyframe edit in a scene the LoRAs of the cast of the scene's reference set now, a picture for
the next new scene (#28: its opening's edits, its storyboard's pictures, their early load) those of the actors chosen
in the seed panel, sent with the request; Fit none. Each
at its actor's picture strength (``actor-picture-strength:<actor id>``, default 1.0; 0 fuses nothing), in LoRA-id order,
after the user's plain klein LoRAs, with the triggers put in the finished prompt. With no picture LoRA the job file is
byte for byte what it was before (the golden files in ``tests/fixtures/image_jobs``). Every file is a tiny synthetic
one of a fictional actor; no GPU.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from i_am_the_director_now.imagegen import detect, start_jobs

from .test_end_hold import _ok
from .test_lora_uses import StillsRig
from .test_start_images import ACTOR, OTHER, SIZE, Sink, Store, _settings, _wait, paints

_spec = importlib.util.spec_from_file_location("imagegen_fakes", Path(__file__).with_name("imagegen_fakes.py"))
fakes = importlib.util.module_from_spec(_spec)
sys.modules["imagegen_fakes"] = fakes
_spec.loader.exec_module(fakes)

GOLDEN = Path(__file__).resolve().parents[1] / "fixtures" / "image_jobs"
KLEIN = "flux2-klein-4b"


def normalized(raw: bytes, tmp_path: Path, *ids: str) -> bytes:
    """A job file's bytes with the test's own temporary folder (as JSON writes it) and job ids made fixed."""
    text = raw.decode("utf-8").replace(json.dumps(str(tmp_path))[1:-1], "<tmp>")
    for n, job_id in enumerate(ids):
        text = text.replace(job_id, f"<job{n}>")
    return text.encode("utf-8")


class PictureSink(Sink):
    """The cast as Generate sees it, with each actor's picture LoRA binding (none here unless set)."""

    def __init__(self, root: Path, bound: dict[str, str] | None = None) -> None:
        super().__init__(root)
        self.bound = dict(bound or {})

    def picture_loras(self, actor_ids):  # noqa: ANN001, ANN201
        return {a: self.bound.get(a) for a in actor_ids}


def generate_runner(tmp_path: Path, *, bound: dict[str, str] | None = None, prefs: dict | None = None,
                    settings=None):  # noqa: ANN001, ANN201
    """Generate with the Owner's klein, his plain t2gloss LoRA in the override tree and two cast actors."""
    models = tmp_path / "models"
    fakes.image_slot(models / "downloaded", lora=False)
    fakes.klein_lora(models / "overrides" / "image" / KLEIN / "lora")
    seen: list = []
    runner = start_jobs.StartImageRunner(
        settings or _settings(tmp_path), fakes.Host(), root=tmp_path / "media" / "start-images",
        actors=PictureSink(tmp_path / "cast", bound), spawn=fakes.spawner(paints, seen=seen),
        scan=lambda s: detect.scan_installed(models), poll_s=0.01,
        store=Store({"sheet_sources": "original"} | dict(prefs or {})),
        cutout_model=lambda s: fakes.NO_CUTOUT_MODEL)  # fmt: skip
    return runner, seen


def generate_job_file(tmp_path: Path, **kw) -> tuple[bytes, dict]:  # noqa: ANN003
    runner, seen = generate_runner(tmp_path, **kw)
    runner.start(start_jobs.GENERATE, size=SIZE, text="Two friends share a picnic.", actors=[OTHER, ACTOR])
    _wait(runner)
    job_id = runner.view()["result"]["job_id"]
    raw = (tmp_path / "media" / "start-images" / job_id / "job.json").read_bytes()
    _, record = runner.take(job_id, SIZE)
    return normalized(raw, tmp_path, job_id), record


def edit_job_file(tmp_path: Path, cast=()) -> bytes:  # noqa: ANN001
    """A keyframe edit's job file, the scene's cast given (its actors without a picture LoRA here)."""
    rig = StillsRig(tmp_path)
    rig.maker._cast = lambda: list(cast)
    rig.results.put(_ok(13.3))
    rig.maker.make(rig.job(1), keep_resident=True)
    return normalized((tmp_path / "w1" / "job.json").read_bytes(), tmp_path)


def no_picture_cast() -> list:
    return [SimpleNamespace(actor_id=ACTOR, name="Ada", lora_id=None),
            SimpleNamespace(actor_id=OTHER, name="Bo", lora_id=None)]  # fmt: skip


# --- with no picture LoRA, the job file is byte for byte as before ---------------------------------------------------


def test_an_edit_whose_cast_has_no_picture_lora_writes_the_job_file_of_before(tmp_path) -> None:
    assert edit_job_file(tmp_path, no_picture_cast()) == (GOLDEN / "edit.job.json").read_bytes()


def test_generate_whose_actors_have_no_picture_lora_writes_the_job_file_of_before(tmp_path) -> None:
    raw, _ = generate_job_file(tmp_path)
    assert raw == (GOLDEN / "generate.job.json").read_bytes()


# --- the fixtures: an actor's picture LoRA as the export writes it ---------------------------------------------------


def picture_lora(trained: Path, lora_id: str, actor_id: str, *, trigger: str | None = "wrnx person",
                 blocks: int = 1, width: int = 8, kind: str = "identity") -> Path:  # fmt: skip
    """``<trained>\\<id>\\<id>.safetensors``: a PEFT klein LoRA (the diffusers trainer's naming) with the export's
    header (``training/export.py`` ``picture_metadata_for``) for a transformer of ``blocks`` x ``width`` (the fake klein
    of ``imagegen_fakes`` is 1 x 8; klein 4B's real one is 5 x 3072)."""
    tensors = {}
    for module, out in (("single_transformer_blocks.0.attn.to_qkv_mlp_proj", 24), ("transformer_blocks.0.attn.to_q", 8)):
        tensors[f"transformer.{module}.lora_A.weight"] = ("BF16", (2, 8))
        tensors[f"transformer.{module}.lora_B.weight"] = ("BF16", (out, 2))
    meta = {"iatdn.kind": kind, "iatdn.actor_id": actor_id, "iatdn.family": "flux2-klein",
            "iatdn.base_image_model": KLEIN, "iatdn.transformer_blocks": str(blocks),
            "iatdn.transformer_width": str(width)}  # fmt: skip
    if trigger is not None:
        meta["iatdn.trigger"] = trigger
    return fakes.write_safetensors(trained / lora_id / f"{lora_id}.safetensors", tensors, meta)


def picture_settings(tmp_path: Path):  # noqa: ANN201
    """Generate's settings in small, with the place of the actors' picture LoRAs."""
    base = _settings(tmp_path)
    base.trained_picture_lora_dir = tmp_path / "trained-pictures"
    base.cache_dir = tmp_path / "cache"  # the model files' hash cache (model-hashes.json)
    return base


ENTRY_KEYS = ["id", "role", "path", "strength", "alpha", "sha256", "revision", "use"]


# --- Generate: the job's actors -------------------------------------------------------------------------------------


def test_generate_fuses_the_actors_picture_loras_after_the_plain_ones_with_their_triggers(tmp_path) -> None:
    settings = picture_settings(tmp_path)
    picture_lora(settings.trained_picture_lora_dir, "ada-pic-1", ACTOR, trigger="adx woman")
    picture_lora(settings.trained_picture_lora_dir, "bo-pic-1", OTHER, trigger="box man")
    raw, record = generate_job_file(tmp_path, settings=settings, bound={ACTOR: "ada-pic-1", OTHER: "bo-pic-1"})
    job = json.loads(raw)
    assert [list(x) for x in job["loras"]] == [ENTRY_KEYS] * 3  # today's eight keys, each
    assert [(x["id"], x["role"], x["strength"], x["use"]) for x in job["loras"]] == [
        ("t2gloss", "other", 1.0, "generate"),  # the user's plain klein LoRA first, as before
        ("ada-pic-1", "identity", 1.0, "generate"), ("bo-pic-1", "identity", 1.0, "generate")]  # by LoRA id
    ada = job["loras"][1]
    assert ada["path"] == "<tmp>\\trained-pictures\\ada-pic-1\\ada-pic-1.safetensors"
    ada_file = settings.trained_picture_lora_dir / "ada-pic-1" / "ada-pic-1.safetensors"
    assert (ada["alpha"], ada["revision"]) == (None, None) and job["loras_skipped"] == []
    assert ada["sha256"] == hashlib.sha256(ada_file.read_bytes()).hexdigest()  # #74: the exact file
    prompt = job["views"][0]["prompt"]
    assert prompt.startswith("Two friends share a picnic. Exactly one person in this picture is Bo (box man), the person "
                             "shown in image 1. Exactly one person in this picture is Ada (adx woman), the person shown "
                             "in image 2.")  # fmt: skip
    assert [x["id"] for x in record["loras"]] == ["t2gloss", "ada-pic-1", "bo-pic-1"]
    assert [x["sha256"] for x in record["loras"]] == [x["sha256"] for x in job["loras"]]  # the record names it too
    assert [(x["lora"], x["mentions"]) for x in record["triggers"]["inserted"]] == [("ada-pic-1", 1), ("bo-pic-1", 1)]
    assert record["text"] == "Two friends share a picnic."  # the user's words as typed
    # Everything else of the job file is today's: only the entries and the prompt differ from the golden file.
    golden = json.loads((GOLDEN / "generate.job.json").read_bytes())
    job["loras"], job["views"][0]["prompt"] = golden["loras"], golden["views"][0]["prompt"]
    assert job == golden


def test_an_actor_without_a_picture_lora_and_fit_take_none(tmp_path) -> None:
    settings = picture_settings(tmp_path)
    picture_lora(settings.trained_picture_lora_dir, "bo-pic-1", OTHER)
    raw, _ = generate_job_file(tmp_path, settings=settings, bound={OTHER: "bo-pic-1"})
    assert [x["id"] for x in json.loads(raw)["loras"]] == ["t2gloss", "bo-pic-1"]  # Ada has none
    runner, _ = generate_runner(tmp_path / "fit", settings=picture_settings(tmp_path / "fit"), bound={ACTOR: "ada-pic-1"})
    assert runner.choose(start_jobs.FIT)[0].cast == ()  # Fit takes no actor (and has none)


def test_a_picture_lora_for_another_transformer_size_is_skipped_with_the_reason(tmp_path) -> None:
    settings = picture_settings(tmp_path)
    picture_lora(settings.trained_picture_lora_dir, "ada-pic-1", ACTOR, blocks=5, width=3072, trigger="adx woman")
    raw, record = generate_job_file(tmp_path, settings=settings, bound={ACTOR: "ada-pic-1"})
    job = json.loads(raw)
    assert [x["id"] for x in job["loras"]] == ["t2gloss"] and "adx woman" not in job["views"][0]["prompt"]
    assert job["loras_skipped"] == [{"id": "ada-pic-1", "reason": "it was trained for a transformer of 5 blocks and width "
                                                                  "3072; flux2-klein-4b has 1 blocks and width 8"}]  # fmt: skip
    assert "triggers" not in record and record["loras_skipped"] == job["loras_skipped"]
    golden = json.loads((GOLDEN / "generate.job.json").read_bytes())
    assert {**job, "loras_skipped": []} == golden  # nothing else changes


def test_an_actors_picture_strength_is_kept_by_actor_and_0_fuses_nothing(tmp_path) -> None:
    from i_am_the_director_now.models import picks

    settings = picture_settings(tmp_path)
    picture_lora(settings.trained_picture_lora_dir, "ada-pic-1", ACTOR, trigger="adx woman")
    assert picks.picture_strength_key(ACTOR) == f"actor-picture-strength:{ACTOR}"
    half = {picks.PREFERENCE_KEY: {picks.picture_strength_key(ACTOR): "0.375"}}
    raw, _ = generate_job_file(tmp_path / "a", settings=settings, bound={ACTOR: "ada-pic-1"}, prefs=half)
    assert [(x["id"], x["strength"]) for x in json.loads(raw)["loras"]] == [("t2gloss", 1.0), ("ada-pic-1", 0.375)]
    zero = {picks.PREFERENCE_KEY: {picks.picture_strength_key(ACTOR): "0.0"}}
    raw, record = generate_job_file(tmp_path / "b", settings=settings, bound={ACTOR: "ada-pic-1"}, prefs=zero)
    job = json.loads(raw)
    assert [x["id"] for x in job["loras"]] == ["t2gloss"] and "adx woman" not in job["views"][0]["prompt"]
    assert job["loras_skipped"] == [{"id": "ada-pic-1", "reason": "its actor's picture strength is 0, so it fuses nothing"}]
    assert "triggers" not in record


def test_the_overrides_switch_leaves_the_picture_loras_unread(tmp_path, monkeypatch) -> None:
    from i_am_the_director_now.imagegen import actor_loras
    from i_am_the_director_now.models import overrides

    settings = picture_settings(tmp_path)
    picture_lora(settings.trained_picture_lora_dir, "ada-pic-1", ACTOR)
    monkeypatch.setenv(overrides.DISABLE_ENV, "trained")

    def never(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        raise AssertionError("a picture LoRA was read")

    monkeypatch.setattr(actor_loras, "read", never)
    raw, _ = generate_job_file(tmp_path, settings=settings, bound={ACTOR: "ada-pic-1"})
    job = json.loads(raw)
    assert [x["id"] for x in job["loras"]] == ["t2gloss"]
    assert job["loras_skipped"] == [{"id": "ada-pic-1", "reason": "the actors' picture LoRAs are ignored "
                                                                  "(IATDN_DISABLE_OVERRIDES)"}]  # fmt: skip



# --- #74: each picture LoRA's SHA-256, cached as the video LoRAs' are -----------------------------------------------


def _counting_hasher(monkeypatch) -> list:  # noqa: ANN001
    """The hash cache's hasher (``models.overrides.sha256_file``), counting the files it really reads."""
    from i_am_the_director_now.models import overrides

    hashed: list = []
    real = overrides.sha256_file

    def counting(path):  # noqa: ANN001, ANN202
        hashed.append(Path(path).name)
        return real(path)

    monkeypatch.setattr(overrides, "sha256_file", counting)
    return hashed


def test_a_picture_loras_sha256_is_cached_by_path_size_and_time_in_the_model_hash_cache(tmp_path, monkeypatch) -> None:
    from i_am_the_director_now.models.resolver import hash_cache_file

    hashed = _counting_hasher(monkeypatch)
    settings = picture_settings(tmp_path)
    file = picture_lora(settings.trained_picture_lora_dir, "ada-pic-1", ACTOR)
    raw, _ = generate_job_file(tmp_path / "a", settings=settings, bound={ACTOR: "ada-pic-1"})
    digest = hashlib.sha256(file.read_bytes()).hexdigest()
    assert json.loads(raw)["loras"][-1]["sha256"] == digest and hashed == ["ada-pic-1.safetensors"]
    cache = json.loads(hash_cache_file(settings).read_text(encoding="utf-8"))  # the video LoRAs' cache file
    assert cache["schema"] == "i-am-the-director-now.model-hashes.v1"
    assert [(v["bytes"], v["sha256"]) for k, v in cache["files"].items() if k.endswith("ada-pic-1.safetensors")] == [
        (file.stat().st_size, digest)]  # fmt: skip
    raw, _ = generate_job_file(tmp_path / "b", settings=settings, bound={ACTOR: "ada-pic-1"})
    assert json.loads(raw)["loras"][-1]["sha256"] == digest and hashed == ["ada-pic-1.safetensors"]  # not read again
    picture_lora(settings.trained_picture_lora_dir, "ada-pic-2", ACTOR, trigger="adx woman")  # another file ...
    os.replace(settings.trained_picture_lora_dir / "ada-pic-2" / "ada-pic-2.safetensors", file)  # ... in its place
    st = file.stat()
    os.utime(file, ns=(st.st_atime_ns, st.st_mtime_ns + 2_000_000_000))  # a later time, whatever the clock's tick
    raw, _ = generate_job_file(tmp_path / "c", settings=settings, bound={ACTOR: "ada-pic-1"})
    assert json.loads(raw)["loras"][-1]["sha256"] == hashlib.sha256(file.read_bytes()).hexdigest() != digest
    assert hashed == ["ada-pic-1.safetensors"] * 2


def test_a_keyframe_edit_records_its_picture_loras_sha256(tmp_path, monkeypatch) -> None:
    from i_am_the_director_now.imagegen import actor_loras

    hashed = _counting_hasher(monkeypatch)
    rig = edit_rig(tmp_path, [actor_loras.CastMember(ACTOR, "Ada", "ada-pic-1")])
    file = picture_lora(rig.maker.settings.trained_picture_lora_dir, "ada-pic-1", ACTOR)
    rig.results.put(_ok(13.3))
    outcome = rig.maker.make(rig.job(1), keep_resident=True)
    digest = hashlib.sha256(file.read_bytes()).hexdigest()
    assert rig.children[0].jobs[0]["loras"][-1]["sha256"] == digest and outcome.loras[-1]["sha256"] == digest
    assert hashed == ["ada-pic-1.safetensors"]


def test_a_picture_lora_whose_file_cannot_be_hashed_is_skipped_with_the_reason(tmp_path, monkeypatch) -> None:
    from i_am_the_director_now.models import overrides
    from i_am_the_director_now.models.formats import UNREADABLE

    def held(path):  # noqa: ANN001, ANN202
        raise PermissionError(13, "made up: the file is in use")

    monkeypatch.setattr(overrides, "sha256_file", held)
    settings = picture_settings(tmp_path)
    picture_lora(settings.trained_picture_lora_dir, "ada-pic-1", ACTOR)
    raw, _ = generate_job_file(tmp_path, settings=settings, bound={ACTOR: "ada-pic-1"})
    job = json.loads(raw)
    assert [x["id"] for x in job["loras"]] == ["t2gloss"]
    assert job["loras_skipped"] == [{"id": "ada-pic-1", "reason": UNREADABLE}]

# --- what is read, and what is refused ------------------------------------------------------------------------------


def _model(tmp_path: Path) -> detect.ImageModel:
    models = tmp_path / "models"
    fakes.image_slot(models / "downloaded", lora=False)
    return detect.scan_installed(models).models[0]


def test_only_the_bound_folders_are_read_and_their_header_must_be_the_actors(tmp_path) -> None:
    from i_am_the_director_now.imagegen import actor_loras

    model = _model(tmp_path)
    trained = tmp_path / "trained"
    picture_lora(trained, "ada-pic-1", ACTOR)
    picture_lora(trained, "not-hers", OTHER)  # trained for Bo
    picture_lora(trained, "a-video-kind", "actor_00000000000000a4", kind="style")
    (trained / "unbound-junk").mkdir()  # never listed: only a binding names a folder
    cast = [actor_loras.CastMember(ACTOR, "Ada", "ada-pic-1"),
            actor_loras.CastMember("actor_00000000000000a3", "Cy", "not-hers"),
            actor_loras.CastMember("actor_00000000000000a4", "Di", "a-video-kind"),
            actor_loras.CastMember("actor_00000000000000a5", "Ed", "gone-1"),
            actor_loras.CastMember("actor_00000000000000a6", "Fe", "..")]  # fmt: skip
    applied, skipped = actor_loras.choose(trained, model, cast, {})
    assert [(x.actor_id, x.lora.id, x.lora.role, x.trigger) for x in applied] == [
        (ACTOR, "ada-pic-1", "identity", "wrnx person")]  # fmt: skip
    assert dict(skipped) == {"..": "its id cannot name a LoRA folder",
                             "a-video-kind": "it is not an actor's picture LoRA (its header names no identity kind)",
                             "gone-1": "its file is not there any more",
                             "not-hers": "it was trained for another actor"}  # fmt: skip


def test_the_loras_are_fused_in_lora_id_order_at_most_four(tmp_path) -> None:
    from i_am_the_director_now.imagegen import actor_loras

    model = _model(tmp_path)
    trained = tmp_path / "trained"
    cast = []
    for n, name in enumerate(("e5", "b2", "d4", "a1", "c3")):
        actor = f"actor_00000000000000b{n}"
        picture_lora(trained, f"{name}-pic", actor)
        cast.append(actor_loras.CastMember(actor, name.upper(), f"{name}-pic"))
    applied, skipped = actor_loras.choose(trained, model, cast, {})
    assert [x.lora.id for x in applied] == ["a1-pic", "b2-pic", "c3-pic", "d4-pic"]
    assert skipped == (("e5-pic", actor_loras.TOO_MANY),)
    assert actor_loras.MAX_ACTORS == start_jobs.MAX_ACTORS == 4


def test_a_trigger_goes_after_each_mention_of_the_actor_else_before_the_prompt() -> None:
    from i_am_the_director_now.imagegen import actor_loras

    ada = actor_loras.ActorLora(ACTOR, "Ada", "adx woman", SimpleNamespace(id="ada-pic-1"))  # type: ignore[arg-type]
    none = actor_loras.ActorLora(OTHER, "Bo", None, SimpleNamespace(id="bo-pic-1"))  # type: ignore[arg-type]
    named, record = actor_loras.with_triggers("Ada waves. Then Ada sits.", [ada, none])
    assert named == "Ada (adx woman) waves. Then Ada (adx woman) sits."
    assert record["inserted"][0]["mentions"] == 2
    unnamed, _ = actor_loras.with_triggers("Show the same scene a few seconds later.", [ada])
    assert unnamed == "Ada (adx woman). Show the same scene a few seconds later."
    assert actor_loras.with_triggers("as typed", [none]) == ("as typed", None)


# --- keyframe edits: the scene's cast now ----------------------------------------------------------------------------


def edit_rig(tmp_path: Path, cast: list) -> StillsRig:
    rig = StillsRig(tmp_path)
    rig.cast = cast
    rig.maker._cast = lambda: list(rig.cast)
    return rig


def test_an_edit_fuses_the_scenes_cast_picture_loras_and_a_changed_cast_loads_klein_again_once(tmp_path) -> None:
    from i_am_the_director_now.imagegen import actor_loras

    rig = edit_rig(tmp_path, [actor_loras.CastMember(ACTOR, "Ada", "ada-pic-1")])
    trained = rig.maker.settings.trained_picture_lora_dir
    picture_lora(trained, "ada-pic-1", ACTOR, trigger="adx woman")
    picture_lora(trained, "bo-pic-1", OTHER, trigger="box man")
    rig.results.put(_ok(13.3))
    first = rig.maker.make(rig.job(1), keep_resident=True)
    job = rig.children[0].jobs[0]
    assert [(x["id"], x["role"], x["use"]) for x in job["loras"]] == [("t2gloss", "other", "stills"),
                                                                       ("ada-pic-1", "identity", "stills")]  # fmt: skip
    assert job["views"][0]["prompt"].startswith("Ada (adx woman). Show the same scene as in image 1 a few seconds later")
    assert first.triggers["inserted"][0]["prefix"] is True and [x["id"] for x in first.loras][-1] == "ada-pic-1"
    rig.results.put(_ok(13.3, load_s=0.0))
    rig.maker.make(rig.job(2), keep_resident=True)  # the same cast: the resident klein, no new load
    assert len(rig.children) == 1
    rig.cast = [*rig.cast, actor_loras.CastMember(OTHER, "Bo", "bo-pic-1")]  # Bo joins the scene
    rig.results.put(_ok(13.3))
    rig.maker.make(rig.job(3), keep_resident=True)
    assert len(rig.children) == 2 and not rig.children[0].alive  # loaded again, once
    assert [x["id"] for x in rig.children[1].jobs[0]["loras"]] == ["t2gloss", "ada-pic-1", "bo-pic-1"]
    assert rig.maker.released == "the LoRAs on for keyframe edits changed: klein is loaded again with them"
    rig.results.put(_ok(13.3, load_s=0.0))
    rig.maker.make(rig.job(4), keep_resident=True)
    assert len(rig.children) == 2
    # The early load takes the same set: nothing to load again.
    assert rig.maker.preload(768, 448, tmp_path / "pre").figures == {"was_resident": True}
    rig.cast = []  # the scene's cast left: klein again, without the picture LoRAs
    rig.results.put(_ok(13.3))
    rig.maker.preload(768, 448, tmp_path / "pre2")
    assert len(rig.children) == 3 and [x["id"] for x in rig.children[2].jobs[0]["loras"]] == ["t2gloss"]


def test_an_edit_for_the_next_new_scene_fuses_no_picture_lora(tmp_path) -> None:
    import dataclasses

    from i_am_the_director_now.imagegen import actor_loras

    rig = edit_rig(tmp_path, [actor_loras.CastMember(ACTOR, "Ada", "ada-pic-1")])
    picture_lora(rig.maker.settings.trained_picture_lora_dir, "ada-pic-1", ACTOR)
    rig.results.put(_ok(13.3))
    rig.maker.make(dataclasses.replace(rig.job(1), cast=()), keep_resident=True)  # what the runtime sends for it
    assert [x["id"] for x in rig.children[0].jobs[0]["loras"]] == ["t2gloss"]


def test_the_runtime_sends_the_scenes_cast_for_an_edit_in_a_scene_and_none_for_the_next_new_scene(tmp_path) -> None:
    from .test_keyframes import KeyframeRig, _edit, _scene

    rig = KeyframeRig(tmp_path)
    rig.start()
    try:
        rt = rig.runtime
        _edit(rt, "start", "she stands up", opening=True, image=rig.image)
        assert rig.stills.jobs[-1][0].cast == ()
        _scene(rig)
        _edit(rt, "last", "She stands beside the table.")
        assert rig.stills.jobs[-1][0].cast is None  # the maker asks for the scene's cast now
    finally:
        rig.runtime.close()


def test_the_scenes_cast_is_its_reference_sets_actors_by_their_labels() -> None:
    from i_am_the_director_now.application.runtime_models import ModelsMixin
    from i_am_the_director_now.imagegen import actor_loras

    rows = [{"actor_id": ACTOR, "name": "Ada Example", "image_lora_id": "ada-pic-1"},
            {"actor_id": OTHER, "name": "Bo", "image_lora_id": None},
            {"actor_id": "actor_00000000000000a3", "name": "Cy", "image_lora_id": "cy-pic"}]  # not in the scene
    refs = (SimpleNamespace(actor_id=ACTOR, label="Ada"), SimpleNamespace(actor_id=None, label="the kitchen"),
            SimpleNamespace(actor_id=OTHER, label="Bo"))  # fmt: skip
    scene = SimpleNamespace(cast=SimpleNamespace(rows=SimpleNamespace(actors=lambda: rows)), _lock=threading.RLock(),
                            snapshot=lambda: SimpleNamespace(references=refs))  # fmt: skip
    scene._actor_rows = lambda: ModelsMixin._actor_rows(scene)
    assert ModelsMixin.picture_cast(scene) == (actor_loras.CastMember(ACTOR, "Ada", "ada-pic-1"),
                                               actor_loras.CastMember(OTHER, "Bo", None))  # fmt: skip
    scene.snapshot = lambda: SimpleNamespace(references=())
    assert ModelsMixin.picture_cast(scene) == ()


# --- the binding, the strength control and Settings > Models ---------------------------------------------------------


def test_an_actor_is_given_a_picture_lora_one_actor_at_a_time(tmp_path) -> None:
    from i_am_the_director_now.cast.library import CastLibrary, CastRejected
    from i_am_the_director_now.persistence.store import MediaRoots, SqliteSceneStore

    media = tmp_path / "media"
    store = SqliteSceneStore.open(tmp_path / "state.sqlite3", MediaRoots(media / "u", media / "s", media / "p"))
    cast = CastLibrary(tmp_path / "cast", store, caption_thread=False)
    try:
        ada = cast.create_actor("Ada")["actor_id"]
        bo = cast.create_actor("Bo")["actor_id"]
        assert cast.actor_view(ada)["image_lora_id"] is None
        assert cast.bind_picture_lora(ada, "ada-pic-1")["image_lora_id"] == "ada-pic-1"
        assert cast.bind_picture_lora(bo, "ada-pic-1")["image_lora_id"] == "ada-pic-1"  # a LoRA is one actor's
        assert cast.actor_view(ada)["image_lora_id"] is None and cast.actor_view(ada)["lora_id"] is None
        assert cast.bind_picture_lora(bo, None)["image_lora_id"] is None
        with pytest.raises(CastRejected):
            cast.bind_picture_lora(ada, "..\\x")
        from i_am_the_director_now.application.runtime_bundles import actor_picture_members
        from i_am_the_director_now.imagegen import actor_loras

        cast.bind_picture_lora(ada, "ada-pic-2")
        assert actor_picture_members(store) == [actor_loras.CastMember(ada, "Ada", "ada-pic-2")]
        assert cast.update_actor(ada, name="Ada Example")["image_lora_id"] == "ada-pic-2"  # a rename keeps it
    finally:
        cast.close()
        store.close()


def test_settings_lists_each_actors_picture_lora_with_its_strength_and_the_api_sets_it(tmp_path, monkeypatch) -> None:
    from fastapi.testclient import TestClient

    from i_am_the_director_now.imagegen import actor_loras
    from i_am_the_director_now.models import picks

    from .test_models_in_use_api import BASE, ModelsRig, _component

    hashed = _counting_hasher(monkeypatch)
    rig = ModelsRig(tmp_path)
    trained = rig.site.settings.trained_picture_lora_dir
    picture_lora(trained, "ada-pic-1", ACTOR, trigger="adx woman")
    picture_lora(trained, "bo-pic-1", OTHER, blocks=5, width=3072)
    members = [actor_loras.CastMember(ACTOR, "Ada", "ada-pic-1"), actor_loras.CastMember(OTHER, "Bo", "bo-pic-1")]
    with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE) as c:
        assert c.get("/").status_code == 200
        empty = next(g for g in c.get("/api/settings/models").json()["models"]["groups"] if g["id"] == "image")
        assert empty["actor_pictures"] == {"title": "Actors' picture LoRAs", "note": "No actor has a picture LoRA yet."}
        rig.runtime.models_context.actor_pictures = lambda: list(members)
        view = c.get("/api/settings/models").json()["models"]
        image = next(g for g in view["groups"] if g["id"] == "image")
        assert image["actor_pictures"]["note"].startswith("An actor's picture LoRA is fused only into the pictures")
        ada = _component(view, "image", "lora:picture:ada-pic-1")
        assert (ada["label"], ada["state"], ada["role"], ada["source"]) == (
            "Picture LoRA ada-pic-1 (Ada's), trigger 'adx woman'", "in use", "actor picture", "trained")
        assert ada["path"].endswith("\\overrides\\image\\flux2-klein-4b\\trained\\ada-pic-1\\ada-pic-1.safetensors")
        # This rig makes no keyframe edits (its runtime has no image-edit maker): only Generate is checked (#75).
        assert ada["used_by"] == ["Generate with Ada"]
        assert not [h for h in hashed if "-pic-" in h]  # #74: Settings reads the headers only, never hashes
        control = ada["strength_control"]
        assert (control["key"], control["value"], control["source"]) == (picks.picture_strength_key(ACTOR), 1.0, "default")
        bo = _component(view, "image", "lora:picture:bo-pic-1")
        assert bo["state"] == "not used" and bo["notes"] == [
            "not used: it was trained for a transformer of 5 blocks and width 3072; flux2-klein-4b has 1 blocks and width 8"]
        r = c.put("/api/settings/lora-strength", json={"key": picks.picture_strength_key(ACTOR), "value": 0.5})
        assert r.status_code == 200
        ada = _component(r.json()["models"], "image", "lora:picture:ada-pic-1")
        assert (ada["strength_control"]["value"], ada["strength_control"]["source"]) == (0.5, "app")
        assert rig.runtime.model_picks() == {picks.picture_strength_key(ACTOR): "0.5"}
        r = c.put("/api/settings/lora-strength", json={"key": picks.picture_strength_key(ACTOR), "value": 0})
        assert _component(r.json()["models"], "image", "lora:picture:ada-pic-1")["state"] == "off"
        assert c.put("/api/settings/lora-strength", json={"key": picks.picture_strength_key(ACTOR),
                                                           "value": 10.5}).status_code == 422  # fmt: skip
        assert c.put("/api/settings/lora-strength", json={"key": "actor-picture-strength:actor_00000000000000ff",
                                                           "value": 1}).status_code == 409  # fmt: skip
        assert c.put("/api/settings/model-pick", json={"key": picks.picture_strength_key(ACTOR),
                                                        "choice": "1"}).status_code == 409  # fmt: skip
        assert c.put("/api/settings/lora-strength", json={"key": picks.picture_strength_key(ACTOR),
                                                           "value": None}).status_code == 200  # Reset  # fmt: skip
        assert rig.runtime.model_picks() == {}


def test_settings_checks_a_picture_lora_against_the_model_each_use_loads(tmp_path) -> None:
    """#75: Generate follows the image-model pick, keyframe edits take the first klein found (``still.choose_for``):
    each picture LoRA row is checked against the model each use loads, and says which use takes it and why another
    does not."""
    from i_am_the_director_now.application import models_in_use as miu
    from i_am_the_director_now.imagegen import actor_loras, still
    from i_am_the_director_now.models import picks

    from .test_models_in_use_api import ModelsRig

    rig = ModelsRig(tmp_path)
    settings = rig.site.settings
    config = dict(fakes.FLUX_CONFIG, num_layers=2)  # an override klein of another transformer size, found first
    fakes.diffusers_folder(settings.models_overrides_dir / "image", "a-klein", fakes.FLUX_INDEX, config,
                           keys=fakes.klein_transformer_keys(blocks=2))  # fmt: skip
    trained = settings.trained_picture_lora_dir
    picture_lora(trained, "ada-pic-1", ACTOR, trigger="adx woman")  # trained for klein 4B's size (1 x 8 here)
    picture_lora(trained, "bo-pic-1", OTHER, blocks=2)  # trained for a-klein's size (2 x 8)
    members = [actor_loras.CastMember(ACTOR, "Ada", "ada-pic-1"), actor_loras.CastMember(OTHER, "Bo", "bo-pic-1")]
    ctx = miu.ModelsContext(settings, frozenset(), dict, lambda p: None, None, None, {}, "gpu", {},
                            actor_pictures=lambda: list(members))  # fmt: skip
    found = detect.installed(settings)
    edits = still.choose_for(found, {})[0].model
    assert edits.id == "a-klein"  # what a keyframe edit loads, whatever the image-model pick

    def rows(chosen: dict, stills_model) -> dict:  # noqa: ANN001
        group = miu.image_group(ctx, found, chosen, stills_model)
        return {c["id"]: c for c in group["components"] if c["role"] == miu.PICTURE_ROLE}

    ada_size = "it was trained for a transformer of 1 blocks and width 8; a-klein has 2 blocks and width 8"
    bo_size = "it was trained for a transformer of 2 blocks and width 8; flux2-klein-4b has 1 blocks and width 8"
    apart = rows({"image-model": "flux2-klein-4b"}, edits)  # Generate on klein 4B, the edits on a-klein
    ada, bo = apart["lora:picture:ada-pic-1"], apart["lora:picture:bo-pic-1"]
    assert (ada["state"], ada["used_by"], ada["notes"]) == (
        "in use", ["Generate with Ada"], [f"not used for keyframe edits: {ada_size}"])  # fmt: skip
    assert ada["label"] == "Picture LoRA ada-pic-1 (Ada's), trigger 'adx woman'"
    assert (bo["state"], bo["used_by"], bo["notes"]) == (
        "in use", ["keyframe edits for scenes with Bo"], [f"not used for Generate: {bo_size}"])  # fmt: skip
    together = rows({}, edits)  # no pick: Generate takes a-klein too, one model for both
    ada, bo = together["lora:picture:ada-pic-1"], together["lora:picture:bo-pic-1"]
    assert (ada["state"], ada["used_by"], ada["notes"]) == ("not used", [], [f"not used: {ada_size}"])
    assert (bo["state"], bo["used_by"], bo["notes"]) == (
        "in use", ["Generate with Bo", "keyframe edits for scenes with Bo"], [])  # fmt: skip
    alone = rows({"image-model": "flux2-klein-4b"}, None)  # a launch without keyframe edits: Generate's model only
    assert (alone["lora:picture:ada-pic-1"]["used_by"], alone["lora:picture:ada-pic-1"]["notes"]) == (
        ["Generate with Ada"], [])  # fmt: skip
    assert alone["lora:picture:bo-pic-1"]["notes"] == [f"not used: {bo_size}"]
    zero = {"image-model": "flux2-klein-4b", picks.picture_strength_key(ACTOR): "0.0"}
    ada = rows(zero, edits)["lora:picture:ada-pic-1"]
    assert (ada["state"], ada["used_by"], ada["notes"]) == ("off", [], [miu.PICTURE_ZERO])


# --- #28: the next new scene's pictures: the cast chosen in the seed panel -------------------------------------------

UNKNOWN = "actor_00000000000000a9"  # an actor id that is not in the cast


def seed_rows() -> list[dict]:
    """Two fictional actors: Ada with a picture LoRA, Bo without (as the cast's rows read)."""
    return [{"actor_id": ACTOR, "name": "Ada Example", "image_lora_id": "ada-pic-1", "lora_id": None},
            {"actor_id": OTHER, "name": "Bo", "image_lora_id": None, "lora_id": None}]  # fmt: skip


def seed_panel_cast():  # noqa: ANN201
    """The runtime's cast with :func:`seed_rows` (nothing else of a cast is used here)."""
    from i_am_the_director_now.application.runtime_ports import CastCannot

    class SeedPanelCast(CastCannot):
        def __init__(self) -> None:
            self.rows = SimpleNamespace(actors=seed_rows)

        def close(self) -> None:
            pass

    return SeedPanelCast()


def test_an_edit_for_the_next_new_scene_fuses_the_seed_panels_cast_and_its_early_load_the_same(tmp_path) -> None:
    import dataclasses

    from i_am_the_director_now.imagegen import actor_loras

    rig = edit_rig(tmp_path, [actor_loras.CastMember(OTHER, "Bo", "bo-pic-1")])  # the current scene's cast: Bo
    trained = rig.maker.settings.trained_picture_lora_dir
    picture_lora(trained, "ada-pic-1", ACTOR, trigger="adx woman")
    picture_lora(trained, "bo-pic-1", OTHER, trigger="box man")
    seed = [actor_loras.CastMember(ACTOR, "Ada", "ada-pic-1")]  # the next new scene's, chosen in its panel
    rig.results.put(_ok(13.3))
    made = rig.maker.make(dataclasses.replace(rig.job(1), cast=seed), keep_resident=True)
    job = rig.children[0].jobs[0]
    assert [(x["id"], x["role"]) for x in job["loras"]] == [("t2gloss", "other"), ("ada-pic-1", "identity")]
    assert job["views"][0]["prompt"].startswith("Ada (adx woman). Show the same scene as in image 1")
    assert made.triggers is not None and [x["id"] for x in made.loras] == ["t2gloss", "ada-pic-1"]
    # Its early load takes the same set: the resident klein; another set (none chosen) loads it again once.
    assert rig.maker.preload(768, 448, tmp_path / "pre", cast=seed).figures == {"was_resident": True}
    rig.results.put(_ok(13.3))
    rig.maker.preload(768, 448, tmp_path / "pre2", cast=())
    assert len(rig.children) == 2 and [x["id"] for x in rig.children[1].jobs[0]["loras"]] == ["t2gloss"]
    rig.results.put(_ok(13.3))
    rig.maker.preload(768, 448, tmp_path / "pre3")  # none given: the scene's cast, as before
    assert [x["id"] for x in rig.children[2].jobs[0]["loras"]] == ["t2gloss", "bo-pic-1"]


def test_the_runtime_sends_the_seed_panels_cast_with_an_opening_edit(tmp_path) -> None:
    from i_am_the_director_now.domain.coordinator import SubmissionRejected
    from i_am_the_director_now.domain.types import NotFound
    from i_am_the_director_now.imagegen import actor_loras

    from .test_keyframes import KeyframeRig, _edit, _scene

    rig = KeyframeRig(tmp_path)
    rig.start()
    try:
        rt = rig.runtime
        _scene(rig)  # a scene now (its starting picture is the rig's placeholder, cut without a cast)
        rt.cast = seed_panel_cast()  # (with a cast a starting picture is framed: a real picture below)
        _edit(rt, "start", "she stands up", opening=True, image=rig.real, cast=[OTHER, ACTOR])
        # Read when it is made, each actor named as Generate names them (by their name), in the panel's order.
        assert rig.stills.jobs[-1][0].cast == (actor_loras.CastMember(OTHER, "Bo", None),
                                               actor_loras.CastMember(ACTOR, "Ada Example", "ada-pic-1"))  # fmt: skip
        _edit(rt, "start", "she sits down", opening=True, image=rig.real)  # none sent: none, as before
        assert rig.stills.jobs[-1][0].cast == ()
        made = len(rig.stills.jobs)
        with pytest.raises(NotFound, match="no such actor in the cast"):
            rt.start_keyframe_edit("start", "she waves", opening=True, image=rig.real, cast=[ACTOR, UNKNOWN])
        with pytest.raises(SubmissionRejected, match="next new scene"):
            rt.start_keyframe_edit("last", "She stands beside the table.", cast=[ACTOR])  # an edit in the scene
        _edit(rt, "last", "She stands beside the table.")
        assert rig.stills.jobs[-1][0].cast is None and len(rig.stills.jobs) == made + 1  # the scene's cast now
    finally:
        rig.runtime.close()


def test_a_picture_of_the_next_new_scenes_storyboard_fuses_the_seed_panels_cast(tmp_path) -> None:
    from i_am_the_director_now.domain.coordinator import SubmissionRejected
    from i_am_the_director_now.domain.types import NotFound
    from i_am_the_director_now.imagegen import actor_loras

    from .test_keyframes import SIZE as BOARD_SIZE
    from .test_storyboard_pictures import PictureRig, _made, _new_board

    rig = PictureRig(tmp_path)
    rig.start()
    try:
        rt = rig.runtime
        rt.cast = seed_panel_cast()
        _, (a, b) = _new_board(rig, "she waves", "she sits down")
        _made(rt, "new", a, cast=[ACTOR])
        assert rig.stills.jobs[-1][0].cast == (actor_loras.CastMember(ACTOR, "Ada Example", "ada-pic-1"),)
        _made(rt, "new", b)  # none sent: none, as before
        assert rig.stills.jobs[-1][0].cast == ()
        with pytest.raises(NotFound, match="no such actor in the cast"):
            rt.make_beat_picture("new", a, size=BOARD_SIZE, cast=[UNKNOWN])
        with pytest.raises(SubmissionRejected, match="next new scene"):
            rt.make_beat_picture("scene", a, cast=[ACTOR])
    finally:
        rig.runtime.close()


def test_the_next_new_scenes_early_load_takes_the_seed_panels_cast(tmp_path) -> None:
    from i_am_the_director_now.domain.types import NotFound
    from i_am_the_director_now.imagegen import actor_loras

    from .test_early_gpu_work import EarlySite, PreloadStills
    from .test_scene_runtime import SEED, TIMEOUT

    class CastPreloads(PreloadStills):
        def __init__(self, log: list) -> None:
            super().__init__(log)
            self.casts: list = []

        def preload(self, width, height, work_dir, *, cast=None):  # noqa: ANN001, ANN201
            self.casts.append(cast)
            return super().preload(width, height, work_dir)

    class CastSite(EarlySite):
        def start(self):  # noqa: ANN201
            runtime = super().start()
            runtime.stills = self.stills = CastPreloads(self.log)
            return runtime

    site = CastSite(tmp_path)
    rt = site.start()
    try:
        site.published(rt.submit_seed(site.image, SEED))  # a ready worker: klein may load beside it
        rt.cast = seed_panel_cast()
        rt.prepare_keyframe_edit((768, 448), [ACTOR])  # an edit of the next new scene opened
        rt.wait_until(lambda _snap: len(site.stills.casts) == 1, TIMEOUT)
        rt.wait_prepared(TIMEOUT)
        assert site.stills.casts == [(actor_loras.CastMember(ACTOR, "Ada Example", "ada-pic-1"),)]
        rt.prepare_keyframe_edit()  # an edit in the scene: the scene's cast, as before (the maker asks)
        rt.wait_until(lambda _snap: len(site.stills.casts) == 2, TIMEOUT)
        rt.wait_prepared(TIMEOUT)
        assert site.stills.casts[-1] is None
        with pytest.raises(NotFound, match="no such actor in the cast"):
            rt.prepare_keyframe_edit((768, 448), [UNKNOWN])
    finally:
        rt.close()


def test_the_api_takes_the_seed_panels_cast_with_a_picture_for_the_next_new_scene(tmp_path) -> None:
    import io

    from fastapi.testclient import TestClient
    from PIL import Image

    from i_am_the_director_now.imagegen import actor_loras

    from .test_api import BASE, Rig
    from .test_scene_runtime import TIMEOUT
    from .test_storyboard_pictures import EndDirector, HeldStills

    class ApiRig(Rig):
        def factory(self, settings):  # noqa: ANN001, ANN202
            runtime = super().factory(settings)
            runtime.stills = HeldStills()
            runtime.cast = seed_panel_cast()
            return runtime

    rig = ApiRig(tmp_path)
    rig.director = EndDirector()
    noisy = io.BytesIO()  # a starting picture above 64 KiB: the routes' body limit is the upload limit
    Image.frombytes("RGB", (400, 300), os.urandom(400 * 300 * 3)).save(noisy, format="PNG")
    photo = ("photo.png", noisy.getvalue(), "image/png")
    assert len(photo[1]) > 64 * 1024
    ada = (actor_loras.CastMember(ACTOR, "Ada Example", "ada-pic-1"),)

    def edit(**fields: str):  # noqa: ANN202
        parts = {"base": (None, "start"), "description": (None, "she stands up")}
        parts.update({k: (None, v) for k, v in fields.items()})
        return c.post("/api/keyframes/edit", files={**parts, "image": photo})

    with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE) as c:
        assert c.get("/").status_code == 200
        rt = rig.runtime
        sent = edit(opening="true", cast=json.dumps([ACTOR]))
        assert sent.status_code == 202, sent.text
        assert rt.wait_keyframe_job(sent.json()["id"], TIMEOUT)["state"] == "done"
        assert rt.stills.jobs[-1][0].cast == ada
        plain = edit(opening="true")  # no cast part: none, as before
        assert plain.status_code == 202 and rt.wait_keyframe_job(plain.json()["id"], TIMEOUT)["state"] == "done"
        assert rt.stills.jobs[-1][0].cast == ()
        made = len(rt.stills.jobs)
        alone = c.post("/api/keyframes/edit", files={"base": (None, "last"), "description": (None, "she waves"),
                                                     "cast": (None, json.dumps([ACTOR]))})  # fmt: skip
        assert alone.status_code == 422 and "'cast' goes with 'opening' only" in alone.text
        for bad in ("[1]", "ada", json.dumps([ACTOR, ACTOR])):
            assert edit(opening="true", cast=bad).status_code == 422, bad
        unknown = edit(opening="true", cast=json.dumps([UNKNOWN]))
        assert unknown.status_code == 404 and unknown.json()["detail"] == "no such actor in the cast"
        assert len(rt.stills.jobs) == made
        # The next new scene's storyboard picture.
        assert c.put("/api/storyboard/start", files={"image": photo}).status_code == 200
        a = c.post("/api/storyboard/beats", json={"scope": "new", "text": "she waves"}).json()["beats"][0]["id"]
        asked = c.post(f"/api/storyboard/beats/{a}/picture", json={"scope": "new", "direct": True, "cast": [ACTOR]})
        assert asked.status_code == 202, asked.text
        assert rt.wait_beat_picture(a, TIMEOUT)["state"] == "made"
        assert rt.stills.jobs[-1][0].cast == ada
        scene = c.post(f"/api/storyboard/beats/{a}/picture", json={"scope": "scene", "cast": [ACTOR]})
        assert scene.status_code == 422 and "scope 'new'" in scene.text
        twice = c.post(f"/api/storyboard/beats/{a}/picture", json={"scope": "new", "cast": [ACTOR, ACTOR]})
        assert twice.status_code == 422
        # The early load of an edit opened for it.
        assert c.put("/api/keyframes/prepare", json={"cast": [ACTOR]}).status_code == 422
        assert c.put("/api/keyframes/prepare", json={"opening": True, "cast": [ACTOR]}).status_code == 200
        assert c.put("/api/keyframes/prepare", json={"opening": True, "cast": [UNKNOWN]}).status_code == 404
