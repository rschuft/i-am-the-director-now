"""Reference sheets, the backend (post-S13 L1c): image-model detection, the view recipe, the pose guides and the job."""

from __future__ import annotations

import hashlib
import importlib.util

import sys
import threading
import time
from pathlib import Path

import pytest
from PIL import Image

from i_am_the_director_now.cast import geometry as geo
from i_am_the_director_now.imagegen import detect, jobs, poses, recipe, sources
from i_am_the_director_now.settings import Settings

_spec = importlib.util.spec_from_file_location("imagegen_fakes", Path(__file__).with_name("imagegen_fakes.py"))
fakes = importlib.util.module_from_spec(_spec)
sys.modules["imagegen_fakes"] = fakes
_spec.loader.exec_module(fakes)


# --- detection -----------------------------------------------------------------------------------------------


def test_detects_both_families_and_the_camera_angle_lora_with_their_revisions(tmp_path) -> None:
    found = detect.scan(fakes.image_slot(tmp_path))
    assert [(m.id, m.family, m.layout, m.pipeline) for m in found.models] == [
        ("flux2-klein-4b", "flux2-klein", "diffusers", "Flux2KleinPipeline"),
        ("qwen-image-edit-2511", "qwen-image-edit", "diffusers", "QwenImageEditPlusPipeline"),
    ]
    assert found.models[1].revision == fakes.COMMIT and "model_index.json _class_name" in found.models[1].evidence
    (lora,) = found.loras
    assert (lora.id, lora.family, lora.role, lora.rank, lora.alpha, lora.sha256) == (
        "qwen-angles", "qwen-image-edit", detect.CAMERA_ANGLES, 2, 2.0, fakes.LFS_SHA)
    assert found.rejected == ()
    chosen = found.choose(recipe.PREFERRED_FAMILIES)  # the L1c rule (addendum A1): Qwen first
    assert (chosen.model.id, chosen.angle.id, chosen.fast) == ("qwen-image-edit-2511", "qwen-angles", None)
    chosen = found.choose(["flux2-klein"])
    assert (chosen.model.id, chosen.angle, chosen.fast) == ("flux2-klein-4b", None, None)
    assert "qwen-angles" in detect.summary(found)


def test_an_empty_or_absent_slot_offers_nothing(tmp_path) -> None:
    assert detect.scan(tmp_path / "image").choose(recipe.PREFERRED_FAMILIES) is None
    (tmp_path / "image").mkdir()
    found = detect.scan(tmp_path / "image")
    assert found.models == () and found.note == "no usable image model is installed"


def test_unsupported_pipelines_partial_downloads_and_loose_files_are_refused_with_the_reason(tmp_path) -> None:
    slot = tmp_path / "image"
    fakes.diffusers_folder(slot, "t2i", {**fakes.QWEN_INDEX, "_class_name": "QwenImagePipeline"}, fakes.QWEN_CONFIG)
    partial = fakes.diffusers_folder(slot, "partial", fakes.QWEN_INDEX, fakes.QWEN_CONFIG)
    (partial / "text_encoder" / "model-00001.safetensors.incomplete").write_bytes(b"x")
    (slot / "loose.safetensors").write_bytes(b"x")
    found = detect.scan(slot)
    reasons = {r.id: r.reason for r in found.rejected}
    assert "QwenImagePipeline is not one the app can run" in reasons["t2i"]
    assert "unfinished download" in reasons["partial"]
    assert "its own folder" in reasons["loose.safetensors"]
    assert found.models == ()


def test_a_lora_without_a_camera_angle_card_is_detected_but_not_chosen_and_kohya_files_are_refused(tmp_path) -> None:
    slot = fakes.image_slot(tmp_path, flux=False, lora=False)
    fakes.camera_lora(slot, "style", readme="---\ntags:\n  - lora\n  - style\n---\n")
    fakes.camera_lora(slot, "kohya", kohya=True)
    found = detect.scan(slot)
    assert [(x.id, x.role) for x in found.loras] == [("style", detect.OTHER_ROLE)]
    assert found.choose(recipe.PREFERRED_FAMILIES).angle is None
    assert "format the app does not fuse" in {r.id: r.reason for r in found.rejected}["kohya"]


def test_a_single_transformer_file_pairs_with_a_folder_of_its_size_and_the_manifest_overrides(tmp_path) -> None:
    slot = fakes.image_slot(tmp_path, flux=False, lora=False)
    keys = {f"model.diffusion_model.{k}": v for k, v in fakes.qwen_transformer_keys().items()}
    fakes.write_safetensors(slot / "qwen-single" / "qwen_edit_bf16.safetensors", keys)
    fakes.write_safetensors(slot / "qwen-big" / "big.safetensors", fakes.qwen_transformer_keys(blocks=3))
    found = detect.scan(slot)
    single = next(m for m in found.models if m.id == "qwen-single")
    assert (single.layout, single.pairs, single.pipeline) == ("single-file", "qwen-image-edit-2511", "QwenImageEditPlusPipeline")
    assert single.components.endswith("qwen-image-edit-2511") and "2 blocks, width 8" in single.evidence
    assert "no Qwen-Image-Edit (2509 / 2511) diffusers folder here has a transformer of its size (3 blocks" in \
        {r.id: r.reason for r in found.rejected}["qwen-big"]  # fmt: skip
    (slot / "qwen-single" / detect.MANIFEST_NAME).write_text('components = "nope"\n', encoding="utf-8")
    (slot / "qwen-big" / detect.MANIFEST_NAME).write_text('colour = "red"\n', encoding="utf-8")
    reasons = {r.id: r.reason for r in detect.scan(slot).rejected}
    assert "components 'nope' is not a Qwen-Image-Edit" in reasons["qwen-single"]
    assert "unknown key(s) colour" in reasons["qwen-big"]


def test_a_single_file_without_a_folder_of_its_family_or_in_fp8_is_refused(tmp_path) -> None:
    slot = tmp_path / "image"
    fakes.write_safetensors(slot / "alone" / "t.safetensors", fakes.qwen_transformer_keys())
    fp8 = {k: ("F8_E4M3", v[1]) for k, v in fakes.qwen_transformer_keys().items()}
    fakes.write_safetensors(slot / "fp8" / "t.safetensors", fp8)
    reasons = {r.id: r.reason for r in detect.scan(slot).rejected}
    assert "needs a Qwen-Image-Edit (2509 / 2511) diffusers folder" in reasons["alone"]
    assert "F8_E4M3 weights" in reasons["fp8"]


def test_the_image_folder_is_a_known_overrides_folder(tmp_path) -> None:
    from i_am_the_director_now.models.overrides import unknown_entries

    (tmp_path / "image").mkdir()
    (tmp_path / "vae").mkdir()
    assert [r.slot for r in unknown_entries(tmp_path)] == ["vae"]


# --- the recipe ----------------------------------------------------------------------------------------------


def test_qwen_with_the_camera_angle_lora_uses_its_prompts_and_no_pose_guide() -> None:
    plan = recipe.plan_view("three_quarter", "qwen-image-edit", ["head.png", "body.png"], "pose.png", angle_lora=True)
    assert plan.prompt.startswith("<sks> front-right quarter view eye-level shot wide shot. A character reference photo")
    assert "Picture 1 and Picture 2" in plan.prompt and "mannequin" not in plan.prompt
    assert (plan.guide, plan.identity, plan.steps, plan.true_cfg, plan.negative) == (None, ("head.png", "body.png"), 40, 4.0, " ")
    assert (plan.width, plan.height, plan.seed) == (704, 1408, recipe.BASE_SEED + 2)


def test_without_the_lora_qwen_and_always_flux_send_the_pose_guide_last() -> None:
    qwen = recipe.plan_view("face", "qwen-image-edit", ["head.png"], "pose.png", angle_lora=False)
    assert qwen.guide == "pose.png" and "<sks>" not in qwen.prompt and "grey mannequin in Picture 2" in qwen.prompt
    flux = recipe.plan_view("back", "flux2-klein", ["a.png", "b.png", "c.png"], "pose.png", angle_lora=False, attempt=2)
    assert flux.identity == ("a.png", "b.png") and flux.guide == "pose.png"
    assert "image 1 and image 2" in flux.prompt and "grey mannequin in image 3" in flux.prompt
    assert (flux.steps, flux.guidance, flux.true_cfg, flux.seed) == (4, 1.0, None, recipe.BASE_SEED + 4 + 2 * recipe.REDO_STRIDE)
    with pytest.raises(ValueError, match="at least one"):
        recipe.plan_view("back", "flux2-klein", [], "pose.png", angle_lora=False)


def test_pose_guides_are_deterministic_at_the_view_sizes(tmp_path) -> None:
    first = poses.write_guides(tmp_path / "a")
    second = poses.write_guides(tmp_path / "b")
    for kind in recipe.VIEWS:
        assert first[kind].read_bytes() == second[kind].read_bytes()
        with Image.open(first[kind]) as image:
            assert image.size == recipe.SIZES[kind]
            assert image.getpixel((2, 2)) == recipe.BACKGROUND
    digests = {hashlib.sha256(first[k].read_bytes()).hexdigest() for k in recipe.VIEWS}
    assert len(digests) == len(recipe.VIEWS)


# --- the job -------------------------------------------------------------------------------------------------


class Sink:
    """The sheet store as the job sees it (in memory)."""

    def __init__(self, root: Path, crops: int = 2) -> None:
        self.root = root
        self.saved: list[tuple[str, str, dict]] = []
        self.files: dict[str, bytes] = {}
        self.attempt: dict[str, int] = {}
        self._sources = []
        for n, kind in enumerate(["face", "full"][:crops]):  # post-S13 C2b: the stored photo, its box and its face
            path = root / f"photo{n}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (448, 768), (100 + n, 80, 70)).save(path)
            face = geo.Face(174, 100, 100, 120, 0.95) if kind == "face" else geo.Face(204, 60, 40, 48, 0.93)
            self._sources.append(sources.SourcePhoto(f"photo_{n:016x}", n, kind, path, geo.Box(0, 0, 448, 768), face))

    def actor_name(self, actor_id):
        if actor_id != "actor_0000000000000001":
            raise KeyError(actor_id)
        return "Ada"

    def sources(self, actor_id):
        return list(self._sources)

    def attempts(self, actor_id):
        return dict(self.attempt)

    def save_view(self, actor_id, kind, png, record):
        self.saved.append((actor_id, kind, record))
        self.files[kind] = Path(png).read_bytes()
        self.attempt[kind] = record["attempt"]

    def actor_folder(self, actor_id):
        return self.root / actor_id


ACTOR = "actor_0000000000000001"


def _runner(tmp_path, *, script=fakes.renders_all, gate=None, host=None, sink=None, slot_kw=None, seen=None):
    slot = fakes.image_slot(tmp_path / "models", **(slot_kw or {}))
    settings = Settings(Path(__file__).resolve().parents[2])
    settings = type("S", (), {"venv_dir": settings.venv_dir, "logs_dir": tmp_path / "logs",
                              "models_overrides_dir": slot.parent})()  # fmt: skip
    sink = sink or Sink(tmp_path / "cast")
    host = host or fakes.Host()
    runner = fakes.original_photos(jobs.SheetRunner(settings, sink, host, spawn=fakes.spawner(script, gate, seen),
                                                    poll_s=0.01, cutout_installed=fakes.no_cutout_model,
                                                    cutout_model=fakes.no_cutout_state))  # fmt: skip
    return runner, sink, host


def _wait(runner, timeout=10.0):
    deadline = time.monotonic() + timeout
    while runner.running and time.monotonic() < deadline:
        threading.Event().wait(0.01)
    assert not runner.running


def test_make_renders_every_view_with_the_installed_family_and_stores_each_with_its_record(tmp_path) -> None:
    seen = []
    runner, sink, host = _runner(tmp_path, seen=seen, slot_kw={"flux": False})  # Qwen and its camera-angle LoRA
    started = runner.start(ACTOR)
    assert started["kinds"] == list(recipe.VIEWS) and started["running"]
    _wait(runner)
    last = runner.view()["last"][ACTOR]
    assert last["state"] == "done" and last["done"] == list(recipe.VIEWS)
    assert last["message"].startswith("5 view(s) made with qwen-image-edit-2511")
    assert host.calls == ["pause", "stop", "restart", "resume"]
    assert [k for _, k, _ in sink.saved] == list(recipe.VIEWS)
    record = sink.saved[1][2]
    assert record["model"] == {"id": "qwen-image-edit-2511", "family": "qwen-image-edit", "layout": "diffusers",
                               "revision": fakes.COMMIT, "pipeline": "QwenImageEditPlusPipeline"}
    assert [(x["id"], x["role"], x["strength"]) for x in record["loras"]] == [("qwen-angles", "camera-angles", 0.9)]
    assert record["seed"] == recipe.BASE_SEED + 1 and record["attempt"] == 0 and record["pose_guide"] is False
    assert record["prompt"].startswith("<sks> front view eye-level shot wide shot.")
    assert record["identity_inputs"] == 2 and record["seconds"] == 2.5
    job = seen[0].job
    assert job["family"] == "qwen-image-edit" and job["headroom_gib"] == jobs.HEADROOM_GIB
    assert [len(v["images"]) for v in job["views"]] == [2] * 5  # the LoRA's recipe sends no pose guide
    assert seen[0].args[1:4] == ["-I", "-m", "i_am_the_director_now.imagegen.driver"]
    assert not (sink.actor_folder(ACTOR) / jobs.JOBS_DIR / started["job_id"]).exists()  # the job folder is removed


def test_lightning_loras_are_detected_as_fast_sampling_with_their_steps(tmp_path) -> None:
    slot = fakes.image_slot(tmp_path, flux=False, lightning=True)
    found = detect.scan(slot)
    fast = [x for x in found.loras if x.role == detect.FAST_SAMPLING]
    assert [(x.id, x.steps, x.rank, x.revision) for x in fast] == [
        ("qwen-lightning/Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16", 4, 4, "107d238d68b8387e32843d0b4a2e24ceb0d3ad86"),
        ("qwen-lightning/Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16", 8, 4, "107d238d68b8387e32843d0b4a2e24ceb0d3ad86"),
    ]
    assert all(x.family == "qwen-image-edit" and "(from the file name)" in x.evidence for x in fast)
    assert found.rejected == ()
    assert found.choose(recipe.PREFERRED_FAMILIES, ()).fast is None  # full steps unless the rule picks one
    chosen = found.choose(recipe.PREFERRED_FAMILIES, (8, 4))
    assert (chosen.angle.id, chosen.fast.steps) == ("qwen-angles", 8)
    assert found.choose(recipe.PREFERRED_FAMILIES, (16, 4)).fast.steps == 4
    assert found.choose(recipe.PREFERRED_FAMILIES, recipe.FAST_STEPS).fast.steps == 8  # L2 (supervisor): Lightning-8
    only4 = fakes.image_slot(tmp_path / "only4", flux=False)
    fakes.lightning_loras(only4, files=(fakes.LIGHTNING_FILES[0],))
    assert detect.scan(only4).choose(recipe.PREFERRED_FAMILIES, recipe.FAST_STEPS).fast.steps == 4
    assert "fast-sampling, 8 steps" in detect.summary(found)


def test_step_metadata_wins_over_the_name_and_the_manifest_over_both(tmp_path) -> None:
    slot = tmp_path / "image"
    fakes.lightning_loras(slot, "meta", files=("turbo-lora-8steps",), metadata={"num_inference_steps": "6"})
    fakes.lightning_loras(slot, "plain", files=("some-style-lora",))
    fakes.lightning_loras(slot, "manifest", files=("Lightning-4steps",))
    (slot / "manifest" / detect.MANIFEST_NAME).write_text("steps = 2\n", encoding="utf-8")
    loras = {x.id: x for x in detect.scan(slot).loras}
    assert (loras["meta"].role, loras["meta"].steps) == (detect.FAST_SAMPLING, 6)
    assert "header metadata num_inference_steps" in loras["meta"].evidence
    assert (loras["plain"].role, loras["plain"].steps) == (detect.OTHER_ROLE, None)  # no distillation word, no steps
    assert (loras["manifest"].role, loras["manifest"].steps) == (detect.FAST_SAMPLING, 2)


def test_a_fast_plan_uses_the_lora_steps_and_no_true_cfg() -> None:
    plan = recipe.plan_view("front", "qwen-image-edit", ["head.png"], "pose.png", angle_lora=True, fast_steps=8)
    full = recipe.plan_view("front", "qwen-image-edit", ["head.png"], "pose.png", angle_lora=True)
    assert (plan.steps, plan.true_cfg, plan.negative) == (8, 1.0, None)
    assert (plan.prompt, plan.seed, plan.width, plan.height) == (full.prompt, full.seed, full.width, full.height)
    summary = recipe.recipe_summary("qwen-image-edit", True, 4)
    assert summary["steps"] == 4 and summary["fast_sampling"]["scheduler"]["time_shift_type"] == "exponential"
    assert recipe.recipe_summary("qwen-image-edit", True)["fast_sampling"] is None


def test_the_job_fuses_both_loras_and_sends_the_lightning_scheduler(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(recipe, "FAST_STEPS", (8, 4))
    seen = []
    runner, sink, _ = _runner(tmp_path, seen=seen, slot_kw={"flux": False, "lightning": True})
    runner.start(ACTOR, ["front"])
    _wait(runner)
    job = seen[0].job
    assert [(x["role"], x["strength"], x["steps"]) for x in job["loras"]] == [("camera-angles", 0.9, None),
                                                                               ("fast-sampling", 1.0, 8)]
    assert job["scheduler"] == recipe.LIGHTNING_SCHEDULER and job["views"][0]["steps"] == 8
    assert job["views"][0]["true_cfg"] == 1.0 and job["views"][0]["negative"] is None
    record = sink.saved[0][2]
    assert record["steps"] == 8 and record["recipe"]["fast_sampling"]["steps"] == 8
    assert runner.view()["model"]["fast"]["steps"] == 8


def test_a_redo_renders_one_view_with_the_next_seed(tmp_path) -> None:
    runner, sink, _ = _runner(tmp_path, slot_kw={"qwen": False, "lora": False})
    sink.attempt = {"side": 0, "back": 1}
    runner.start(ACTOR, ["back"])
    _wait(runner)
    ((_, kind, record),) = sink.saved
    assert kind == "back" and record["attempt"] == 2
    assert record["seed"] == recipe.seed_for("back", 2) and record["model"]["family"] == "flux2-klein"
    assert record["pose_guide"] is True and "image 3" in record["prompt"]


def test_a_failed_render_keeps_the_views_made_and_reports_the_reason(tmp_path) -> None:
    runner, sink, host = _runner(tmp_path, script=fakes.fails_after_first)
    runner.start(ACTOR)
    _wait(runner)
    last = runner.view()["last"][ACTOR]
    assert last["state"] == "failed" and "CUDA out of memory" in last["message"] and "imagegen.log" in last["message"]
    assert [k for _, k, _ in sink.saved] == ["face"]
    assert host.calls == ["pause", "stop", "restart", "resume"]


def test_cancel_kills_the_render_and_resumes_rendering(tmp_path) -> None:
    gate = threading.Event()
    seen = []
    runner, sink, host = _runner(tmp_path, gate=gate, seen=seen)
    runner.start(ACTOR)
    deadline = time.monotonic() + 10
    while (not sink.saved) and time.monotonic() < deadline:
        threading.Event().wait(0.01)
    view = runner.view()
    assert view["running"]["state"] == "rendering" and view["running"]["rendering_paused"]
    assert "Ada's reference sheet" in view["paused_note"]
    runner.cancel()
    _wait(runner)
    assert seen[0].killed and runner.view()["last"][ACTOR]["state"] == "cancelled"
    assert [k for _, k, _ in sink.saved] == ["face"] and host.calls[-1] == "resume"


def test_start_is_refused_without_a_model_crops_or_a_free_gpu(tmp_path) -> None:
    runner, _, _ = _runner(tmp_path / "a", slot_kw={"qwen": False, "flux": False})
    with pytest.raises(jobs.SheetRejected, match="No image model is installed"):
        runner.start(ACTOR)
    assert runner.view()["note"] == jobs.NO_MODEL and not runner.view()["available"]
    runner, _, _ = _runner(tmp_path / "b", sink=Sink(tmp_path / "b" / "cast", crops=0))
    with pytest.raises(jobs.SheetRejected, match="add a photo"):
        runner.start(ACTOR)
    runner, _, _ = _runner(tmp_path / "c", host=fakes.Host(busy="a LoRA is training"))
    with pytest.raises(jobs.SheetRejected, match="a LoRA is training"):
        runner.start(ACTOR)
    with pytest.raises(KeyError):
        runner.start("actor_ffffffffffffffff")
    with pytest.raises(jobs.SheetRejected, match="a view is one of"):
        runner.start(ACTOR, ["left"])


def test_doctor_reports_the_image_models_like_loras(tmp_path) -> None:
    from i_am_the_director_now import doctor

    class Ctx:
        settings = type("S", (), {"models_overrides_dir": tmp_path / "overrides"})()

    check = doctor.check_image_models(Ctx())
    assert check.status == doctor.WARN and "cannot make reference sheets" in check.detail
    fakes.image_slot(tmp_path / "overrides")  # the LoRA folder directly in image\ (an old layout): used, flagged
    check = doctor.check_image_models(Ctx())
    assert check.status == doctor.WARN
    assert "sheets use qwen-image-edit-2511 with LoRA qwen-angles" in check.detail and "flux2-klein-4b" in check.detail
    assert (r".local\models\overrides\image\qwen-angles -> "
            r".local\models\overrides\image\qwen-image-edit-2511\lora\qwen-angles") in check.detail
    assert (r"move .local\models\overrides\image\qwen-angles to "
            r".local\models\overrides\image\qwen-image-edit-2511\lora\qwen-angles") in check.fix
    fakes.move_to_new_layout(tmp_path)
    check = doctor.check_image_models(Ctx())
    assert check.status == doctor.OK and "sheets use qwen-image-edit-2511 with LoRA qwen-angles" in check.detail


def test_the_driver_maps_a_peft_lora_to_transformer_weights(tmp_path) -> None:
    from i_am_the_director_now.imagegen import driver

    folder = fakes.camera_lora(tmp_path, "l")
    deltas = driver.lora_deltas(str(folder / "l.safetensors"), 0.9, 2.0)
    assert sorted(deltas) == ["transformer_blocks.0.attn.to_q.weight", "transformer_blocks.0.img_mod.1.weight"]
    a, b, scale = deltas["transformer_blocks.0.attn.to_q.weight"]
    assert tuple(a.shape) == (2, 8) and tuple(b.shape) == (8, 2) and scale == pytest.approx(0.9)
    fast = fakes.lightning_loras(tmp_path, "f", files=("x-Lightning-4steps",))
    deltas = driver.lora_deltas(str(fast / "x-Lightning-4steps.safetensors"), 1.0, None)
    assert sorted(deltas) == ["transformer_blocks.0.attn.to_q.weight", "transformer_blocks.0.img_mlp.net.2.weight"]
    a, b, scale = deltas["transformer_blocks.0.img_mlp.net.2.weight"]
    assert tuple(a.shape) == (4, 8) and tuple(b.shape) == (8, 4) and scale == 0.0  # the fake's alpha bytes are zero


def test_the_imagegen_modules_the_app_imports_do_not_import_torch() -> None:
    import subprocess

    code = ("import sys, i_am_the_director_now.imagegen.jobs, i_am_the_director_now.imagegen.detect; "
            "print(any(m in sys.modules for m in ('torch', 'diffusers')))")  # fmt: skip
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, check=True,
                         creationflags=0x08000000)  # fmt: skip
    assert out.stdout.strip() == "False"



