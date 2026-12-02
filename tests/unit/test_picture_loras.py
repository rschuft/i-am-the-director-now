"""W87 slice 3: picture jobs use the actors' picture LoRAs.

An actor's picture LoRA (trained for FLUX.2 [klein] 4B, ``overrides\\image\\flux2-klein-4b\\trained\\<id>\\``) is bound
by ``actors.image_lora_id`` (migration 28) and read header-only (``imagegen/actor_loras.py``). Generate fuses the
job's actors' LoRAs, a keyframe edit in a scene the LoRAs of the cast of the scene's reference set now; Fit none. Each
at its actor's picture strength (``actor-picture-strength:<actor id>``, default 1.0; 0 fuses nothing), in LoRA-id order,
after the user's plain klein LoRAs, with the triggers put in the finished prompt. With no picture LoRA the job file is
byte for byte what it was before (the golden files in ``tests/fixtures/image_jobs``). Every file is a tiny synthetic
one of a fictional actor; no GPU.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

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
