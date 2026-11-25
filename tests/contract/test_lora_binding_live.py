"""Live CPU director contract for identity LoRA binding (post-S13 I6): the real pinned llama-server.

The real runtime, coordinator and store with the real CPU director (``start_director_service`` on scratch
roots) and a fake GPU renderer that records each request: two references ("Anna", "Ben") with the starting
image, "Anna" bound to a synthetic identity LoRA declared by a manifest with a trigger (no LoRA file: binding
never reaches the GPU side), then directions with the director on and one with it off. Shows that the trigger
reaches the final prompt the worker gets for the bound subject, and how often the director's own action names
her (where the trigger is also inserted).

Runs on scratch roots (tests/windows_gpu/scratch_roots.py, the ``IATDN_STATE_ROOT`` seam) with
``IATDN_LORA_DIR`` set to a scratch LoRA slot: nothing of the Owner's configuration, data, media, logs or
LoRA slot is read or written. Opt-in, like test_references_live.py:
    .venv\\Scripts\\python.exe -I -m pytest -m director_live tests/contract/test_lora_binding_live.py

Fixtures: the two CC0 adults of tests/fixtures/images. ``IATDN_EVIDENCE_DIR=<folder>`` saves the prompts.
"""

import dataclasses
import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest
from PIL import Image

import i_am_the_director_now.domain.references as references
from i_am_the_director_now.domain.runtime import ReferenceUpload, SceneRuntime, ServiceDirector, StagedAnchor
from i_am_the_director_now.domain.types import IdentityLora
from i_am_the_director_now.media.bundle import stage_file_record, write_part_manifest
from i_am_the_director_now.models.lora import LORA_DIR_ENV, read_lora_manifest
from i_am_the_director_now.persistence.store import MediaRoots, SqliteSceneStore
from i_am_the_director_now.settings import STATE_ROOT_ENV
from i_am_the_director_now.steering.director import start_director_service

pytestmark = [pytest.mark.director_live, pytest.mark.skipif(sys.platform != "win32", reason="Windows build")]

REPO = Path(__file__).resolve().parents[2]
IMAGES = REPO / "tests" / "fixtures" / "images"
TRIGGER = "ohwx woman"
MANIFEST = f'base_model = "LTX-2.5 distilled"\nstrength = 0.8\nkind = "identity"\ntrigger = "{TRIGGER}"\n'
DIRECTIONS = ("Anna waves at Ben and smiles", "Anna picks up her cup", "Ben laughs and Anna nods")
TIMEOUT = 300.0


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # it defines dataclasses
    spec.loader.exec_module(module)
    return module


scratch_roots = _load("scratch_roots", REPO / "tests" / "windows_gpu" / "scratch_roots.py")
fakes = _load("i6_api_fakes", REPO / "tests" / "unit" / "test_api.py")


class ImageMedia(fakes.BundleMedia):
    """The fake FFmpeg work of test_api.py, but each packaged anchor is a real image (the director reads it)."""

    def package(self, request, result, direction):
        staging = self.staging_root / request.job_id
        action = staging / "action.mp4"
        Path(result.media_path).rename(action)
        anchor = staging / "anchor.png"
        with Image.open(request.conditioning[0].path) as still:  # the conditioning still, nudged, is the last frame
            frame = still.convert("RGB")
        frame.putpixel((0, 0), tuple(255 - v for v in frame.getpixel((0, 0))))
        frame.save(anchor)
        files = (stage_file_record(action, "action_video"), stage_file_record(anchor, "next_anchor"))
        ref = {"file": "anchor.png", "sha256": fakes._sha(anchor)}
        frame0 = {"frame_idx": 0, "sha256": fakes._sha(request.conditioning[0].path)}
        body = {"job_id": request.job_id, "provenance": {"conditioning": [frame0]},
                "media": {"action": {"video": {"frames": request.output_frames, "frame_rate": "24/1"}}}}  # fmt: skip
        write_part_manifest(staging, "action", files=files, anchor=ref, body=body)
        return StagedAnchor(anchor, ref["sha256"])


def test_the_bound_trigger_reaches_the_final_prompt(tmp_path, monkeypatch) -> None:
    root = tmp_path / "state"
    slot = tmp_path / "lora-slot"
    monkeypatch.setenv(STATE_ROOT_ENV, str(root.resolve()))
    monkeypatch.setenv(LORA_DIR_ENV, str(slot.resolve()))
    settings = scratch_roots.scratch_settings(root)
    (slot / "anna-v1").mkdir(parents=True)
    (slot / "anna-v1" / "manifest.toml").write_text(MANIFEST, encoding="utf-8")
    declared = read_lora_manifest(slot / "anna-v1" / "manifest.toml")  # the product's manifest parser
    lora = IdentityLora("anna-v1", declared["trigger"], None, float(declared["strength"]))

    service = start_director_service(settings)
    media = ImageMedia(settings.media_dir / "fake")
    renderer = fakes.FakeRenderer()
    store = SqliteSceneStore.open(settings.state_db_file, MediaRoots.of(media))
    runtime = SceneRuntime(director=ServiceDirector(service), renderer=renderer, media=media,
                           gpu_bundle_id=fakes.GPU, store=store, identity_loras=(lora,))  # fmt: skip
    evidence: dict = {"director": service.director.bundle_id, "lora": lora.to_json(), "segments": []}
    try:
        refs = [ReferenceUpload(IMAGES / "person_beside_table.jpg", "Anna", "subject"),
                ReferenceUpload(IMAGES / "portrait.jpg", "Ben", "subject")]  # fmt: skip
        opening = runtime.wait_for_revision(
            runtime.submit_seed(IMAGES / "person_beside_table.jpg", "they greet each other", references=refs), TIMEOUT)
        assert opening.status == "published", opening.error
        assert TRIGGER not in renderer.requests[-1].prompt  # nothing bound yet
        anna = next(r for r in runtime.references() if r.label == "Anna")
        # Since R1 a photo takes no new LoRA (a LoRA comes with its cast actor); a scene saved with an earlier build's
        # binding keeps it, which is what this exercises (put in place through the runtime's own reference writer).
        runtime._change_references("lora", lambda now: references.check_set(
            [dataclasses.replace(r, lora_id="anna-v1") if r.ref_id == anna.ref_id else r for r in now]))

        for text in DIRECTIONS:
            record = runtime.wait_for_revision(runtime.submit_instruction(text), TIMEOUT)
            assert record.status == "published", record
            prompt = renderer.requests[-1].prompt
            triggers = record.references["triggers"]
            inserted = triggers["inserted"][0]
            evidence["segments"].append({
                "instruction": text, "direction_mode": str(record.direction_mode), "prompt": prompt,
                "appearance": record.appearance, "inserted": inserted,
                "director_prompt_sha256": triggers["director_prompt_sha256"], "prompt_sha256": triggers["prompt_sha256"],
            })  # fmt: skip
            # The guarantee: verbatim in the prompt the worker gets, in Anna's labelled description when the
            # scene description carries her label, else before the prompt; never next to Ben.
            assert TRIGGER in prompt and record.resolved_prompt == prompt
            assert f"Ben ({TRIGGER})" not in prompt
            if record.appearance and "Anna: " in record.appearance:
                assert f"Anna ({TRIGGER}): " in prompt and inserted["description"] >= 1
            else:
                assert inserted["prefix"] or inserted["action"] >= 1
            assert prompt.count(f"({TRIGGER})") == inserted["description"] + inserted["action"] + inserted["already"] + (
                1 if inserted["prefix"] else 0)
            assert record.references["slots"][0]["lora"] == {"id": "anna-v1", "trigger": TRIGGER, "sha256": None,
                                                             "status": "bound"}  # fmt: skip

        typed = "Anna walks to the window"
        direct = runtime.wait_for_revision(runtime.submit_instruction(typed, direct=True), TIMEOUT)
        assert direct.status == "published" and renderer.requests[-1].prompt == typed
        evidence["direct"] = {"typed": typed, "sent": renderer.requests[-1].prompt,
                              "triggers": direct.references["triggers"]}  # fmt: skip
        named = sum(1 for s in evidence["segments"] if s["inserted"]["action"] > 0)
        evidence["action_named_anna"] = f"{named} of {len(DIRECTIONS)}"
    finally:
        runtime.close()
        service.close()
    print("\n" + json.dumps(evidence, indent=1, ensure_ascii=False))
    folder = os.environ.get("IATDN_EVIDENCE_DIR")
    if folder:
        (Path(folder) / "i6-lora-binding-live.json").write_text(json.dumps(evidence, indent=1, ensure_ascii=False),
                                                                encoding="utf-8")  # fmt: skip
