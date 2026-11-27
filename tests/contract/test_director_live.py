"""Live CPU director contract: the real pinned llama-server with the verified Gemma bundle.

The director the product starts: ``start_director_service`` selects the effective bundle, so a
director override in ``.local\\models\\overrides\\director`` that passes its checks is the one tested
(``test_startup_status`` names the source).

Opt-in (needs the director bundle from ``bootstrap.ps1 -Models``):
    .venv\\Scripts\\python.exe -I -m pytest -m director_live tests/contract/test_director_live.py

Uses the CC0 fixtures in tests/fixtures/images. Runs on scratch roots (tests/windows_gpu/scratch_roots.py):
the prompts are the shipped defaults, the server log is a scratch file, and prompt-edit checks use a
temporary prompt file; nothing of the Owner's configuration, data, media or logs is read or written.
"""

import importlib.util
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from i_am_the_director_now.steering.director import (
    ENHANCEMENT_FAILED,
    AnchorRef,
    Director,
    DirectorService,
    asks_for_camera_move,
    compose_prompt,
    is_paraphrased_description,
    start_director_service,
)
from i_am_the_director_now.steering.prompt_loader import PromptLoader
from i_am_the_director_now.steering.scene_context import MAX_APPEARANCE_CHARS, SceneContext

pytestmark = [pytest.mark.director_live, pytest.mark.skipif(sys.platform != "win32", reason="Windows build")]

REPO = Path(__file__).resolve().parents[2]
IMAGES = Path(__file__).resolve().parents[1] / "fixtures" / "images"
TABLE = IMAGES / "person_beside_table.jpg"
PORTRAIT = IMAGES / "portrait.jpg"
NO_WINDOW = 0x08000000


def _pid_alive(pid: int) -> bool:
    out = subprocess.run(
        ["tasklist", "/FI", f"PID eq {pid}", "/NH", "/FO", "CSV"],
        capture_output=True, text=True, creationflags=NO_WINDOW, check=True,
    ).stdout  # fmt: skip
    return f'"{pid}"' in out


def _scratch(root: Path):
    spec = importlib.util.spec_from_file_location("scratch_roots", REPO / "tests" / "windows_gpu" / "scratch_roots.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.scratch_settings(root)


@pytest.fixture(scope="module")
def service(tmp_path_factory):
    svc = start_director_service(_scratch(tmp_path_factory.mktemp("roots")))
    pid = svc.server.pid
    try:
        yield svc
    finally:
        svc.close()
    assert not _pid_alive(pid), "llama-server survived shutdown"


class Recorder:
    """Wraps the real transport to observe the exact payload sent."""

    def __init__(self, inner) -> None:
        self.inner, self.payloads = inner, []

    def chat(self, payload, timeout_s):
        self.payloads.append(payload)
        return self.inner.chat(payload, timeout_s)


def test_startup_status(service: DirectorService) -> None:
    status = service.status()
    print(f"\ndirector {status.bundle_id} source={status.bundle_source} fallback={status.fallback_reason!r}")
    assert status.multimodal_validated and status.server_alive
    assert status.model_id == status.bundle_id and status.bundle_id.startswith("director@")
    assert status.ctx_size == 8192 and 2 <= status.threads <= 8
    assert len(status.prompt_revision) == 64


def test_continuation_and_opening_share_one_resident_server(service: DirectorService) -> None:
    sha = service.prompts.current().sha256
    ctx = SceneContext(epoch=1, context_revision=1, anchor_revision=0)
    cont = service.director.resolve_direction(AnchorRef("anchor_0000", TABLE, 0), "set the table", ctx, sha)
    opening = service.director.resolve_opening(PORTRAIT, "he smiles and slowly turns his head toward the window", sha)
    for result in (cont, opening):
        assert result.enhanced, result.failure_reason
        assert result.action != result.original_text and 5 <= len(result.action.split()) <= 250
        # Each scene's first request writes its appearance anchor from the image; the prompt is the
        # anchor verbatim followed by the action.
        assert result.appearance_origin == "observed" and 5 <= len(result.appearance) <= MAX_APPEARANCE_CHARS
        # Post-S13 W1: the action, then the application's constant sentences (camera, closing shot).
        assert result.prompt.startswith(compose_prompt(result.appearance, result.action))
        assert result.prompt.endswith(".") and "A lingering shot holds on" in result.prompt[len(result.appearance):]
        assert result.prompt.count(result.appearance) == 1  # never repeated by the action
        assert isinstance(result.appearance_people, int) and not LABEL_RE.search(result.prompt), result.prompt
        print(f"\n{result.mode}: {result.prompt}")
    assert cont.original_text == "set the table"
    # The action may name the table as the anchor does ("wooden surface") rather than "table".
    assert any(word in cont.prompt.lower() for word in ("table", "plate", "cutlery", "place")), cont.prompt
    assert "window" in opening.prompt.lower() and opening.source.image_role == "upload"
    assert cont.server_pid == opening.server_pid == service.server.pid


def test_cpu_only(service: DirectorService) -> None:
    log = "\n".join(service.server.log_tail()).lower()
    assert "loaded multimodal model" in log
    for marker in ("cuda", "vulkan", "offloaded", "gpu"):
        assert marker not in log
    smi = shutil.which("nvidia-smi")
    if smi:
        apps = subprocess.run(
            [smi, "--query-compute-apps=pid", "--format=csv,noheader"],
            capture_output=True, text=True, creationflags=NO_WINDOW, check=False,
        ).stdout.split()  # fmt: skip
        assert str(service.server.pid) not in apps


def test_prompt_edit_applies_to_next_request(service: DirectorService, tmp_path: Path) -> None:
    prompts = PromptLoader(service.prompts.default.source, tmp_path / "director.system.md")
    recorder = Recorder(service.server)
    director = Director(recorder, prompts, service.director.bundle_id)
    first = prompts.current()
    prompts.active_path.write_text(first.text + "\nWrite the prompt in at most two sentences.", encoding="utf-8")
    second = prompts.current()
    assert second.sha256 != first.sha256
    result = director.resolve_direction(AnchorRef("a", TABLE, 0), "set the table", SceneContext(), second.sha256)
    assert result.source.system_prompt_sha256 == second.sha256
    assert recorder.payloads[-1]["messages"][0]["content"].startswith(second.text)


def test_timeout_returns_literal_and_service_survives(service: DirectorService) -> None:
    sha = service.prompts.current().sha256
    pid = service.server.pid
    result = service.director.resolve_direction(
        AnchorRef("a", TABLE, 0), "set the table", SceneContext(), sha, timeout_s=0.05
    )
    assert result.diagnostic == ENHANCEMENT_FAILED and result.failure_reason == "timeout"
    assert result.prompt == "set the table" and not result.enhanced
    assert service.server.alive and service.server.pid == pid
    after = service.director.resolve_opening(PORTRAIT, "he smiles", sha)
    assert after.enhanced and after.server_pid == pid


# --- post-S13 D5c regressions: camera requests, newcomers, paraphrased description ------------
# Neutral directions written for these tests. Sampling is temperature 1.0, so each case runs a few
# fixed seeds; what the guard guarantees is checked on every sample, what the model must do on most.

SEEDS = (11, 12, 13)
# Post-S13 W1: no label of the description reply or of a typed line ever reaches the LTX text.
LABEL_RE = re.compile(
    r"\b(?:people|place|person\s*\d+|new person|changed look|changed light|updated appearance)\s*:",
    re.I,
)


class Seeded:
    def __init__(self, inner) -> None:
        self.inner, self.seed = inner, 0

    def chat(self, payload, timeout_s):
        return self.inner.chat({**payload, "seed": self.seed}, timeout_s)


# Fixed descriptions of the two CC0 fixtures (written for these tests, as the director would).
LOOKS = {
    TABLE: "One woman sits behind a round wooden table in a dim cafe, shown from the waist up. She has long dark "
           "hair and wears a light grey hooded parka. Empty chairs and a wooden railing fill the dark background.",
    PORTRAIT: "One man fills the frame, showing only his face. He has a full white beard and a moustache and wears "
              "glasses. The background is plain and light.",
}


def _samples(service: DirectorService, image: Path, direction: str) -> list:
    transport = Seeded(service.server)
    director = Director(transport, service.prompts, service.director.bundle_id)
    sha = service.prompts.current().sha256
    look = LOOKS[image]
    ctx = SceneContext(epoch=1, context_revision=2, anchor_revision=1, appearance=look, appearance_origin="observed",
                       appearance_revision=1)  # fmt: skip
    results = []
    for seed in SEEDS:
        transport.seed = seed
        result = director.resolve_direction(AnchorRef("a1", image, 1), direction, ctx, sha)
        assert not LABEL_RE.search(result.prompt), result.prompt  # no label ever reaches LTX
        assert not any(is_paraphrased_description(s, look) for s in result.action.split(". "))
        print(f"\n[{seed}] {result.appearance_origin}: {result.prompt}")
        results.append(result)
    return results


def test_a_requested_camera_move_replaces_the_static_camera(service: DirectorService) -> None:
    results = _samples(service, TABLE, "The camera pulls back a little to show the whole room")
    for r in results:
        assert r.enhanced, r.failure_reason
        assert "static frame" not in r.action.lower() and "framing stays" not in r.action.lower()
    assert sum(asks_for_camera_move(r.action) for r in results) >= 2  # the move itself is written


def test_a_newcomer_is_added_to_the_description_and_acts_as_directed(service: DirectorService) -> None:
    results = _samples(service, TABLE, "A second person walks in and nudges the first one out of the frame")
    assert sum(r.appearance_origin == "requested" for r in results) >= 2
    for r in results:
        if r.enhanced:  # the one who was there never pushes the newcomer
            assert not re.search(r"\b(?:pushes|nudges|shoves)\s+the\s+(?:second|new|other)\b", r.action, re.I), r.action


def test_a_clothing_change_is_carried_out_in_the_prompt(service: DirectorService) -> None:
    results = _samples(service, PORTRAIT, "he puts on a bright red scarf")
    for r in results:
        assert "scarf" in r.prompt.lower()  # the change is in the action (or the literal words on fallback)
    # Whether the small director ALSO writes the "Changed look:" line (post-S13 W1; before it, a whole "Updated
    # appearance" section, 3 of 3 then 0 of 3 in two runs on 2026-11-18) varies from run to run: reported, not asserted.
    print(f"requested appearance updates: {sum(r.appearance_origin == 'requested' for r in results)} of {len(results)}")


def test_a_people_free_scene_stays_people_free(service: DirectorService, tmp_path: Path) -> None:
    """Post-S13 W1: a drawn empty room (made here, no person) is described as ``People: 0`` and its opening action,
    when directed, names no person (the nobody note, and the backstop's literal fallback otherwise)."""
    from PIL import Image, ImageDraw

    image = tmp_path / "empty_room.png"
    im = Image.new("RGB", (768, 448), (150, 132, 110))
    d = ImageDraw.Draw(im)
    d.rectangle((0, 280, 768, 448), fill=(92, 70, 52))
    d.rectangle((490, 60, 680, 230), fill=(186, 206, 226), outline=(70, 60, 50), width=6)
    d.rectangle((150, 235, 550, 280), fill=(120, 84, 58))
    im.save(image)
    transport = Seeded(service.server)
    director = Director(transport, service.prompts, service.director.bundle_id)
    sha = service.prompts.current().sha256
    results = []
    for seed in SEEDS:
        transport.seed = seed
        result = director.resolve_opening(image, "The light from the window slowly brightens.", sha)
        print(f"\n[{seed}] People={result.appearance_people} {result.failure_reason}: {result.prompt}")
        assert not LABEL_RE.search(result.prompt), result.prompt
        if result.enhanced and result.appearance_people == 0:
            assert not re.search(r"\b(?:man|woman|person|she|he|her|his|hand|hands|someone)\b", result.action, re.I)
        results.append(result)
    assert sum(r.appearance_people == 0 for r in results) >= 2
