"""Live CPU director contract: the real pinned llama-server with the verified Gemma bundle.

The director the product starts: ``start_director_service`` selects the effective bundle, so a
director override in ``.local\\models\\overrides\\director`` that passes its checks is the one tested
(``test_startup_status`` names the source).

Opt-in (needs the director bundle from ``bootstrap.ps1 -Models``):
    .venv\\Scripts\\python.exe -I -m pytest -m director_live tests/contract/test_director_live.py

Uses the CC0 fixtures in tests/fixtures/images. Prompt-edit checks use a temporary prompt
file, never the user's .local/config/director.system.md.
"""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from i_am_the_director_now.settings import load_settings
from i_am_the_director_now.steering.director import (
    ENHANCEMENT_FAILED,
    AnchorRef,
    Director,
    DirectorService,
    compose_prompt,
    start_director_service,
)
from i_am_the_director_now.steering.prompt_loader import PromptLoader
from i_am_the_director_now.steering.scene_context import MAX_APPEARANCE_CHARS, SceneContext

pytestmark = [pytest.mark.director_live, pytest.mark.skipif(sys.platform != "win32", reason="Windows build")]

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


@pytest.fixture(scope="module")
def service():
    svc = start_director_service(load_settings())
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
        assert result.prompt == compose_prompt(result.appearance, result.action)
        assert result.prompt.count(result.appearance) == 1  # never repeated by the action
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
