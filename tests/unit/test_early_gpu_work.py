"""The GPU lane's early work (post-S13 W1): the early bundle switch and klein's preload; the worker's stdin.

W18 removed W1's worker warm-up (the Owner: the video model is never loaded or warmed ahead of need; its tests went
with it, ``test_startup_launch`` shows that nothing of it remains). What stays is the early work beside a worker that
already runs: an I8 switch while the GPU is idle and klein's preload beside a ready worker; neither ever starts a
worker. Torch-free except the driver's positional loader (CPU tensors). The runtime's early work runs with the fake
director/media of ``test_scene_runtime`` and a renderer exposing the GPU client's switch port (``test_scene_model``), so
the tests see exactly when the worker would switch, when klein would load and what the page is told.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path

import pytest

import i_am_the_director_now.domain.end_hold as end_hold
from i_am_the_director_now.domain.runtime import GPU_LOADING_IMAGE, GPU_SWITCHING
from i_am_the_director_now.domain.types import Phase
from i_am_the_director_now.imagegen import still as stills
from i_am_the_director_now.inference import protocol
from i_am_the_director_now.inference.protocol import ShutdownRequest, encode
from i_am_the_director_now.inference.worker import Inbox

from .test_end_hold import FakeStills
from .test_scene_model import HOLD_MSR, HOLD_SHEET, Site, SwitchRenderer, _ingredients
from .test_scene_runtime import GPU, SEED, TIMEOUT

# --- the worker's stdin ------------------------------------------------------------------------------------------


class _Pipe:
    """The worker's stdin as a real pipe (its inbox reads the descriptor)."""

    def __init__(self) -> None:
        read_fd, self.write_fd = os.pipe()
        self.inbox = Inbox(read_fd)

    def send(self, message: object) -> None:
        os.write(self.write_fd, encode(message))

    def close(self) -> None:
        os.close(self.write_fd)


def test_the_inbox_keeps_the_old_line_rules(tmp_path: Path) -> None:
    pipe = _Pipe()
    os.write(pipe.write_fd, b"x" * (protocol.MAX_LINE_BYTES + 10) + b"\n" + encode(ShutdownRequest()) + b"tail")
    pipe.close()
    from i_am_the_director_now.inference import worker as worker_mod

    items = [pipe.inbox.get() for _ in range(4)]
    assert items[0] is worker_mod._TOO_LONG and items[1] == encode(ShutdownRequest())
    assert items[2] is worker_mod._TOO_LONG and items[3] is worker_mod._EOF  # an unterminated last line, then EOF


# --- the runtime's early work ----------------------------------------------------------------------------------------


class EarlyRenderer(SwitchRenderer):
    """SwitchRenderer plus the client's status port: ``state`` is set by the test; ``gate`` holds a switch."""

    def __init__(self, log: list | None = None) -> None:
        super().__init__(log)
        self.state = "ready"
        self.gate: tuple[threading.Event, threading.Event] | None = None

    def status(self):  # noqa: ANN201
        return type("Status", (), {"state": self.state})()

    def switch_to(self, bundle_id: str) -> None:
        if self.gate is not None:
            self.gate[0].set()
            assert self.gate[1].wait(TIMEOUT)
        super().switch_to(bundle_id)


class PreloadStills(FakeStills):
    def __init__(self, log: list) -> None:
        super().__init__()
        self.log = log
        self.preloads: list[tuple[int, int]] = []
        self.resident = False

    def preload(self, width: int, height: int, work_dir: Path) -> stills.StillOutcome:
        self.log.append(("preload", (width, height)))
        self.preloads.append((width, height))
        self.resident = True
        return stills.StillOutcome(None, stills.RESIDENT, None, 19.5, 19.6, {"id": "klein"}, {"host_avail_gib": 16.0})

    def make(self, job, *, keep_resident):  # noqa: ANN001, ANN201
        self.log.append(("still", job.job_id))
        return super().make(job, keep_resident=keep_resident)

    def release(self, reason: str) -> None:
        self.log.append(("release", reason))
        self.resident = False
        super().release(reason)


class EarlySite(Site):
    def start(self):  # noqa: ANN201
        runtime = super().start()
        renderer, stills_ = EarlyRenderer(self.log), PreloadStills(self.log)
        runtime.renderer, runtime.stills = renderer, stills_
        self.renderer, self.stills = renderer, stills_
        return runtime


@pytest.fixture
def early_site(tmp_path):  # noqa: ANN001, ANN201
    s = EarlySite(tmp_path)
    yield s
    if s.runtime is not None:
        s.runtime.close()


def _gpu_events(rt) -> list[str]:  # noqa: ANN001
    return [e.data["state"] for e in rt.events_after(0) if e.kind == "gpu.worker"]


def test_ingredients_for_the_next_scene_switches_the_idle_worker_at_once_and_switching_back_undoes_it(
        early_site: EarlySite) -> None:  # fmt: skip
    rt = early_site.start()
    early_site.published(rt.submit_seed(early_site.image, SEED))
    _ingredients(rt)  # waits for the early work
    assert early_site.renderer.switches == [(GPU, HOLD_SHEET)]
    row = rt.prepared[-1]
    assert row["kind"] == "switch" and (row["from"], row["to"]) == (GPU, HOLD_SHEET) and "error" not in row
    assert _gpu_events(rt) == [GPU_SWITCHING, "ready"]  # the page saw the switch
    rt.set_identity_hold(False)
    rt.wait_prepared(TIMEOUT)
    assert early_site.renderer.switches == [(GPU, HOLD_SHEET), (HOLD_SHEET, GPU)]  # the intent changed: undone
    nxt = early_site.published(rt.submit_seed(early_site.image, SEED))  # the next scene renders with no switch
    assert early_site.renderer.switches[-1] == (HOLD_SHEET, GPU) and "model_switch" not in nxt.recipe


def test_the_starting_image_panel_switches_early_for_the_next_scene_and_closing_it_switches_back(
        early_site: EarlySite) -> None:  # fmt: skip
    rt = early_site.start()
    early_site.published(rt.submit_seed(early_site.image, SEED))
    rt.prepare_next_scene(False)  # nothing differs: nothing switches
    rt.wait_prepared(TIMEOUT)
    _ingredients(rt)
    rt.prepare_next_scene(False)  # closed without starting: the current (default) scene's bundle
    rt.wait_prepared(TIMEOUT)
    assert early_site.renderer.switches == [(GPU, HOLD_SHEET), (HOLD_SHEET, GPU)]
    rt.prepare_next_scene(True)  # opened again: the next scene uses Ingredients
    rt.wait_prepared(TIMEOUT)
    assert early_site.renderer.switches[-1] == (GPU, HOLD_SHEET)
    opening = early_site.published(rt.submit_seed(early_site.image, SEED))  # the Ingredients scene: already switched
    assert early_site.request(opening.revision).model_bundle_id == HOLD_SHEET and "model_switch" not in opening.recipe
    phases = [e.data.get("phase") for e in rt.events_after(0) if e.kind == "job.progress" and e.revision == opening.revision]
    assert "switching_model" not in phases
    rt.prepare_next_scene(False)  # after the start: the current scene IS the Ingredients scene, nothing to undo
    rt.wait_prepared(TIMEOUT)
    assert early_site.renderer.switches[-1] == (GPU, HOLD_SHEET) and len(early_site.renderer.switches) == 3


def test_an_early_switch_never_runs_under_a_scene_that_is_still_rendering(early_site: EarlySite) -> None:
    rt = early_site.start()
    early_site.published(rt.submit_seed(early_site.image, SEED))
    gate = threading.Event()
    early_site.renderer.gates["continuation"] = gate
    revision = rt.submit_instruction("pours the wine")
    rt.wait_until(lambda snap: snap.active is not None and snap.active.stage == "render", TIMEOUT)
    rt.set_identity_hold(True, "ingredients")  # the intent is known now, the GPU is not idle
    assert early_site.renderer.switches == [] and rt.gpu_view()["outstanding"]["bundle"] == HOLD_SHEET
    gate.set()
    record = early_site.published(revision)
    rt.wait_prepared(TIMEOUT)  # once the scene is idle the switch runs
    assert early_site.request(record.revision).model_bundle_id == GPU
    assert early_site.renderer.switches == [(GPU, HOLD_SHEET)]
    assert early_site.log.index(("render", GPU)) < early_site.log.index(("switch", HOLD_SHEET))


def test_an_early_switch_waits_for_a_starting_worker_and_never_starts_one(early_site: EarlySite) -> None:
    rt = early_site.start()
    early_site.published(rt.submit_seed(early_site.image, SEED))
    early_site.renderer.state = "starting"
    rt.set_identity_hold(True, "ingredients")
    assert rt._prepare_blockers()[0] == "starting" and early_site.renderer.switches == []
    early_site.renderer.state = "ready"
    rt.resume_renders()  # what follows a worker start off the GPU lane (the restart after a sheet or a training)
    rt.wait_prepared(TIMEOUT)
    assert early_site.renderer.switches == [(GPU, HOLD_SHEET)]
    early_site.renderer.running = None  # no worker: an early switch would have to start one; it does not
    rt.set_identity_hold(False)
    rt.wait_prepared(TIMEOUT)
    assert early_site.renderer.switches == [(GPU, HOLD_SHEET)]


def test_msr_switches_stay_inside_the_render_as_before(early_site: EarlySite) -> None:
    rt = early_site.start()
    early_site.published(rt.submit_seed(early_site.image, SEED))
    rt.set_identity_hold(True, "msr")  # from the next segment: the client's own switch (I5b), never early
    rt.wait_prepared(TIMEOUT)
    assert early_site.renderer.switches == []
    looked = early_site.published(rt.submit_instruction("looks up"))
    assert early_site.request(looked.revision).model_bundle_id == HOLD_MSR


def test_klein_never_loads_early_without_a_running_worker_and_never_starts_one(early_site: EarlySite) -> None:
    rt = early_site.start()
    rt.prepare_next_scene(True, hold=True, size=(768, 448))  # the panel's Hold choice right after the launch
    rt.wait_prepared(TIMEOUT)
    assert early_site.stills.preloads == [] and rt._prepare_blockers()[1] == "no ready worker"
    assert early_site.renderer.running is None and early_site.log == []  # nothing started for it
    assert rt.gpu_view()["outstanding"]["klein"] is True  # it waits for a worker that a render starts


def test_the_hold_switch_loads_klein_early_beside_the_ready_worker(early_site: EarlySite) -> None:
    rt = early_site.start()
    early_site.published(rt.submit_seed(early_site.image, SEED))
    rt.set_scene_hold(True)
    rt.wait_until(lambda _snap: bool(early_site.stills.preloads), TIMEOUT)
    rt.wait_prepared(TIMEOUT)
    assert early_site.stills.preloads == [(768, 448)]  # the scene's size
    row = rt.prepared[-1]
    assert row["kind"] == "klein" and row["residency"] == stills.RESIDENT and row["load_s"] == 19.5
    assert GPU_LOADING_IMAGE in _gpu_events(rt) and _gpu_events(rt)[-1] == "ready"
    held = early_site.published(rt.submit_instruction("pours the wine"))  # the held direction finds it loaded
    assert held.recipe[end_hold.RECORD_KEY]["held"] is True
    kinds = [kind for kind, _ in early_site.log]
    assert kinds.index("preload") < kinds.index("still")


def test_switching_hold_off_before_klein_loads_cancels_it_and_identity_hold_excludes_it(early_site: EarlySite) -> None:
    rt = early_site.start()
    early_site.published(rt.submit_seed(early_site.image, SEED))
    early_site.renderer.state = "starting"  # the worker is starting again (klein waits for it)
    rt.set_scene_hold(True)
    rt.set_scene_hold(False)  # changed its mind while the worker started
    early_site.renderer.state = "ready"
    rt.resume_renders()  # what follows a worker start off the GPU lane
    rt.wait_prepared(TIMEOUT)
    assert early_site.stills.preloads == [] and rt.gpu_view()["outstanding"]["klein"] is False
    rt.set_identity_hold(True, "msr")  # identity hold active: the holds exclude each other, no preload
    rt.set_scene_hold(True)
    rt.wait_prepared(TIMEOUT)
    assert early_site.stills.preloads == []


def test_the_panels_hold_choice_loads_klein_for_the_next_scene_and_withdrawing_it_releases_klein(
        early_site: EarlySite) -> None:  # fmt: skip
    rt = early_site.start()
    early_site.published(rt.submit_seed(early_site.image, SEED))
    rt.prepare_next_scene(True, hold=True, size=(576, 320))
    rt.wait_until(lambda _snap: bool(early_site.stills.preloads), TIMEOUT)
    rt.wait_prepared(TIMEOUT)
    assert early_site.stills.preloads == [(576, 320)] and early_site.stills.resident
    rt.prepare_next_scene(False)  # closed without starting; the current scene's Hold switch is off
    assert ("release", "the new scene's Hold choice was withdrawn") in early_site.log and not early_site.stills.resident
    rt.prepare_next_scene(True, hold=True, size=(576, 320))
    rt.wait_until(lambda _snap: len(early_site.stills.preloads) == 2, TIMEOUT)
    rt.wait_prepared(TIMEOUT)
    rt.prepare_next_scene(True, hold=False, size=(576, 320))  # the panel's Hold choice switched off again
    assert not early_site.stills.resident and rt.gpu_view()["outstanding"]["klein"] is False
    rt.prepare_next_scene(True, hold=True, size=(768, 448))
    rt.wait_until(lambda _snap: len(early_site.stills.preloads) == 3, TIMEOUT)
    rt.wait_prepared(TIMEOUT)
    held = early_site.published(rt.submit_seed(early_site.image, SEED, hold=True))  # started: klein stays for it
    assert held.recipe[end_hold.RECORD_KEY]["held"] is True and early_site.stills.resident
    with pytest.raises(Exception):
        rt.prepare_next_scene(True, size=(100, 100))  # not a recipe size


def test_the_gpu_view_names_the_early_switch_while_it_runs(early_site: EarlySite) -> None:
    rt = early_site.start()
    early_site.published(rt.submit_seed(early_site.image, SEED))
    early_site.renderer.gate = (threading.Event(), threading.Event())
    rt.set_identity_hold(True, "ingredients")
    assert early_site.renderer.gate[0].wait(TIMEOUT)
    view = rt.gpu_view()
    assert view["indicator"] == GPU_SWITCHING and view["label"] == "Switching the video model for the next scene…"
    early_site.renderer.gate[1].set()
    rt.wait_prepared(TIMEOUT)
    assert rt.gpu_view()["indicator"] is None and rt.gpu_view()["last"]["to"] == HOLD_SHEET


def test_a_runtime_without_the_ports_never_prepares(tmp_path: Path) -> None:
    from .test_scene_model import Site as PlainSite

    site = PlainSite(tmp_path)
    rt = site.start()
    try:
        site.published(rt.submit_seed(site.image, SEED))
        assert rt.gpu_view()["indicator"] is None and "warm_up" not in rt.gpu_view()
        record = site.published(rt.submit_instruction("pours the wine"))
        assert record.status is Phase.PUBLISHED and _gpu_events(rt) == []
    finally:
        rt.close()


# --- klein's positional load (bounded host RAM) ---------------------------------------------------------------------


def test_the_positional_loader_fills_every_tensor_and_refuses_strangers(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from accelerate import init_empty_weights
    from safetensors.torch import save_file

    from i_am_the_director_now.imagegen.driver import load_positional
    from i_am_the_director_now.training.driver import Events

    class Tiny(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a = torch.nn.Linear(4, 3)
            self.b = torch.nn.LayerNorm(3)
            self.register_buffer("scale", torch.ones(3))
            self.register_buffer("cache", torch.zeros(2), persistent=False)

    torch.manual_seed(0)
    ref = Tiny().to(torch.bfloat16)
    state = {k: v.contiguous() for k, v in ref.state_dict().items()}
    save_file({k: state[k] for k in ("a.weight", "a.bias")}, str(tmp_path / "one.safetensors"))
    save_file({k: state[k] for k in ("b.weight", "b.bias", "scale")}, str(tmp_path / "two.safetensors"))
    events = Events(tmp_path / "events.jsonl")
    with init_empty_weights():
        model = Tiny()
    missing = load_positional(model, [tmp_path / "one.safetensors", tmp_path / "two.safetensors"],
                              dtype=torch.bfloat16, events=events, part="tiny", device="cpu")  # fmt: skip
    assert missing == []
    for key, value in state.items():
        assert torch.equal(model.state_dict()[key], value)
    with init_empty_weights():
        partial = Tiny()
    assert load_positional(partial, [tmp_path / "one.safetensors"], dtype=torch.bfloat16, events=events, part="tiny",
                           device="cpu") == ["b.bias", "b.weight", "scale"]  # fmt: skip
    save_file({"c.weight": torch.zeros(1)}, str(tmp_path / "stranger.safetensors"))
    with init_empty_weights():
        other = Tiny()
    with pytest.raises(ValueError, match="does not: c.weight"):
        load_positional(other, [tmp_path / "stranger.safetensors"], dtype=torch.bfloat16, events=events, part="tiny",
                        device="cpu")  # fmt: skip
