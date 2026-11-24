"""Load models before they are needed (post-S13 W1): the worker's warm-up, the early bundle switch, klein's preload.

Torch-free except the driver's positional loader (CPU tensors). The worker's warm-up runs in-process on the fake
engine over a real pipe (:class:`worker.Inbox`); the runtime's early work runs with the fake director/media of
``test_scene_runtime`` and a renderer exposing the GPU client's switch and warm-up ports (``test_scene_model``), so the
tests see exactly when the worker would switch, when klein would load and what the page is told.
"""

from __future__ import annotations

import io
import json
import os
import threading
import time
from pathlib import Path

import pytest

import i_am_the_director_now.domain.end_hold as end_hold
from i_am_the_director_now.domain.runtime import GPU_LOADING_IMAGE, GPU_SWITCHING, GPU_WARMING
from i_am_the_director_now.domain.types import Phase
from i_am_the_director_now.imagegen import still as stills
from i_am_the_director_now.inference import protocol, recipe
from i_am_the_director_now.inference.client import WorkerConfig, _Reader, build_worker_args
from i_am_the_director_now.inference.fake_pipeline import FAKE_WARM_ENV, FakePipeline
from i_am_the_director_now.inference.protocol import (
    LengthRequest,
    LengthResult,
    ProtocolError,
    Ready,
    ShutdownRequest,
    WarmUp,
    decode_worker_message,
    encode,
)
from i_am_the_director_now.inference.worker import Inbox, ProtocolOut, Worker

from .test_end_hold import FakeStills
from .test_scene_model import HOLD_MSR, HOLD_SHEET, Site, SwitchRenderer, _ingredients
from .test_scene_runtime import GPU, SEED, TIMEOUT

# --- the protocol -----------------------------------------------------------------------------------------------------


def test_warm_up_reports_round_trip_and_are_strict() -> None:
    done = WarmUp("done", 1234.5, {"transformer": 1000.0, "video_decoder": 34.5}, None, None,
                  {"host_avail_min_gib": 15.2, "units_filled": 48.0})  # fmt: skip
    for message in (WarmUp("running"), done, WarmUp("preempted", 10.0, {}, None, 12.5, None),
                    WarmUp("unsupported", 0.0, {}, "the upstream build code changed")):  # fmt: skip
        assert decode_worker_message(encode(message)) == message
    assert WarmUp("running").final is False and done.final is True
    with pytest.raises(ProtocolError):
        WarmUp("sleeping")
    with pytest.raises(ProtocolError):
        WarmUp("done", parts={"Not A Name": 1.0})
    with pytest.raises(ProtocolError):
        WarmUp("done", ms=-1.0)
    bad = json.loads(encode(done))
    bad["extra"] = 1
    with pytest.raises(ProtocolError):
        decode_worker_message(json.dumps(bad))


def test_the_worker_is_started_with_its_warm_up_only_when_configured(tmp_path: Path) -> None:
    cfg = WorkerConfig(allow_roots=(tmp_path,), cwd=tmp_path)
    assert "--warm-up" not in build_worker_args(cfg, 1, GPU)
    assert build_worker_args(WorkerConfig(allow_roots=(tmp_path,), cwd=tmp_path, warm_up=True), 1, GPU)[-1] == "--warm-up"


def test_the_client_reader_takes_warm_up_reports_off_the_job_stream() -> None:
    read_fd, write_fd = os.pipe()
    got: list[WarmUp] = []
    reader = _Reader(os.fdopen(read_fd, "rb"), got.append)
    ready = Ready(4242, 1, GPU, recipe.RECIPE_ID, True, None, 1.0, 1, 0)
    with os.fdopen(write_fd, "wb") as out:
        out.write(encode(ready) + encode(WarmUp("running")) + encode(LengthResult("job_1", 3.0, None, None, 1.0))
                  + encode(WarmUp("done", 5.0, {"part1": 5.0})))  # fmt: skip
    first, second = reader.messages.get(timeout=TIMEOUT), reader.messages.get(timeout=TIMEOUT)
    assert first == ready and isinstance(second, LengthResult)  # the job stream never sees a warm-up report
    assert reader.messages.get(timeout=TIMEOUT) is not None  # end of output
    assert [m.state for m in got] == ["running", "done"]


# --- the worker yields to a request ----------------------------------------------------------------------------------


class _Pipe:
    """The worker's stdin as a real pipe (its inbox reads the descriptor)."""

    def __init__(self) -> None:
        read_fd, self.write_fd = os.pipe()
        self.inbox = Inbox(read_fd)

    def send(self, message: object) -> None:
        os.write(self.write_fd, encode(message))

    def close(self) -> None:
        os.close(self.write_fd)


def _messages(out: io.BytesIO) -> list:
    return [decode_worker_message(line) for line in out.getvalue().splitlines()]


def test_a_request_arriving_mid_warm_up_preempts_it_within_the_bound(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:  # noqa: E501
    monkeypatch.setenv(FAKE_WARM_ENV, "1x600000")  # one ten-minute step: only a preemption ends it
    out = io.BytesIO()
    worker = Worker(FakePipeline(GPU), ProtocolOut(out), 1, (str(tmp_path),))
    pipe = _Pipe()
    result: dict = {}
    thread = threading.Thread(target=lambda: result.setdefault("code", worker.warm_up(pipe.inbox)), daemon=True)
    thread.start()
    started = time.perf_counter()
    pipe.send(LengthRequest("job_1", GPU, "a woman smiles", 24))
    thread.join(TIMEOUT)
    assert not thread.is_alive() and result["code"] is None
    assert time.perf_counter() - started < recipe.WARM_UP_MAX_WAIT_S
    running, final = _messages(out)
    assert running == WarmUp("running") and final.state == "preempted" and final.parts == {}
    assert final.waited_ms is not None and final.waited_ms < recipe.WARM_UP_MAX_WAIT_S * 1000.0
    pipe.send(ShutdownRequest())
    assert worker.serve(pipe.inbox) == 0  # the waiting request is served as without a warm-up, then shutdown
    answer = _messages(out)[-1]
    assert isinstance(answer, LengthResult) and answer.job_id == "job_1" and answer.seconds is not None


def test_a_finished_warm_up_reports_its_parts_and_a_failed_one_only_means_a_cold_start(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:  # fmt: skip
    out = io.BytesIO()
    worker = Worker(FakePipeline(GPU), ProtocolOut(out), 1, (str(tmp_path),))
    pipe = _Pipe()
    monkeypatch.setenv(FAKE_WARM_ENV, "3x5")
    assert worker.warm_up(pipe.inbox) is None
    final = _messages(out)[-1]
    assert final.state == "done" and sorted(final.parts) == ["part1", "part2", "part3"] and final.waited_ms is None
    monkeypatch.setenv(FAKE_WARM_ENV, "fail")
    assert worker.warm_up(pipe.inbox) is None  # the worker goes on serving
    assert _messages(out)[-1].state == "failed" and "fake warm-up failure" in _messages(out)[-1].detail
    monkeypatch.setenv(FAKE_WARM_ENV, "unsupported")
    worker.warm_up(pipe.inbox)
    assert _messages(out)[-1].state == "unsupported"
    pipe.close()
    assert worker.serve(pipe.inbox) == 0  # end of input


def test_the_inbox_keeps_the_old_line_rules(tmp_path: Path) -> None:
    pipe = _Pipe()
    os.write(pipe.write_fd, b"x" * (protocol.MAX_LINE_BYTES + 10) + b"\n" + encode(ShutdownRequest()) + b"tail")
    pipe.close()
    from i_am_the_director_now.inference import worker as worker_mod

    items = [pipe.inbox.get() for _ in range(4)]
    assert items[0] is worker_mod._TOO_LONG and items[1] == encode(ShutdownRequest())
    assert items[2] is worker_mod._TOO_LONG and items[3] is worker_mod._EOF  # an unterminated last line, then EOF


# --- the runtime's early work ----------------------------------------------------------------------------------------


class WarmRenderer(SwitchRenderer):
    """SwitchRenderer plus the client's warm-up port: ``state`` / ``warming_now`` are set by the test, which then
    reports a change through ``observer`` as the client's reader would; ``gate`` holds a switch."""

    def __init__(self, log: list | None = None) -> None:
        super().__init__(log)
        self.state = "ready"
        self.warming_now = False
        self.observer = None
        self.gate: tuple[threading.Event, threading.Event] | None = None

    def status(self):  # noqa: ANN201
        return type("Status", (), {"state": self.state})()

    def warming(self) -> bool:
        return self.warming_now

    def warm_up_view(self) -> dict | None:
        return {"state": "running" if self.warming_now else "done"}

    def switch_to(self, bundle_id: str) -> None:
        if self.gate is not None:
            self.gate[0].set()
            assert self.gate[1].wait(TIMEOUT)
        super().switch_to(bundle_id)

    def report(self) -> None:
        if self.observer is not None:
            self.observer()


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


class WarmSite(Site):
    def start(self):  # noqa: ANN201
        runtime = super().start()
        renderer, stills_ = WarmRenderer(self.log), PreloadStills(self.log)
        runtime.renderer, runtime.stills = renderer, stills_
        renderer.observer = runtime._worker_changed  # what the runtime does with a client that has the port
        self.renderer, self.stills = renderer, stills_
        return runtime


@pytest.fixture
def warm_site(tmp_path):  # noqa: ANN001, ANN201
    s = WarmSite(tmp_path)
    yield s
    if s.runtime is not None:
        s.runtime.close()


def _gpu_events(rt) -> list[str]:  # noqa: ANN001
    return [e.data["state"] for e in rt.events_after(0) if e.kind == "gpu.worker"]


def test_ingredients_for_the_next_scene_switches_the_idle_worker_at_once_and_switching_back_undoes_it(
        warm_site: WarmSite) -> None:  # fmt: skip
    rt = warm_site.start()
    warm_site.published(rt.submit_seed(warm_site.image, SEED))
    _ingredients(rt)  # waits for the early work
    assert warm_site.renderer.switches == [(GPU, HOLD_SHEET)]
    row = rt.prepared[-1]
    assert row["kind"] == "switch" and (row["from"], row["to"]) == (GPU, HOLD_SHEET) and "error" not in row
    assert _gpu_events(rt) == [GPU_SWITCHING, "ready"]  # the page saw the switch
    rt.set_identity_hold(False)
    rt.wait_prepared(TIMEOUT)
    assert warm_site.renderer.switches == [(GPU, HOLD_SHEET), (HOLD_SHEET, GPU)]  # the intent changed: undone
    nxt = warm_site.published(rt.submit_seed(warm_site.image, SEED))  # the next scene renders with no switch
    assert warm_site.renderer.switches[-1] == (HOLD_SHEET, GPU) and "model_switch" not in nxt.recipe


def test_the_starting_image_panel_switches_early_for_the_next_scene_and_closing_it_switches_back(
        warm_site: WarmSite) -> None:  # fmt: skip
    rt = warm_site.start()
    warm_site.published(rt.submit_seed(warm_site.image, SEED))
    rt.prepare_next_scene(False)  # nothing differs: nothing switches
    rt.wait_prepared(TIMEOUT)
    _ingredients(rt)
    rt.prepare_next_scene(False)  # closed without starting: the current (default) scene's bundle
    rt.wait_prepared(TIMEOUT)
    assert warm_site.renderer.switches == [(GPU, HOLD_SHEET), (HOLD_SHEET, GPU)]
    rt.prepare_next_scene(True)  # opened again: the next scene uses Ingredients
    rt.wait_prepared(TIMEOUT)
    assert warm_site.renderer.switches[-1] == (GPU, HOLD_SHEET)
    opening = warm_site.published(rt.submit_seed(warm_site.image, SEED))  # the Ingredients scene: already switched
    assert warm_site.request(opening.revision).model_bundle_id == HOLD_SHEET and "model_switch" not in opening.recipe
    phases = [e.data.get("phase") for e in rt.events_after(0) if e.kind == "job.progress" and e.revision == opening.revision]
    assert "switching_model" not in phases
    rt.prepare_next_scene(False)  # after the start: the current scene IS the Ingredients scene, nothing to undo
    rt.wait_prepared(TIMEOUT)
    assert warm_site.renderer.switches[-1] == (GPU, HOLD_SHEET) and len(warm_site.renderer.switches) == 3


def test_an_early_switch_never_runs_under_a_scene_that_is_still_rendering(warm_site: WarmSite) -> None:
    rt = warm_site.start()
    warm_site.published(rt.submit_seed(warm_site.image, SEED))
    gate = threading.Event()
    warm_site.renderer.gates["continuation"] = gate
    revision = rt.submit_instruction("pours the wine")
    rt.wait_until(lambda snap: snap.active is not None and snap.active.stage == "render", TIMEOUT)
    rt.set_identity_hold(True, "ingredients")  # the intent is known now, the GPU is not idle
    assert warm_site.renderer.switches == [] and rt.gpu_view()["outstanding"]["bundle"] == HOLD_SHEET
    gate.set()
    record = warm_site.published(revision)
    rt.wait_prepared(TIMEOUT)  # once the scene is idle the switch runs
    assert warm_site.request(record.revision).model_bundle_id == GPU
    assert warm_site.renderer.switches == [(GPU, HOLD_SHEET)]
    assert warm_site.log.index(("render", GPU)) < warm_site.log.index(("switch", HOLD_SHEET))


def test_an_early_switch_waits_for_a_starting_worker_and_never_starts_one(warm_site: WarmSite) -> None:
    rt = warm_site.start()
    warm_site.published(rt.submit_seed(warm_site.image, SEED))
    warm_site.renderer.state = "starting"
    rt.set_identity_hold(True, "ingredients")
    assert rt._prepare_blockers()[0] == "starting" and warm_site.renderer.switches == []
    warm_site.renderer.state = "ready"
    warm_site.renderer.report()  # the started worker's first report
    rt.wait_prepared(TIMEOUT)
    assert warm_site.renderer.switches == [(GPU, HOLD_SHEET)]
    warm_site.renderer.running = None  # no worker: an early switch would have to start one; it does not
    rt.set_identity_hold(False)
    rt.wait_prepared(TIMEOUT)
    assert warm_site.renderer.switches == [(GPU, HOLD_SHEET)]


def test_msr_switches_stay_inside_the_render_as_before(warm_site: WarmSite) -> None:
    rt = warm_site.start()
    warm_site.published(rt.submit_seed(warm_site.image, SEED))
    rt.set_identity_hold(True, "msr")  # from the next segment: the client's own switch (I5b), never early
    rt.wait_prepared(TIMEOUT)
    assert warm_site.renderer.switches == []
    looked = warm_site.published(rt.submit_instruction("looks up"))
    assert warm_site.request(looked.revision).model_bundle_id == HOLD_MSR


def test_the_hold_switch_loads_klein_early_once_the_worker_is_warm(warm_site: WarmSite) -> None:
    rt = warm_site.start()
    warm_site.published(rt.submit_seed(warm_site.image, SEED))
    warm_site.renderer.warming_now = True
    warm_site.renderer.report()
    assert rt.gpu_view()["indicator"] == GPU_WARMING and _gpu_events(rt)[-1] == GPU_WARMING
    rt.set_scene_hold(True)
    rt.wait_prepared(TIMEOUT)
    assert warm_site.stills.preloads == [] and rt._prepare_blockers()[1] == "the worker is warming up"
    warm_site.renderer.warming_now = False
    warm_site.renderer.report()  # the warm-up ended: klein loads now
    rt.wait_until(lambda _snap: bool(warm_site.stills.preloads), TIMEOUT)
    rt.wait_prepared(TIMEOUT)
    assert warm_site.stills.preloads == [(768, 448)]  # the scene's size
    row = rt.prepared[-1]
    assert row["kind"] == "klein" and row["residency"] == stills.RESIDENT and row["load_s"] == 19.5
    assert GPU_LOADING_IMAGE in _gpu_events(rt) and _gpu_events(rt)[-1] == "ready"
    held = warm_site.published(rt.submit_instruction("pours the wine"))  # the held direction finds it loaded
    assert held.recipe[end_hold.RECORD_KEY]["held"] is True
    kinds = [kind for kind, _ in warm_site.log]
    assert kinds.index("preload") < kinds.index("still")


def test_switching_hold_off_before_klein_loads_cancels_it_and_identity_hold_excludes_it(warm_site: WarmSite) -> None:
    rt = warm_site.start()
    warm_site.published(rt.submit_seed(warm_site.image, SEED))
    warm_site.renderer.warming_now = True
    rt.set_scene_hold(True)
    rt.set_scene_hold(False)  # changed its mind while the worker warmed up
    warm_site.renderer.warming_now = False
    warm_site.renderer.report()
    rt.wait_prepared(TIMEOUT)
    assert warm_site.stills.preloads == [] and rt.gpu_view()["outstanding"]["klein"] is False
    rt.set_identity_hold(True, "msr")  # identity hold active: the holds exclude each other, no preload
    rt.set_scene_hold(True)
    rt.wait_prepared(TIMEOUT)
    assert warm_site.stills.preloads == []


def test_the_panels_hold_choice_loads_klein_for_the_next_scene_and_withdrawing_it_releases_klein(
        warm_site: WarmSite) -> None:  # fmt: skip
    rt = warm_site.start()
    warm_site.published(rt.submit_seed(warm_site.image, SEED))
    rt.prepare_next_scene(True, hold=True, size=(576, 320))
    rt.wait_until(lambda _snap: bool(warm_site.stills.preloads), TIMEOUT)
    rt.wait_prepared(TIMEOUT)
    assert warm_site.stills.preloads == [(576, 320)] and warm_site.stills.resident
    rt.prepare_next_scene(False)  # closed without starting; the current scene's Hold switch is off
    assert ("release", "the new scene's Hold choice was withdrawn") in warm_site.log and not warm_site.stills.resident
    rt.prepare_next_scene(True, hold=True, size=(576, 320))
    rt.wait_until(lambda _snap: len(warm_site.stills.preloads) == 2, TIMEOUT)
    rt.wait_prepared(TIMEOUT)
    rt.prepare_next_scene(True, hold=False, size=(576, 320))  # the panel's Hold choice switched off again
    assert not warm_site.stills.resident and rt.gpu_view()["outstanding"]["klein"] is False
    rt.prepare_next_scene(True, hold=True, size=(768, 448))
    rt.wait_until(lambda _snap: len(warm_site.stills.preloads) == 3, TIMEOUT)
    rt.wait_prepared(TIMEOUT)
    held = warm_site.published(rt.submit_seed(warm_site.image, SEED, hold=True))  # started: klein stays for it
    assert held.recipe[end_hold.RECORD_KEY]["held"] is True and warm_site.stills.resident
    with pytest.raises(Exception):
        rt.prepare_next_scene(True, size=(100, 100))  # not a recipe size


def test_the_gpu_view_names_the_early_switch_while_it_runs(warm_site: WarmSite) -> None:
    rt = warm_site.start()
    warm_site.published(rt.submit_seed(warm_site.image, SEED))
    warm_site.renderer.gate = (threading.Event(), threading.Event())
    rt.set_identity_hold(True, "ingredients")
    assert warm_site.renderer.gate[0].wait(TIMEOUT)
    view = rt.gpu_view()
    assert view["indicator"] == GPU_SWITCHING and view["label"] == "Switching the video model for the next scene…"
    warm_site.renderer.gate[1].set()
    rt.wait_prepared(TIMEOUT)
    assert rt.gpu_view()["indicator"] is None and rt.gpu_view()["last"]["to"] == HOLD_SHEET


def test_a_runtime_without_the_ports_never_prepares(tmp_path: Path) -> None:
    from .test_scene_model import Site as PlainSite

    site = PlainSite(tmp_path)
    rt = site.start()
    try:
        site.published(rt.submit_seed(site.image, SEED))
        assert rt.gpu_view()["indicator"] is None and rt.gpu_view()["warm_up"] is None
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
