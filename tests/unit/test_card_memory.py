"""The card's memory read device-wide, and one model at a time on a small card (ADR 0031).

``torch.cuda.mem_get_info`` leaves out other processes' memory, so nothing that decides uses it. The rules run in the
real GPU owner and the real image-model client; the card, the computer's memory, nvidia-smi and torch are modelled."""

from __future__ import annotations

import io
import json
import math
import subprocess

import pytest

from i_am_the_director_now import device_memory, host_memory
from i_am_the_director_now.application import runtime_support
from i_am_the_director_now.application.runtime_ports import RendererCannot, StillsCannot
from i_am_the_director_now.application.runtime_support import GPU_LABELS
from i_am_the_director_now.host_memory import FULL, LEAN
from i_am_the_director_now.imagegen import still
from i_am_the_director_now.inference import vram_cap

from .test_end_hold import KleinRig
from .test_memory_budget import Host, _owner

# The real function (the unit conftest replaces the module attribute with a roomy fake in every test).
REAL_DEVICE_FREE_GIB = runtime_support.device_free_gib
GIB = 2**30
MIB = 1024.0


class Smi:
    """``nvidia-smi`` for ``subprocess.run``: one answer row per GPU ``(uuid, free GiB, total GiB)``, the driver's
    reserve in no column but ``memory.free``."""

    def __init__(self, *gpus: tuple[str, float, float], reserve: float = 0.41) -> None:
        self.gpus, self.reserve, self.calls = gpus, reserve, []

    def __call__(self, args, **kw):  # noqa: ANN001, ANN003, ANN204
        self.calls.append((list(args), kw))
        assert args[0] == "nvidia-smi"
        fields = next(a for a in args if a.startswith("--query-gpu=")).split("=", 1)[1].split(",")
        rows = []
        for uuid, free, total in self.gpus:
            values = {"uuid": uuid, "memory.free": f"{free * MIB:.0f}", "memory.total": f"{total * MIB:.0f}",
                      "memory.used": f"{(total - self.reserve - free) * MIB:.0f}"}
            rows.append(", ".join(values[f] for f in fields))
        return subprocess.CompletedProcess(args, 0, "\n".join(rows) + "\n", "")


# --- the defect ----------------------------------------------------------------------------------------------------


def serve(tmp_path, monkeypatch, *, free: float, total: float, own_view: float) -> tuple[dict, list[str]]:
    """The real ``serve`` loop on a fake klein: nvidia-smi says ``free`` of ``total``, torch's own view ``own_view``.
    (Written before the fix, so it also runs on the old code, whose job named its own figures.)"""
    import torch

    from i_am_the_director_now.imagegen import driver

    built: list[str] = []

    class Runner:
        fused = 0

        def __init__(self, job, events, *, offload: bool = False, lean: bool = False) -> None:  # noqa: ANN001
            built.append("offload" if offload else "whole")

    monkeypatch.setattr(subprocess, "run", Smi(("GPU-a", free, total)))
    monkeypatch.setattr(driver, "Flux2Klein", Runner)
    monkeypatch.setattr(driver, "memory", lambda: {})
    monkeypatch.setattr(host_memory, "read", lambda: host_memory.Memory(61.6, 40.0, 20.0, 100.6))
    monkeypatch.setattr(driver, "_render_views", lambda runner, job, events: {"end_still": 1.0})
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (int(own_view * GIB), int(total * GIB)))
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda *a: type("P", (), {"total_memory": int(total * GIB)})())  # fmt: skip
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda f, *a: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    for name in ("memory_allocated", "memory_reserved"):
        monkeypatch.setattr(torch.cuda, name, lambda *a: 0)
    path = tmp_path / "job.json"
    body = {"family": "flux2-klein", "loras": [], "views": [],
            "fit": {"headroom_gib": still.HEADROOM_GIB, "load_peak_gib": still.KLEIN_LOAD_PEAK_GIB}}
    path.write_text(json.dumps(body), encoding="utf-8")
    out = io.StringIO()
    driver.serve(iter([str(path)]), out)
    return json.loads(out.getvalue().splitlines()[0][len(driver.RESULT_MARK):]), built


def test_klein_is_not_loaded_whole_beside_a_worker_torch_s_own_view_misses(tmp_path, monkeypatch) -> None:
    """The defect (W60, confirmed by W61): on a 24 GiB card beside the idle worker (2.53 GiB) and the desktop, the child
    read 22.45 GiB free (its own view, which leaves the worker out), so it loaded klein whole: 4.0 in use + 20.3 for the
    usual edit is more than the card. The device really has 20.0 GiB free: no whole load there."""
    result, built = serve(tmp_path, monkeypatch, free=20.0, total=24.0, own_view=22.45)
    assert built == [] and result.get("no_fit") is True


@pytest.mark.parametrize("free, whole", [(22.4, False), (22.5, True), (22.6, True)])
def test_the_child_decides_from_the_device_wide_reading(tmp_path, monkeypatch, free, whole) -> None:
    result, built = serve(tmp_path, monkeypatch, free=free, total=31.84, own_view=30.26)
    assert (built == ["whole"]) is whole and result["free_gib_before"] == pytest.approx(free, abs=0.01)


# --- the device-wide reading ---------------------------------------------------------------------------------------


def test_the_reading_is_memory_free_so_the_driver_s_reserve_is_not_counted_as_free() -> None:
    smi = Smi(("GPU-a", 30.0, 31.84))  # 1.43 used and 0.41 reserved: total minus used would say 30.41 free
    card = device_memory.read(run=smi)
    assert card.free_gib == 30.0 and card.total_gib == pytest.approx(31.84, abs=0.001)
    args, kw = smi.calls[0]
    assert args == ["nvidia-smi", "--query-gpu=uuid,memory.free,memory.total", "--format=csv,noheader,nounits"]
    assert kw["timeout"] == device_memory.TIMEOUT_S == 15.0
    assert kw["creationflags"] == getattr(subprocess, "CREATE_NO_WINDOW", 0)  # no visible window


def _answer(text: str, code: int = 0):  # noqa: ANN202
    return lambda *a, **k: subprocess.CompletedProcess(a, code, text, "")


def _raises(exc: Exception):  # noqa: ANN202
    def run(*a, **k):  # noqa: ANN002, ANN003, ANN202
        raise exc

    return run


@pytest.mark.parametrize("run", [
    _answer(""), _answer("GPU-a, 30000, 32607\n", code=9), _answer("GPU-a, [N/A], 32607\n"), _answer("GPU-a, 30000\n"),
    _answer("GPU-a, 33000, 32607\n"), _answer("GPU-a, nan, 32607\n"), _answer("GPU-a, -1, 32607\n"),
    _raises(FileNotFoundError("nvidia-smi")), _raises(subprocess.TimeoutExpired("nvidia-smi", 15)),
])  # fmt: skip
def test_a_card_that_cannot_be_read_is_unreadable_never_a_guess(run) -> None:
    assert device_memory.read(run=run) is None


def test_with_several_gpus_the_one_cuda_s_device_0_is_decides_and_no_match_is_unreadable() -> None:
    two = Smi(("GPU-a", 7.0, 8.0), ("GPU-b", 20.0, 24.0))
    asked: list[int] = []
    assert device_memory.read(run=two, uuid=lambda: "gpu-B").total_gib == 24.0  # CUDA orders the devices its own way
    assert device_memory.read(run=two, uuid=lambda: "GPU-c") is None
    assert device_memory.read(run=two, uuid=lambda: None) is None  # the driver did not say
    one = Smi(("GPU-a", 7.0, 8.0))
    assert device_memory.read(run=one, uuid=lambda: asked.append(1)).total_gib == 8.0 and asked == []


def test_the_app_the_worker_and_the_training_read_the_same_figure(monkeypatch) -> None:
    from i_am_the_director_now.training import handoff

    monkeypatch.setattr(subprocess, "run", Smi(("GPU-a", 20.0, 32.0)))
    monkeypatch.delenv(vram_cap.VRAM_CAP_ENV, raising=False)
    assert REAL_DEVICE_FREE_GIB() == 20.0 and still.card_total_gib() == 32.0
    assert handoff.measure(host=lambda: 40.0)["vram_free_gib"] == 20.0
    monkeypatch.setenv(vram_cap.VRAM_CAP_ENV, "16")  # the capped card has the same memory in use (12)
    assert REAL_DEVICE_FREE_GIB() == 4.0 and still.card_total_gib() == 16.0
    assert vram_cap.worker_card({vram_cap.VRAM_CAP_ENV: "16"}) == device_memory.Card(4.0, 16.0)


# --- the rules -----------------------------------------------------------------------------------------------------


def test_the_constants_are_the_measured_ones() -> None:
    assert math.ceil(20.97 * 10) / 10 == still.KLEIN_LOAD_PEAK_GIB == 21.0  # W60, device-wide
    assert math.ceil(3.85 * 10) / 10 == still.KLEIN_OFFLOAD_PEAK_GIB == 3.9
    assert math.floor(2.527 * 10) / 10 == still.WORKER_STOP_GIB == 2.5  # W61: the smallest, rounded down
    assert still.LTX_WORKER_GIB == 2.6 > 2.533  # what it needs: above the largest
    assert (still.whole_need_gib(), still.offload_need_gib()) == (22.5, 5.4)
    assert still.SMALL_CARD_GIB == round(21.0 + 2.6 + 1.5, 1) == 25.1
    assert device_memory.CUDA_CONTEXT_GIB == 0.62


@pytest.mark.parametrize("total, small, in_parts", [
    (None, True, False),  # unreadable: one model at a time, and nothing said about the size
    (12.0, True, True), (22.49, True, True), (22.5, True, False), (23.99, True, False), (24.0, True, False),
    (25.09, True, False), (25.1, False, False), (25.11, False, False), (31.84, False, False),
])  # fmt: skip
def test_a_small_card_is_decided_by_its_whole_memory_alone(total, small, in_parts) -> None:
    assert still.small_card(total) is small and still.loads_in_parts(total) is in_parts


@pytest.mark.parametrize("free, alone, beside", [
    (None, still.OFFLOAD, None),  # unreadable: alone what needs the least; beside the worker nothing loads
    (5.39, None, None), (5.4, still.OFFLOAD, None), (5.41, still.OFFLOAD, None), (22.49, still.OFFLOAD, None),
    (22.5, still.WHOLE, still.WHOLE), (22.51, still.WHOLE, still.WHOLE),
])  # fmt: skip
def test_how_klein_loads_alone_and_beside_the_worker(free, alone, beside) -> None:
    assert still.exclusive_mode(free) == alone and still.beside_worker_mode(free) == beside


def test_the_allocator_s_limit_leaves_the_headroom_and_the_context() -> None:
    for free in (5.4, 12.0, 22.5, 29.0):
        limit = still.allocator_limit_gib(free)
        assert free - limit - device_memory.CUDA_CONTEXT_GIB == pytest.approx(still.HEADROOM_GIB)
    assert still.allocator_limit_gib(22.5) >= 20.352  # room for what a whole load reserved at most (W60)
    assert still.allocator_limit_gib(5.4) >= 3.23  # and for what an offloaded one did
    # Unreadable: what klein offloaded was measured to reserve (its peak less the context); no reading of the card.
    assert still.allocator_limit_gib(None) == pytest.approx(3.28) and still.allocator_limit_gib(None) >= 3.23


# --- the image model's child ---------------------------------------------------------------------------------------


def _child(tmp_path, monkeypatch, *, card: Smi, fit: dict, host: float = 40.0, render: bool = False):
    """``serve`` (or ``render``) with every torch call it makes recorded in order against nvidia-smi's."""
    import torch

    from i_am_the_director_now.imagegen import driver
    from i_am_the_director_now.training.driver import Events

    order: list = []
    built: list[str] = []
    total = 31.82

    class Runner:
        fused = 0

        def __init__(self, job, events, *, offload: bool = False, lean: bool = False) -> None:  # noqa: ANN001
            built.append("offload" if offload else "whole")

    def smi(args, **kw):  # noqa: ANN001, ANN003, ANN202
        order.append("smi")
        return card(args, **kw)

    monkeypatch.setattr(subprocess, "run", smi)
    monkeypatch.setattr(driver, "Flux2Klein", Runner)
    monkeypatch.setattr(driver, "memory", lambda: {})
    monkeypatch.setattr(host_memory, "read", lambda: host_memory.Memory(61.6, host, 20.0, 100.6))
    monkeypatch.setattr(driver, "_render_views", lambda runner, job, events: {"end_still": 1.0})
    monkeypatch.setattr(driver, "_render_job", lambda job, events, started, mode, retention: built.append(mode))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: pytest.fail("torch's own view decides nothing"))
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda *a: (order.append("context"), type("P", (), {"total_memory": int(total * GIB)})())[1])
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction",
                        lambda f, *a: order.append(("limit", round(f * total, 2))))  # fmt: skip
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    for name in ("memory_allocated", "memory_reserved"):
        monkeypatch.setattr(torch.cuda, name, lambda *a: 0)
    path = tmp_path / "job.json"
    path.write_text(json.dumps({"family": "flux2-klein", "loras": [], "views": [], "fit": fit}), encoding="utf-8")
    if render:
        events = tmp_path / "events.jsonl"
        error = None
        try:
            driver.render(path, Events(events))
        except Exception as exc:  # noqa: BLE001 - returned
            error = exc
        kinds = [json.loads(x) for x in events.read_text(encoding="utf-8").splitlines()]
        return kinds, built, order, error
    out = io.StringIO()
    driver.serve(iter([str(path)]), out)
    return json.loads(out.getvalue().splitlines()[0][len(driver.RESULT_MARK):]), built, order, None


def _limit(free: float) -> float:
    """The limit for ``free`` as nvidia-smi says it (whole MiB)."""
    return round(round(free * MIB) / MIB - still.HEADROOM_GIB - device_memory.CUDA_CONTEXT_GIB, 2)


@pytest.mark.parametrize("free, total, exclusive, mode", [
    (22.5, 24.0, True, "whole"), (22.4, 24.0, True, "offload"), (5.41, 24.0, True, "offload"), (5.3, 24.0, True, None),
    (22.4, 32.0, False, None), (12.0, 16.0, False, None),  # beside a worker: whole or nothing, on any card
])  # fmt: skip
def test_the_child_reads_the_card_before_its_own_context_and_limits_torch_by_it(tmp_path, monkeypatch, free, total,
                                                                                 exclusive, mode) -> None:  # fmt: skip
    """Its own CUDA context is not counted twice: the reading comes before anything that makes one, and the limit
    (torch's, which leaves the context out) takes it off once."""
    result, built, order, _ = _child(tmp_path, monkeypatch, card=Smi(("GPU-a", free, total)),
                                     fit={"exclusive": True} if exclusive else {})  # fmt: skip
    assert built == ([] if mode is None else [mode]) and bool(result.get("no_fit")) is (mode is None)
    assert order[0] == "smi" and result["free_gib_before"] == pytest.approx(free, abs=0.01)
    assert result["total_gib"] == total
    if mode is not None:
        assert order[:3] == ["smi", "context", ("limit", _limit(free))], order


def test_the_child_s_idle_reading_is_device_wide_too(tmp_path, monkeypatch) -> None:
    result, _, order, _ = _child(tmp_path, monkeypatch, card=Smi(("GPU-a", 28.0, 32.0)), fit={})
    assert result["idle"]["free_gib"] == 28.0 and order.count("smi") == 2


def test_an_unreadable_card_loads_klein_offloaded_only_when_it_has_the_card_to_itself(tmp_path, monkeypatch) -> None:
    unreadable = Smi()  # nvidia-smi lists no GPU
    result, built, order, _ = _child(tmp_path, monkeypatch, card=unreadable, fit={"exclusive": True})
    assert built == ["offload"] and result["card_unreadable"] is True and "free_gib_before" not in result
    assert order[:3] == ["smi", "context", ("limit", 3.28)]  # what the offload was measured to reserve
    short, built, _, _ = _child(tmp_path, monkeypatch, card=unreadable, fit={"exclusive": True}, host=16.5)
    assert built == [] and short["host_short"] == {"avail_gib": 16.5, "need_gib": 16.6}  # its RAM check still applies
    beside, built, _, _ = _child(tmp_path, monkeypatch, card=unreadable, fit={})
    assert built == [] and beside["no_fit"] is True and beside["card_unreadable"] is True


@pytest.mark.parametrize("free, mode", [(22.5, "whole"), (22.4, "offload"), (5.41, "offload"), (5.3, None),
                                        (None, "offload")])  # fmt: skip
def test_generate_and_fit_follow_the_same_exclusive_rule(tmp_path, monkeypatch, free, mode) -> None:
    card = Smi() if free is None else Smi(("GPU-a", free, 24.0))
    kinds, built, order, error = _child(tmp_path, monkeypatch, card=card, fit={}, render=True)
    assert built == ([] if mode is None else [mode]) and order[0] == "smi"
    if mode is None:
        assert type(error).__name__ == "CardShort" and kinds[0]["event"] == "card_short"
        assert kinds[0]["free_gib"] == pytest.approx(5.3, abs=0.01) and order == ["smi"]
    else:
        assert error is None and order[:3] == ["smi", "context", ("limit", 3.28 if free is None else _limit(free))]
        assert kinds[0]["phase"] == "loading" and bool(kinds[0].get("card_unreadable")) is (free is None)


# --- the GPU owner: room for a picture -----------------------------------------------------------------------------


class Worker(RendererCannot):
    """The video worker: it holds 2.53 GiB of the card and (its table's) host RAM until it stops."""

    def __init__(self, world: World, bundle: str | None, kept: str = FULL) -> None:
        self.world, self.bundle, self.kept, self.stuck = world, bundle, kept, False

    def render(self, request, *, timeout_s: float, on_progress=None):  # noqa: ANN001, ANN201
        pytest.fail("nothing renders here")

    def serving(self) -> str | None:
        return self.bundle

    def retention(self) -> str | None:
        return None if self.bundle is None else self.kept

    def use_retention(self, retention: str) -> dict | None:
        self.world.log.append(f"release parts to {retention}")
        self.kept = retention
        self.world.ram += self.world.parts
        return {"freed_gib": self.world.parts}

    def stop(self) -> None:
        self.world.log.append("stop")
        if not self.stuck:
            self.bundle = None
            self.world.ram += self.world.gives_back


class World:
    """A card of ``total`` GiB with ``others`` of it used by everything but the two models, and a computer with ``ram``
    GiB available. The image model's checks are the real client's; ``make`` (the load) applies the real rules."""

    def __init__(self, tmp_path, total: float | None, others: float = 1.47, ram: float = 20.0, worker: bool = True,
                 loaded: bool = True, retention: str = FULL, readable: bool = True) -> None:  # fmt: skip
        self.total, self.others, self.ram, self.readable = total, others, ram, readable
        self.log: list = []
        self.parts = host_memory.VIDEO_PARTS_GIB[host_memory.FP8]
        self.gives_back = host_memory.retained_gib(host_memory.FP8, retention) if loaded else 0.0
        self.card_returns = True  # what the worker held is free again once it has stopped
        self.klein = KleinRig(tmp_path)
        self.klein.card = total
        self.host = Host(None, serving=None, loaded=loaded)
        self.worker = Worker(self, "ltx@1" if worker else None, retention)
        self.host.renderer = self.worker
        self.host.stills = self.klein.maker
        self.host.device_free_gib = lambda: self.free()  # looked up at each call: a test may replace it
        self.host.host_memory = lambda: host_memory.Memory(61.6, self.ram, 20.0, 100.6)
        self.owner = _owner(self.host)

    def free(self) -> float | None:
        if not self.readable:
            return None
        held = 2.53 if self.worker.bundle is not None or not self.card_returns else 0.0
        return (31.84 if self.total is None else self.total) - self.others - held

    def make(self, alone: bool) -> str:
        self.log.append(("load alone" if alone else "load beside", "worker" if self.worker.bundle else "no worker"))
        if not alone and self.ram < still.host_need_gib(still.WHOLE, []):
            raise still.StillUnavailable(still.MEMORY, "RAM", host_short_gib=round(9.0 - self.ram, 2))
        free = self.free()
        mode = still.exclusive_mode(free) if alone else still.beside_worker_mode(free)
        if mode is None or self.ram < still.host_need_gib(mode, []):
            raise still.StillUnavailable(still.MEMORY, "no fit")
        return mode


ALONE = ("load alone", "no worker")
BESIDE = ("load beside", "worker")


def _refused(world: World, words: str) -> still.StillUnavailable:
    with pytest.raises(still.StillUnavailable, match=words) as refused:
        world.owner.make_picture(world.make, "the test")
    assert len(str(refused.value)) < 200 and world.worker.bundle == "ltx@1"  # the worker keeps serving
    return refused.value


@pytest.mark.parametrize("total, others, mode", [
    (12.0, 1.47, "offload"), (16.0, 1.47, "offload"), (20.0, 1.47, "offload"), (24.0, 1.47, "whole"),
    (24.0, 1.6, "offload"),  # other programs take a little more: offloaded, never refused
    (25.09, 0.05, "whole"),  # klein would even fit beside the worker here (22.51 free): still one at a time
])  # fmt: skip
def test_on_a_small_card_the_worker_stops_first_and_klein_never_loads_beside_it(tmp_path, total, others, mode) -> None:
    world = World(tmp_path, total, others=others)
    made, worker = world.owner.make_picture(world.make, "the test")
    assert made == mode and worker == {"stopped": True} and world.log == ["stop", ALONE]
    made, worker = world.owner.make_picture(world.make, "the test")  # changes in a row: one swap
    assert made == mode and worker is None and world.log == ["stop", ALONE, ALONE]


def test_the_page_is_told_before_the_video_model_is_unloaded(tmp_path) -> None:
    world = World(tmp_path, 24.0)
    told: list = []
    indicated: list = []
    world.owner._tell_indicator = indicated.append
    world.owner.set_activity("loading_image_model")
    world.owner.make_picture(world.make, "the test", lambda: told.append(list(world.log)))
    assert told == [[]]  # before the stop
    assert indicated == ["loading_image_model", "unloading_video_model", "loading_image_model"]
    assert GPU_LABELS["unloading_video_model"] == (
        "Unloading the video model for the end picture; it loads again for the next segment…")


@pytest.mark.parametrize("total, others, mode", [(12.0, 1.47, "offload"), (31.84, 1.47, "whole"),
                                                 (31.84, 12.0, "offload")])  # fmt: skip
def test_with_no_worker_running_klein_loads_alone_on_any_card(tmp_path, total, others, mode) -> None:
    world = World(tmp_path, total, others=others, worker=False)
    assert world.owner.make_picture(world.make, "the test") == (mode, None) and world.log == [ALONE]


@pytest.mark.parametrize("counted, stops", [(5.39, False), (5.4, True), (5.41, True)])
def test_no_pointless_stop_for_the_card(tmp_path, counted, stops) -> None:
    """What is free beside the worker plus 2.5 (what its stop gives back by measurement) decides."""
    world = World(tmp_path, 16.0)
    beside = round(counted - still.WORKER_STOP_GIB, 2)
    world.free = lambda: beside if world.worker.bundle else beside + 2.53
    if stops:
        assert world.owner.make_picture(world.make, "the test") == ("offload", {"stopped": True})
        return
    refused = _refused(world, "the graphics card")
    assert refused.code == still.MEMORY and world.log == []
    assert str(refused) == ("even with the video model unloaded, the graphics card would have about 5.4 GB free, and the "
                            "image model needs about 6 GB; close other programs that use the card, then try again")


@pytest.mark.parametrize("retention, loaded, gives", [(FULL, True, 26.60), (LEAN, True, 18.11), (FULL, False, 0.0)])
@pytest.mark.parametrize("over, stops", [(-0.01, False), (0.0, True), (0.01, True)])
def test_no_pointless_stop_for_the_computer_s_memory(tmp_path, monkeypatch, retention, loaded, gives, over,
                                                     stops) -> None:  # fmt: skip
    """RAM available plus what the memory table says this worker's stop gives back (nothing before its first render),
    against the lean offload's need (LoRAs here raise it above what a loaded worker's stop gives back)."""
    need = 32.0 if loaded else 16.6
    monkeypatch.setattr(still, "host_need_gib", lambda mode, loras: need if mode == still.OFFLOAD else 9.0)
    world = World(tmp_path, 12.0, ram=round(need - gives + over, 2), loaded=loaded, retention=retention)
    if stops:
        assert world.owner.make_picture(world.make, "the test") == ("offload", {"stopped": True})
        return
    assert _refused(world, "the computer would have about").code == still.MEMORY and world.log == []


@pytest.mark.parametrize("others, ram, fits", [(1.47, 9.0, True), (1.47, 8.99, False), (1.6, 16.6, True),
                                               (1.6, 16.59, False)])  # fmt: skip
def test_each_way_counts_with_its_own_needs_so_nothing_that_fits_is_refused(tmp_path, others, ram, fits) -> None:
    """Whole needs 22.5 on the card but only 9.0 of RAM; offloaded needs 5.4 but 16.6: a 24 GiB card that holds klein
    whole alone (1.47 in use) is not refused because the offload's RAM is short; one that does not (1.6), is."""
    world = World(tmp_path, 24.0, others=others, ram=ram, loaded=False)
    if fits:
        assert world.owner.make_picture(world.make, "the test")[1] == {"stopped": True}
    else:
        _refused(world, "even with the video model unloaded, the computer")
        assert world.log == []


def test_both_short_keeps_the_worker_and_names_the_card(tmp_path) -> None:
    world = World(tmp_path, 12.0, others=8.0, ram=1.0, loaded=False)
    assert _refused(world, "the graphics card would have about").code == still.MEMORY and world.log == []


def test_a_card_too_small_even_offloaded_or_no_image_model_stops_nothing(tmp_path) -> None:
    world = World(tmp_path, 4.0, others=0.0)
    assert _refused(world, "this graphics card has 4.0 GB of memory").code == still.CARD_TOO_SMALL
    world.klein.maker.selection = lambda: (None, "no image model is installed")
    assert _refused(world, "no image model is installed").code == still.NO_IMAGE_MODEL
    assert world.log == []


@pytest.mark.parametrize("arrives, mode", [(True, "whole"), (False, "offload")])
def test_the_load_decides_from_a_reading_after_the_stop_not_from_the_expected_memory(tmp_path, arrives, mode) -> None:
    """The check before the stop counts 2.5 GiB; when that comes back late or never, the load reads the card again and
    takes what fits then, once; nothing waits or tries again."""
    world = World(tmp_path, 24.0)
    world.card_returns = arrives
    assert world.owner.make_picture(world.make, "the test") == (mode, {"stopped": True})
    assert world.log == ["stop", ALONE]


def test_memory_that_never_comes_back_is_refused_from_the_last_reading(tmp_path) -> None:
    world = World(tmp_path, 16.0, others=10.47)  # 3.0 free beside the worker: 5.5 counted, 3.0 there
    world.card_returns = False
    with pytest.raises(still.StillUnavailable):
        world.owner.make_picture(world.make, "the test")
    assert world.log == ["stop", ALONE]


def test_a_worker_whose_process_stays_never_gets_klein_beside_it(tmp_path) -> None:
    world = World(tmp_path, 24.0)
    world.worker.stuck = True
    with pytest.raises(RuntimeError, match="the video model could not be unloaded"):
        world.owner.make_picture(world.make, "the test")
    assert world.log == ["stop"] and world.owner.activity() is None


def test_a_stop_that_fails_loads_nothing_and_says_so(tmp_path) -> None:
    world = World(tmp_path, 24.0)

    def stop() -> None:
        world.log.append("stop")
        raise subprocess.TimeoutExpired("the worker", 10)

    world.worker.stop = stop
    with pytest.raises(RuntimeError, match="the video model could not be unloaded"):
        world.owner.make_picture(world.make, "the test")
    assert world.log == ["stop"] and world.owner.activity() is None


def test_a_release_that_failed_and_stopped_the_worker_is_a_swap_too(tmp_path) -> None:
    world = World(tmp_path, 31.84, ram=6.0)
    told: list = []

    def fails(retention: str) -> dict:
        raise RuntimeError("the worker exited")

    world.worker.use_retention = fails
    made, worker = world.owner.make_picture(world.make, "the test", lambda: told.append(True))
    assert made == "whole" and worker["stopped"] is True and "release_failed" in worker and told == [True]
    assert world.log == [BESIDE, "stop", ALONE]


@pytest.mark.parametrize("total", [31.84, 24.0, None])
@pytest.mark.parametrize("ram, loads", [(16.6, True), (16.59, False)])
def test_an_unreadable_card_stops_the_worker_and_loads_offloaded_on_any_card(tmp_path, total, ram, loads) -> None:
    """Its own host-RAM check still applies (the worker here is unfilled, so its stop gives back none)."""
    world = World(tmp_path, total, ram=ram, readable=False, loaded=False)
    if loads:
        assert world.owner.make_picture(world.make, "the test") == ("offload", {"stopped": True})
        assert world.log == ["stop", ALONE]
    else:
        _refused(world, "the computer would have about")
        assert world.log == []


def test_a_card_the_child_cannot_read_beside_the_worker_is_offloaded_alone(tmp_path) -> None:
    """The app read the card, then the image child could not: no whole load, the worker stops, klein offloaded alone."""
    world = World(tmp_path, 31.84)
    real = world.make

    def make(alone: bool) -> str:
        if not alone:
            world.log.append(BESIDE)
            world.readable = False
            raise still.StillUnavailable(still.MEMORY, still.CARD_UNREADABLE_TEXT, {"card_unreadable": True})
        return real(alone)

    assert world.owner.make_picture(make, "the test") == ("offload", {"stopped": True})
    assert world.log == [BESIDE, "stop", ALONE]


def test_a_larger_card_keeps_klein_whole_beside_the_worker_when_it_fits(tmp_path) -> None:
    world = World(tmp_path, 31.84)
    assert world.owner.make_picture(world.make, "the test") == ("whole", None) and world.log == [BESIDE]


@pytest.mark.parametrize("beside, mode", [(22.49, "whole"), (19.96, "offload"), (2.9, "offload"), (2.89, None)])
def test_a_larger_card_short_of_memory_stops_the_worker_and_loads_by_the_exclusive_rule(tmp_path, beside, mode) -> None:
    """Whole alone, else offloaded (ADR 0026 never offloaded on a larger card), refused before the stop when not even
    that fits (2.89 + 2.5 is 5.39)."""
    world = World(tmp_path, 31.84, ram=40.0)
    world.free = lambda: beside if world.worker.bundle else beside + 2.53
    if mode is None:
        _refused(world, "even with the video model unloaded, the graphics card")
        assert world.log == [BESIDE]
    else:
        assert world.owner.make_picture(world.make, "the test") == (mode, {"stopped": True})
        assert world.log == [BESIDE, "stop", ALONE]


def test_a_larger_card_short_of_ram_only_releases_the_worker_s_parts_before_any_stop(tmp_path) -> None:
    """W57's order: 3.0 short is covered by the parts (8.49), so the worker keeps serving."""
    world = World(tmp_path, 31.84, ram=6.0)
    made, worker = world.owner.make_picture(world.make, "the test")
    assert made == "whole" and worker["released"]["short_gib"] == 3.0 and "stopped" not in worker
    assert world.log == [BESIDE, "release parts to lean", BESIDE] and world.worker.bundle == "ltx@1"


def test_a_lean_worker_has_no_parts_to_release_so_it_stops_when_that_helps(tmp_path) -> None:
    world = World(tmp_path, 31.84, ram=6.0, retention=LEAN)
    assert world.owner.make_picture(world.make, "the test") == ("whole", {"stopped": True})
    assert world.log == [BESIDE, "stop", ALONE]
    world = World(tmp_path, 31.84, ram=6.0, loaded=False)  # unfilled: nothing to release, and a stop frees nothing
    _refused(world, "the computer would have about 6.0 GB")
    assert world.log == [BESIDE]


def test_a_release_that_is_not_enough_stops_the_worker(tmp_path) -> None:
    world = World(tmp_path, 31.84, others=8.0, ram=6.0)  # RAM 3.0 short, then the card: 21.3 free beside the worker
    made, worker = world.owner.make_picture(world.make, "the test")
    assert made == "whole" and worker["stopped"] is True and "still_short" in worker and "released" in worker
    assert world.log == [BESIDE, "release parts to lean", BESIDE, "stop", ALONE]


# --- the GPU owner: back to the video ------------------------------------------------------------------------------


class Klein(StillsCannot):
    """A resident klein on a card of ``total`` GiB; ``stuck``: its process does not go."""

    def __init__(self, total: float | None, offloaded: bool = False, stuck: bool = False) -> None:
        self.total, self.kind, self.stuck, self.loaded, self.released = total, offloaded, stuck, True, []

    def model(self):  # noqa: ANN201
        return object(), ""

    def make(self, job, *, keep_resident, exclusive=False):  # noqa: ANN001, ANN201
        raise AssertionError("no edit here")

    def preload(self, width, height, work_dir):  # noqa: ANN001, ANN201
        raise AssertionError("a preload was started")

    def resident(self) -> bool:
        return self.loaded

    def offloaded(self) -> bool:
        return self.loaded and self.kind

    def small_card(self) -> bool:
        return still.small_card(self.total)

    def release(self, reason: str) -> None:
        self.released.append(reason)
        self.loaded = self.stuck


@pytest.mark.parametrize("total, bundle, serving", [
    (24.0, "b@1", None), (24.0, "b@1", "b@1"), (24.0, None, None),  # a start, a render beside a worker, a restart
    (None, "b@1", "b@1"),  # unreadable: small
])  # fmt: skip
@pytest.mark.parametrize("offloaded", [False, True])
def test_on_a_small_card_klein_is_gone_before_any_video_work_whatever_is_free(total, bundle, serving, offloaded) -> None:
    host = Host(None, serving=serving)
    host.stills = klein = Klein(total, offloaded)
    row = _owner(host).make_room(bundle, 768, 448, "this render")
    assert row["free_gib"] == 30.0 > row["need_gib"]
    assert row["klein"] == "released" and row["small_card"] is True and not klein.resident()
    assert klein.released == ["one model at a time on this card (this render)"]


def test_video_work_does_not_start_while_klein_s_process_is_still_there() -> None:
    host = Host(None, serving=None)
    host.stills = Klein(24.0, stuck=True)
    with pytest.raises(RuntimeError, match="the image model could not be unloaded, so the video model was not started"):
        _owner(host).make_room("b@1", 768, 448, "this render")
    with pytest.raises(RuntimeError, match="the image model could not be unloaded"):
        _owner(host).clear_stills("the video model is switching")


@pytest.mark.parametrize("free, kept", [(12.29, False), (12.3, True), (12.31, True), (None, False)])
def test_on_a_larger_card_the_room_check_is_as_before(free, kept) -> None:
    host = Host(None, serving=None)
    host.stills = klein = Klein(31.84)
    host.device_free_gib = lambda: free
    row = _owner(host).make_room("b@1", 768, 448, "this render")  # 8.2 + 2.6 (the worker it starts) + 1.5
    assert row["need_gib"] == 12.3 and row["klein"] == ("kept" if kept else "released") and klein.resident() is kept
    assert set(row) == {"what", "free_gib", "need_gib", "worker_running", "klein"}


def test_klein_stays_beside_a_warm_worker_when_the_measured_render_fits() -> None:
    """ADR 0031's uncapped run on the RTX 5090: klein whole beside the idle worker that serves the bundle, 12.08 GiB
    free. A 768x448 render there took at most 6.63 GiB above the idle worker (#36), so klein stays (8.2 + 1.5 = 9.7)."""
    host = Host(None, serving="b@1")
    host.stills = klein = Klein(31.84)
    host.device_free_gib = lambda: 12.08
    row = _owner(host).make_room("b@1", 768, 448, "the next segment")
    assert row["need_gib"] == 9.7 and row["worker_running"] is True
    assert row["klein"] == "kept" and klein.resident() and klein.released == []


@pytest.mark.parametrize("serving, free, kept", [("b@1", 17.45, False), ("b@1", 17.5, True),
                                                 (None, 20.05, False), (None, 20.1, True)])  # fmt: skip
def test_a_large_render_keeps_klein_only_with_its_measured_room(serving, free, kept) -> None:
    """#127: a 1536x896 render of 20 s rose 15.92 GiB above an idle worker that had rendered (the largest of #36's
    three cases), so 16.0 + 1.5 beside a worker that serves the bundle, and 2.6 more when the turn starts one. The
    15.3 it replaces kept klein at 16.8 free."""
    host = Host(None, serving=serving)
    host.stills = klein = Klein(31.84)
    host.device_free_gib = lambda: free
    row = _owner(host).make_room("b@1", 1536, 896, "the next segment")
    assert row["need_gib"] == (17.5 if serving else 20.1)
    assert row["klein"] == ("kept" if kept else "released") and klein.resident() is kept


def test_a_klein_whose_process_has_not_exited_is_not_usable_and_is_not_joined_by_another(tmp_path) -> None:
    """(Before, it counted as resident, so a later edit could have been sent to it: see test_stuck_processes.)"""
    rig = KleinRig(tmp_path)
    rig.results.put({"ok": True, "load_s": 1.0, "seconds": 1.0, "free_gib_before": 30.0, "total_gib": 31.84,
                     "idle": {"free_gib": 15.0}})  # fmt: skip
    rig.maker.make(rig.job(), keep_resident=True)
    rig.children[0].poll = lambda: None  # the process does not go
    rig.maker.release("the test")
    assert rig.maker.process_left() and not rig.maker.resident() and rig.maker.released is None
    with pytest.raises(still.StillFailed, match="could not be unloaded"):
        rig.maker.make(rig.job(2), keep_resident=True)  # no second klein beside it
    assert len(rig.children) == 1


@pytest.mark.parametrize("total, why", [(24.0, "one model at a time on this card"),
                                        (None, "one model at a time on this card"), (31.84, None)])  # fmt: skip
def test_a_preload_never_runs_on_a_small_card_so_it_never_stops_a_worker(total, why) -> None:
    host = Host(None, serving="b@1")
    host.stills = Klein(total)
    host.snapshot = lambda: type("Snap", (), {"active": None})()
    host.renderer.stop = lambda: pytest.fail("a preload stopped the worker")
    owner = _owner(host)
    owner._prepare_klein = (768, 448, "an edit was opened", None)
    assert owner.blockers() == why


# --- training and background removal --------------------------------------------------------------------------------


def test_a_training_refuses_when_the_card_cannot_be_read(tmp_path) -> None:
    from i_am_the_director_now.training import driver, handoff

    events = driver.Events(tmp_path / "e.jsonl")
    for gpu, words in ((lambda: None, handoff.UNREADABLE_CARD),
                       (lambda: device_memory.Card(27.99, 31.84), "the GPU has 27.9 GiB free of 31.8 GiB")):
        with pytest.raises(driver.HandoffRefused) as refused:
            driver.check_handoff("train", events, gpu=gpu, host=lambda: 41.0, commit=lambda: 90.0)
        assert str(refused.value).startswith(words)
    assert driver.check_handoff("train", events, gpu=lambda: device_memory.Card(28.0, 31.84), host=lambda: 41.0,
                                commit=lambda: 90.0)["ok"]  # fmt: skip
    assert handoff.shortfall({"vram_free_gib": None, "host_avail_gib": 40.0}, 28.0, 9.0) == handoff.UNREADABLE_CARD
    assert handoff.shortfall({"vram_free_gib": 28.0, "host_avail_gib": None}, 28.0, 9.0) is None


@pytest.mark.parametrize("card, words", [
    (Smi(), "the graphics card's free memory could not be read"),
    (Smi(("GPU-a", 5.9, 31.84)), "the GPU has 5.9 GiB free; the background step needs 6 GiB"),
    (Smi(("GPU-a", 6.0, 31.84)), None),
])  # fmt: skip
def test_the_background_step_reads_the_card_device_wide_and_refuses_when_it_cannot(tmp_path, monkeypatch, card,
                                                                                   words) -> None:  # fmt: skip
    import torch

    from i_am_the_director_now.models import birefnet
    from i_am_the_director_now.training import backgrounds

    class Loaded(Exception):
        pass

    def load(*a, **k):  # noqa: ANN002, ANN003, ANN202
        raise Loaded

    monkeypatch.setattr(subprocess, "run", card)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (30 * GIB, 32 * GIB))  # torch's own view: not asked
    monkeypatch.setattr(birefnet, "load_model", load)
    request = tmp_path / "request.json"
    request.write_text(json.dumps({"mode": "grey", "model": "m", "items": []}), encoding="utf-8")
    events = type("E", (), {"emit": lambda self, *a, **k: None})()
    with pytest.raises(Loaded if words is None else RuntimeError, match=words):
        backgrounds.run_request(request, events)
