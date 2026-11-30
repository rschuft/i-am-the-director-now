"""The computer's memory (post-S13 W56, ADR 0027): the one table of measured needs, the check before the video worker
fills its weights (enough, RAM short, commit short, the 4-bit file, a model switch), its place on the GPU lane, the
plain words, and the worker's own failure when the memory runs short after the check (``HOST_MEMORY``). W57 (ADR 0028):
the choice between the full and the lean worker, and the release of a full worker's optional parts before a stop.

The computer's memory is always injected (``runtime.host_memory`` or a stub host); nothing here reads or fills the
machine's."""

from __future__ import annotations

import dataclasses
import io
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from i_am_the_director_now import host_memory
from i_am_the_director_now.host_memory import FP8, FULL, LEAN, NVFP4, HostMemoryError, Memory
from i_am_the_director_now.application.runtime_gpu import GpuOwner
from i_am_the_director_now.application.runtime_ports import RendererCannot, StillsCannot
from i_am_the_director_now.domain.types import Phase
from i_am_the_director_now.imagegen import still
from i_am_the_director_now.inference import protocol, worker
from i_am_the_director_now.inference.client import WorkerJobError, WorkerMemoryError
from i_am_the_director_now.inference.engine import HostMemoryShort
from i_am_the_director_now.inference.protocol import ErrorMessage, LengthRequest

from .test_scene_model import Site
from .test_scene_runtime import GPU, SEED, TIMEOUT

# The reference PC before the worker loads (W54/W55: 46.1-46.4 GiB available with the director loaded, about 18-19
# committed), a 32 GB PC with the director loaded, and the reference PC with a warm FP8 worker (W54: 18.5 available).
OWNER = Memory(total_gib=61.6, avail_gib=46.0, commit_gib=20.0, commit_limit_gib=100.6)
SMALL = Memory(total_gib=31.7, avail_gib=22.0, commit_gib=12.0, commit_limit_gib=47.7)
OWNER_WARM = Memory(total_gib=61.6, avail_gib=18.5, commit_gib=52.0, commit_limit_gib=100.6)
# W57: a 48 GB PC (47.6 GiB as Windows reports it) with the director loaded.
MID = Memory(total_gib=47.6, avail_gib=36.0, commit_gib=15.0, commit_limit_gib=80.0)


def checked(memory: Memory | None, mode: str, **kw) -> HostMemoryError | None:  # noqa: ANN003
    """The check as the lane makes it: the retention chosen for this memory, then its need."""
    return host_memory.video_shortfall(memory, mode, retention=host_memory.video_retention(memory, mode, **kw), **kw)


# --- the table ----------------------------------------------------------------------------------------------------


def test_the_needs_are_the_measured_ones_plus_the_margin() -> None:
    """Each checked need is the largest measured value plus 0.7 GiB, rounded up to 0.1; the checks add the 6 GiB floor
    to both RAM and commit; the doctor's thresholds are the app's peak beside Windows plus the floor."""
    assert host_memory.with_margin(31.71) == 32.5 and host_memory.with_margin(2.2) == 2.9
    assert host_memory.VIDEO_WORKER == {FP8: host_memory.Need(32.7, 42.7), NVFP4: host_memory.Need(24.3, 33.2)}
    assert host_memory.VIDEO_RETAINED_GIB == {FP8: 26.60, NVFP4: 20.00}
    assert host_memory.video_need(FP8) == host_memory.Need(38.7, 48.7)
    assert host_memory.video_need(NVFP4) == host_memory.Need(30.3, 39.2)
    assert host_memory.video_need(NVFP4, 1.5) == host_memory.Need(31.8, 40.7)
    assert (host_memory.RAM_RECOMMENDED_GIB, host_memory.COMMIT_RECOMMENDED_GIB) == (52.1, 82.9)
    # W57: the lean worker keeps the transformer only; a release gives the rest back.
    assert host_memory.VIDEO_WORKER_LEAN == {FP8: host_memory.Need(24.1, 33.0), NVFP4: host_memory.Need(17.5, 28.8)}
    assert host_memory.VIDEO_RETAINED_LEAN_GIB == {FP8: 18.11, NVFP4: 11.51}
    assert host_memory.VIDEO_PARTS_GIB == {FP8: 8.49, NVFP4: 8.49}
    assert host_memory.video_need(FP8, retention=LEAN) == host_memory.Need(30.1, 39.0)
    assert host_memory.video_need(NVFP4, retention=LEAN) == host_memory.Need(23.5, 34.8)
    assert (host_memory.retained_gib(FP8), host_memory.retained_gib(NVFP4, LEAN)) == (26.60, 11.51)
    assert host_memory.RAM_LEAN_GIB == 46.0  # W59: the lean need (30.1, the floor included) beside Windows and the director
    assert (host_memory.LEAN_RENDER_S, host_memory.LEAN_PROMPT_S) == (1, 6)
    # The image model's host-RAM figures live in the table; its checks keep their names.
    assert still.HOST_FLOOR_GIB == host_memory.HOST_FLOOR_GIB == 6.0
    assert (still.KLEIN_HOST_LOAD_GIB, still.KLEIN_OFFLOAD_HOST_GIB) == (host_memory.IMAGE_LOAD_GIB,
                                                                         host_memory.IMAGE_OFFLOAD_GIB) == (3.0, 17.9)  # fmt: skip
    assert still.KLEIN_LEAN_HOST_GIB == host_memory.IMAGE_OFFLOAD_LEAN_GIB == 10.6  # W58 (ADR 0029)
    assert still.gb is host_memory.gb and still.gb(33.3) == "33" and still.gb(3.33) == "3.3"


def test_the_computers_memory_is_read_with_its_commit_limit() -> None:
    now = host_memory.read()
    if now is None:
        pytest.skip("not Windows")
    assert 0 < now.avail_gib <= now.total_gib and 0 < now.commit_gib <= now.commit_limit_gib
    assert now.commit_limit_gib >= now.total_gib * 0.5 and now.commit_avail_gib == now.commit_limit_gib - now.commit_gib


# --- the check ----------------------------------------------------------------------------------------------------


def test_the_reference_pc_loads_the_video_model_in_normal_use() -> None:
    """Never refused on the owner's PC: before the worker loads (W54 46.4, W55 46.2 GiB available), with the image model
    resident whole beside the director (2 GiB less), and when a warm worker is switched to another model file (its
    retained weights come back first)."""
    for mode in (FP8, NVFP4):
        assert host_memory.video_shortfall(OWNER, mode) is None
        assert host_memory.video_shortfall(Memory(61.6, 44.0, 44.0, 100.6), mode) is None
    for running, picked in ((FP8, NVFP4), (NVFP4, FP8), (FP8, FP8)):
        warm = OWNER_WARM if running == FP8 else Memory(61.6, 25.2, 45.1, 100.6)  # W55 nvfp4 after its first render
        assert host_memory.video_shortfall(warm, picked, credit_gib=host_memory.VIDEO_RETAINED_GIB[running]) is None
    assert host_memory.video_shortfall(None, FP8) is None  # unreadable: nothing to compare


def test_too_little_ram_is_refused_in_plain_words() -> None:
    """Refused only below what even the lean worker needs (W57); the words name that need."""
    refused = checked(SMALL, FP8)
    assert isinstance(refused, HostMemoryError) and refused.short == host_memory.RAM
    assert str(refused) == ("The computer has 22 GB of memory available; loading the video model needs 30 GB. Close "
                            "other programs, then try again.")  # fmt: skip
    assert refused.figures["need_ram_gib"] == 30.1 and refused.figures["avail_gib"] == 22.0
    assert refused.figures["retention"] == LEAN
    # Short for the default file while the 4-bit one would load now: it is named, with its need and where it is picked.
    hint = checked(Memory(47.6, 27.0, 15.0, 80.0), FP8)
    assert str(hint) == ("The computer has 27 GB of memory available; loading the video model needs 30 GB. Close other "
                         "programs, or pick the 4-bit model file (it needs 24 GB) in Settings > Models > Video.")  # fmt: skip
    # The 4-bit file picked: its own need decides, and nothing smaller is offered.
    assert checked(Memory(47.6, 27.0, 15.0, 80.0), NVFP4) is None
    four = checked(Memory(47.6, 23.0, 15.0, 80.0), NVFP4)
    assert str(four) == ("The computer has 23 GB of memory available; loading the video model needs 24 GB. Close other "
                         "programs, then try again.")  # fmt: skip
    # Its LoRAs' run-time factors are page-locked beside it: they count.
    lora = checked(Memory(47.6, 24.0, 15.0, 80.0), NVFP4, extra_gib=1.5)
    assert lora is not None and lora.figures["need_ram_gib"] == 25.0
    # The full need: the 4-bit file is named with its lean need, the smallest way it loads (W59).
    full = host_memory.video_shortfall(Memory(61.6, 33.0, 15.0, 100.0), FP8)
    assert str(full) == ("The computer has 33 GB of memory available; loading the video model needs 39 GB. Close other "
                         "programs, or pick the 4-bit model file (it needs 24 GB) in Settings > Models > Video.")  # fmt: skip


def test_too_little_commit_is_refused_with_the_page_file_fix() -> None:
    """Enough RAM but a small page file: Windows cannot commit the worker's weights and card memory. W57: below the full
    need the worker runs lean, so only the lean commit need refuses."""
    assert host_memory.video_retention(Memory(61.6, 46.0, 20.0, 60.0), FP8) == LEAN  # 40 left, 48.7 for full
    assert checked(Memory(61.6, 46.0, 20.0, 60.0), FP8) is None
    refused = checked(Memory(61.6, 46.0, 20.0, 54.7), FP8)  # 34.7 left: the 4-bit file lean needs 34.8
    assert refused is not None and refused.short == host_memory.COMMIT
    assert str(refused) == ("Windows can give the app 35 GB more memory (RAM plus page file); the video model needs 39 "
                            "GB. Close other programs, or let Windows size the page file (Advanced system settings > "
                            "Virtual memory).")  # fmt: skip
    # W59: with 34.8 left the 4-bit file would load: it is named beside closing programs and a larger page file.
    named = checked(Memory(61.6, 46.0, 20.0, 54.8), FP8)
    assert named is not None and named.short == host_memory.COMMIT
    assert str(named) == ("Windows can give 35 GB more (RAM plus page file); the video model needs 39 GB. Close "
                          "programs, enlarge the page file, or pick the 4-bit model (35 GB) in Settings > Models > "
                          "Video.")  # fmt: skip
    assert checked(Memory(61.6, 46.0, 20.0, 59.0), FP8) is None  # 39.0 left: exactly enough for lean
    assert checked(Memory(61.6, 46.0, 20.0, 54.8), NVFP4) is None  # the 4-bit file lean: 34.8
    assert host_memory.video_shortfall(Memory(61.6, 46.0, 20.0, 68.7), FP8) is None  # 48.7 left: exactly enough full


def test_the_plain_texts_fit_the_pages_status_line() -> None:
    """The page shows a failure's first 200 characters (``crashRules.plainError``): every text fits with three-digit
    figures, and none names a slice code, an exception or a GiB."""
    texts = [str(host_memory.video_shortfall(Memory(512, 100.0, 50, 900), FP8, extra_gib=900)),
             host_memory.ram_short_text(150.0, 137.6, four_bit_gib=130.3),
             host_memory.commit_short_text(150.0, 846.8), host_memory.FILL_FAILED,
             host_memory.commit_short_text(150.0, 139.0, four_bit_gib=134.8)]  # fmt: skip
    for text in texts:
        assert len(text) <= 200, text
        assert "GiB" not in text and "W56" not in text and "Error" not in text and text.endswith(".")


# --- on the GPU lane ----------------------------------------------------------------------------------------------


class Renderer(RendererCannot):
    def __init__(self, serving: str | None) -> None:
        self.running = serving

    def serving(self) -> str | None:
        return self.running

    def render(self, request, *, timeout_s: float, on_progress=None):  # noqa: ANN001, ANN201
        pytest.fail("the check never renders")


class KeepingRenderer(Renderer):
    """W57: a worker client that keeps weights: what it was told (``use_retention``) and what a release gives back."""

    def __init__(self, serving: str | None, retention: str | None = FULL, answer: dict | None = None,
                 fails: bool = False) -> None:  # fmt: skip
        super().__init__(serving)
        self.kept = retention if serving is not None else None
        self.told: list[str] = []
        self.stops = 0
        self.answer = answer
        self.fails = fails

    def retention(self) -> str | None:
        return self.kept

    def use_retention(self, retention: str) -> dict | None:
        self.told.append(retention)
        if self.fails:
            raise RuntimeError("the GPU worker could not release its optional parts (it exited); it was stopped")
        if retention == LEAN and self.kept == FULL:
            self.kept = LEAN
            return self.answer
        return None

    def stop(self) -> None:
        self.stops += 1


class Host:
    def __init__(self, memory: Memory | None, serving: str | None = None, loaded: bool = True,
                 modes: dict[str, tuple[str, float]] | None = None) -> None:  # fmt: skip
        self.renderer = Renderer(serving)
        self.stills = None
        self.closed = False
        self.device_free_gib = lambda: 30.0
        self.reads = 0
        self.memory = memory
        self.loaded = loaded
        self.modes = modes or {}
        self.lora_factors = 0.0

    def host_memory(self) -> Memory | None:
        self.reads += 1
        return self.memory

    def worker_loaded(self) -> bool:
        return self.loaded

    def video_mode(self, bundle_id: str) -> tuple[str, float]:
        return self.modes.get(bundle_id, (FP8, 0.0))

    def four_bit_extra(self, bundle_id: str) -> float:
        return self.lora_factors


def _owner(host: Host) -> GpuOwner:
    lock = threading.RLock()
    return GpuOwner(host, lock=lock, changed=threading.Condition(lock), run=lambda item: None, done=lambda item: None,
                    fault=lambda m: pytest.fail(m), indicator=lambda _: None, clock=lambda: 0.0,
                    work_dir=lambda j: None, discard_work=lambda j: None)  # fmt: skip


def test_the_lane_checks_only_a_worker_that_will_fill_its_weights() -> None:
    warm = Host(SMALL, serving="b@1", loaded=True)
    assert _owner(warm).check_video_memory("b@1", "this render") is None and warm.reads == 0  # filled: nothing read
    cold = Host(OWNER, serving=None)
    row = _owner(cold).check_video_memory("b@1", "this render")
    assert row == {"what": "this render", "mode": FP8, "retention": FULL, "need_ram_gib": 38.7, "need_commit_gib": 48.7,
                   "credit_gib": 0.0, "total_gib": 61.6, "avail_gib": 46.0, "commit_avail_gib": 80.6,
                   "loaded": "checked"}  # fmt: skip
    started = Host(OWNER, serving="b@1", loaded=False)  # a worker started (a crash restart) that has not rendered
    assert _owner(started).check_video_memory("b@1", "this render")["credit_gib"] == 0.0
    cannot = Host(SMALL)
    cannot.renderer = RendererCannot()  # a renderer with no worker of its own
    assert _owner(cannot).check_video_memory("b@1", "this render") is None and cannot.reads == 0


def test_the_lane_refuses_a_fill_that_does_not_fit_and_credits_a_switched_workers_weights() -> None:
    with pytest.raises(HostMemoryError) as short:
        _owner(Host(SMALL)).check_video_memory("b@1", "this render")
    assert short.value.short == host_memory.RAM and "needs 30 GB" in str(short.value)  # W57: the lean need
    # The owner's warm FP8 worker, the 4-bit file picked: its 26.6 GiB come back when the GPU client switches.
    switch = Host(OWNER_WARM, serving="fp8@1", loaded=True, modes={"nvfp4@1": (NVFP4, 0.0)})
    row = _owner(switch).check_video_memory("nvfp4@1", "this render")
    assert row["credit_gib"] == 26.6 and row["mode"] == NVFP4 and row["loaded"] == "checked"
    # A running worker that never rendered holds little: no credit, so the same memory is short.
    with pytest.raises(HostMemoryError):
        _owner(Host(OWNER_WARM, serving="fp8@1", loaded=False)).check_video_memory("nvfp4@1", "this render")
    # The NVFP4 worker's 20 GiB when the default file is picked again.
    back = Host(Memory(61.6, 25.2, 45.1, 100.6), serving="nvfp4@1", loaded=True, modes={"nvfp4@1": (NVFP4, 0.0)})
    assert _owner(back).check_video_memory("fp8@1", "this render")["credit_gib"] == 20.0


class OffloadedKlein(StillsCannot):
    """A resident offloaded klein: its host RAM comes back on the host's next memory read once it is released."""

    def __init__(self, host: Host, gives_back: float = host_memory.IMAGE_OFFLOAD_GIB, offloaded: bool = True) -> None:
        self.host, self.gives_back, self.kind, self.released = host, gives_back, offloaded, []
        host.stills = self

    def model(self):  # noqa: ANN201
        return None, "not used here"

    def make(self, job, *, keep_resident: bool):  # noqa: ANN001, ANN201
        raise AssertionError("no edit is made here")

    def resident(self) -> bool:
        return not self.released

    def offloaded(self) -> bool:
        return self.resident() and self.kind

    def release(self, reason: str) -> None:
        self.released.append(reason)
        m = self.host.memory
        assert m is not None
        self.host.memory = dataclasses.replace(m, avail_gib=m.avail_gib + self.gives_back,
                                               commit_gib=m.commit_gib - self.gives_back)  # fmt: skip


def test_a_fill_takes_the_offloaded_kleins_host_ram_before_it_runs_lean_or_is_refused() -> None:
    """W59 (read in W58, reproduced here): a worker of this bundle runs but has not filled its weights, so the
    hand-over keeps the offloaded klein beside it (the card has room), and the first fill is measured with klein's
    weights still in RAM. The app releases its own klein before it picks the lean way or refuses the load."""
    # The reference PC with klein (17.9 GiB) in RAM: full fits once klein is gone (28.1 + 17.9 = 46.0 available).
    host = Host(Memory(61.6, 28.1, 37.9, 100.6), serving="b@1", loaded=False)
    klein = OffloadedKlein(host)
    owner = _owner(host)
    room = owner.make_room("b@1", 768, 448, "this render")
    assert room is not None and room["klein"] == "kept" and room["worker_running"] is True  # the gap: it stays
    row = owner.check_video_memory("b@1", "this render")
    assert row is not None and row["retention"] == FULL and row["klein"] == "released" and row["avail_gib"] == 46.0
    assert len(klein.released) == 1 and "before the video model loads" in klein.released[0]
    # Short even for lean with klein in RAM, and fine without it: loaded lean instead of refused.
    short = Host(Memory(47.6, 20.0, 20.0, 80.0), serving="b@1", loaded=False)
    OffloadedKlein(short)
    row = _owner(short).check_video_memory("b@1", "this render")
    assert row is not None and row["retention"] == LEAN and row["klein"] == "released"
    # Still short without klein: released, then refused with the figures after the release.
    dry = Host(Memory(31.7, 4.0, 20.0, 60.0), serving="b@1", loaded=False)
    OffloadedKlein(dry)
    with pytest.raises(HostMemoryError) as refused:
        _owner(dry).check_video_memory("b@1", "this render")
    assert refused.value.figures["avail_gib"] == 21.9


def test_the_klein_stays_when_releasing_it_would_change_nothing() -> None:
    """Klein stays when the fill has room beside it, when a small PC's lean load fits beside it (releasing it would
    not make the load full), when it is whole on the card (its host RAM is not the weights), and when nothing fills."""
    roomy = Host(OWNER, serving="b@1", loaded=False)
    small = Host(Memory(47.6, 31.0, 20.0, 80.0), serving="b@1", loaded=False)
    for host in (roomy, small):
        klein = OffloadedKlein(host)
        row = _owner(host).check_video_memory("b@1", "this render")
        assert row is not None and "klein" not in row and klein.released == []
    whole = Host(Memory(61.6, 34.0, 37.9, 100.6), serving="b@1", loaded=False)
    klein = OffloadedKlein(whole, offloaded=False)
    row = _owner(whole).check_video_memory("b@1", "this render")
    assert row is not None and row["retention"] == LEAN and klein.released == []
    warm = Host(Memory(31.7, 4.0, 20.0, 60.0), serving="b@1", loaded=True)
    klein = OffloadedKlein(warm)
    assert _owner(warm).check_video_memory("b@1", "this render") is None and klein.released == []

def test_an_opening_that_does_not_fit_fails_in_plain_words_before_anything_reaches_the_worker(tmp_path) -> None:
    """The scene start's render is refused on the lane (no length prediction, no request); the page shows the plain
    words; with the memory back, the next start renders and records the check; a warm worker is not checked again."""
    site = Site(tmp_path)
    rt = site.start()
    try:
        rt.host_memory = lambda: SMALL
        failed = rt.wait_for_revision(rt.submit_seed(site.image, SEED), TIMEOUT)
        assert failed.status is Phase.FAILED
        assert failed.error.startswith("HostMemoryError: The computer has 22 GB of memory available; loading the video "
                                       "model needs 30 GB.")  # fmt: skip
        assert site.renderer.requests == [] and site.renderer.running is None
        rt.host_memory = lambda: OWNER
        opening = site.published(rt.submit_seed(site.image, SEED))
        assert opening.recipe["host_memory"]["loaded"] == "checked"
        assert opening.recipe["host_memory"]["need_ram_gib"] == 38.7
        assert opening.recipe["host_memory"]["retention"] == FULL
        rt.host_memory = lambda: SMALL  # the worker is filled now: its next render is not checked
        assert "host_memory" not in site.published(rt.submit_instruction("pours the wine")).recipe
        assert [r.model_bundle_id for r in site.renderer.requests] == [GPU, GPU]
    finally:
        rt.close()


# --- the transformer's mode ---------------------------------------------------------------------------------------


def test_the_mode_follows_the_transformer_files_format_and_counts_its_loras_factors(tmp_path: Path) -> None:
    from safetensors.numpy import save_file

    from i_am_the_director_now.application.models_in_use import video_memory_mode
    from i_am_the_director_now.models.overrides import LTX_SLOTS

    lora = tmp_path / "lora.safetensors"
    save_file({"a.lora_A.weight": np.zeros((16, 4096), np.float32), "a.lora_B.weight": np.zeros((4096, 16), np.float32),
               "a.alpha": np.zeros((), np.float32)}, str(lora))  # fmt: skip
    kept = SimpleNamespace(kept=("blocks.0.weight",))

    def bundle(fmt, strength=1.0):  # noqa: ANN001, ANN202
        return SimpleNamespace(identity=(SimpleNamespace(role=LTX_SLOTS["transformer"], weight_format=fmt),),
                               loras=(SimpleNamespace(path=lora, strength=strength),))  # fmt: skip

    assert video_memory_mode(None) == (FP8, 0.0)
    assert video_memory_mode(bundle(None)) == (FP8, 0.0)  # BF16 cast to FP8: LoRAs fused into the retained weights
    assert video_memory_mode(bundle(kept)) == (NVFP4, 0.1)  # 2 x 16 x 4096 BF16 = 0.25 MiB, rounded up to 0.1 GiB
    assert video_memory_mode(bundle(kept, strength=0.0)) == (NVFP4, 0.0)


# --- the worker's own failure (the race after the check) ------------------------------------------------------------


def test_the_workers_host_memory_error_is_plain_and_fatal() -> None:
    message = protocol.decode_worker_message(protocol.encode(ErrorMessage("e0001-r000001-opening", "HOST_MEMORY",
                                                                          "could not page-lock 1 host bytes", True)))  # fmt: skip
    error = WorkerMemoryError(message)
    assert isinstance(error, WorkerJobError) and error.code == "HOST_MEMORY" and error.fatal
    assert str(error) == host_memory.FILL_FAILED and error.detail == "could not page-lock 1 host bytes"
    assert f"{type(error).__name__}: {error}".startswith("WorkerMemoryError: The computer ran out of memory")


class _ShortEngine:
    model_bundle_id = GPU

    def predict_length(self, prompt: str, fps: int) -> None:
        raise HostMemoryShort("could not page-lock 6346997760 host bytes")


def test_a_length_request_whose_fill_runs_short_ends_the_worker() -> None:
    """The prompt encoder's fill (the first a length prediction does) running short is answered as a fatal error and the
    worker exits, so everything it filled goes back."""
    out = io.BytesIO()
    w = worker.Worker(engine=_ShortEngine(), out=worker.ProtocolOut(out), generation=1, roots=())  # type: ignore[arg-type]
    assert w.length(LengthRequest("e0001-r000001-opening", GPU, "a prompt", 24)) == worker.EXIT_FATAL
    (sent,) = [protocol.decode_worker_message(line) for line in out.getvalue().splitlines(keepends=True)]
    assert isinstance(sent, ErrorMessage) and (sent.code, sent.fatal) == ("HOST_MEMORY", True)


# --- W57: the full or the lean worker, and the release before a stop -------------------------------------------------


def test_the_worker_runs_lean_when_the_computer_is_too_small_or_short_now() -> None:
    """Full only on a computer large enough for the app's whole budget with the full need there now; lean otherwise
    (total RAM below 52.1 GiB, or available RAM or commit low); unreadable memory: full, as before."""
    assert host_memory.video_retention(OWNER, FP8) == FULL and host_memory.video_retention(OWNER, NVFP4) == FULL
    assert host_memory.video_retention(MID, FP8) == LEAN  # a 48 GB PC: always lean
    assert host_memory.video_retention(Memory(47.6, 47.0, 10.0, 90.0), NVFP4) == LEAN
    assert host_memory.video_retention(Memory(61.6, 38.6, 20.0, 100.6), FP8) == LEAN  # 38.7 needed for full
    assert host_memory.video_retention(Memory(61.6, 38.7, 20.0, 100.6), FP8) == FULL
    assert host_memory.video_retention(Memory(52.1, 46.0, 20.0, 100.6), FP8) == FULL  # the budget's own size
    assert host_memory.video_retention(Memory(61.6, 46.0, 20.0, 68.6), FP8) == LEAN  # commit: 48.7 needed for full
    assert host_memory.video_retention(None, FP8) == FULL
    # A switched worker's retained weights count as they do for the need.
    assert host_memory.video_retention(OWNER_WARM, FP8, credit_gib=26.6) == FULL
    assert checked(MID, FP8) is None  # the 48 GB PC loads the default file, lean
    assert checked(MID, NVFP4) is None


def test_the_lane_tells_the_worker_how_to_keep_its_weights_before_it_fills() -> None:
    owner = KeepingRenderer(None)
    host = Host(OWNER)
    host.renderer = owner
    assert _owner(host).check_video_memory("b@1", "this render")["retention"] == FULL and owner.told == [FULL]
    mid = KeepingRenderer(None)
    host = Host(MID)
    host.renderer = mid
    row = _owner(host).check_video_memory("b@1", "this render")
    assert (row["retention"], row["need_ram_gib"], row["need_commit_gib"], row["total_gib"]) == (LEAN, 30.1, 39.0, 47.6)
    assert mid.told == [LEAN] and "released" not in row
    # A worker started (a crash restart) that has not rendered yet: told now; its answer is recorded.
    started = KeepingRenderer("b@1", answer={"freed_gib": 0.0, "retained_gib": 0.0, "ms": 1.0})
    host = Host(MID, loaded=False)
    host.renderer = started
    assert _owner(host).check_video_memory("b@1", "this render")["released"] == {"freed_gib": 0.0, "retained_gib": 0.0,
                                                                                 "ms": 1.0}  # fmt: skip
    # Refused: nothing is told.
    small = KeepingRenderer(None)
    host = Host(SMALL)
    host.renderer = small
    with pytest.raises(HostMemoryError):
        _owner(host).check_video_memory("b@1", "this render")
    assert small.told == []
    # A switch away from a lean worker gets back what it keeps.
    lean = KeepingRenderer("fp8@1", retention=LEAN)
    host = Host(Memory(47.6, 20.0, 40.0, 80.0), serving="fp8@1", modes={"nvfp4@1": (NVFP4, 0.0)})
    host.renderer = lean
    row = _owner(host).check_video_memory("nvfp4@1", "this render")
    assert row["credit_gib"] == 18.11 and row["retention"] == LEAN


RELEASED = {"freed_gib": 8.49, "retained_gib": 18.11, "ms": 1018.5}


@pytest.mark.parametrize("short, retention, loaded, released", [
    (6.81, FULL, True, True),  # W57 release1: the offloaded image model 6.81 GiB short beside the full worker
    (8.49, FULL, True, True),  # exactly what the parts give back
    (8.5, FULL, True, False),  # more than that: the worker stops (as before)
    (6.81, LEAN, True, False),  # a lean worker has nothing more to give: it stops
    (6.81, FULL, False, False),  # a worker that never rendered holds nothing: it stops
    (None, FULL, True, False),  # the card's memory short, not the host's: the rule as before
])  # fmt: skip
def test_a_full_worker_releases_its_optional_parts_instead_of_stopping_when_that_is_enough(short, retention, loaded,
                                                                                            released) -> None:  # fmt: skip
    renderer = KeepingRenderer("b@1", retention=retention, answer=dict(RELEASED))
    host = Host(OWNER_WARM, serving="b@1", loaded=loaded)
    host.renderer = renderer
    row = _owner(host).release_parts(short, "the image model's load")
    if released:
        assert row == {"what": "the image model's load", "short_gib": short, "parts_gib": 8.49, **RELEASED,
                       "wall_ms": 0.0} and renderer.told == [LEAN] and renderer.kept == LEAN  # fmt: skip
    else:
        assert row is None and renderer.told == []
    assert renderer.stops == 0  # the caller stops the worker when nothing was released


def test_a_release_that_fails_stops_the_worker_and_says_so() -> None:
    renderer = KeepingRenderer("b@1", fails=True)
    host = Host(OWNER_WARM, serving="b@1")
    host.renderer = renderer
    row = _owner(host).release_parts(5.0, "the image model's load")
    assert row["stopped"] is True and "could not release" in row["failed"] and renderer.stops == 1
    cannot = Host(OWNER_WARM, serving="b@1")  # a renderer whose worker keeps nothing: nothing to release
    cannot.renderer = Renderer("b@1")
    assert _owner(cannot).release_parts(5.0, "the image model's load") is None
