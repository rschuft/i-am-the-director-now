"""The computer's memory (post-S13 W56, ADR 0027): the one table of measured needs, the check before the video worker
fills its weights (enough, RAM short, commit short, the 4-bit file, a model switch), its place on the GPU lane, the
plain words, and the worker's own failure when the memory runs short after the check (``HOST_MEMORY``).

The computer's memory is always injected (``runtime.host_memory`` or a stub host); nothing here reads or fills the
machine's."""

from __future__ import annotations

import io
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from i_am_the_director_now import host_memory
from i_am_the_director_now.host_memory import FP8, NVFP4, HostMemoryError, Memory
from i_am_the_director_now.application.runtime_gpu import GpuOwner
from i_am_the_director_now.application.runtime_ports import RendererCannot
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


# --- the table ----------------------------------------------------------------------------------------------------


def test_the_needs_are_the_measured_ones_plus_the_margin() -> None:
    """Each checked need is the largest measured value plus 0.7 GiB, rounded up to 0.1; the checks add the 6 GiB floor
    to both RAM and commit; the doctor's thresholds are the app's peak beside Windows plus the floor."""
    assert host_memory.with_margin(31.71) == 32.5 and host_memory.with_margin(2.2) == 2.9
    assert host_memory.VIDEO_WORKER == {FP8: host_memory.Need(32.5, 41.3), NVFP4: host_memory.Need(24.3, 33.2)}
    assert host_memory.VIDEO_RETAINED_GIB == {FP8: 26.60, NVFP4: 20.00}
    assert host_memory.video_need(FP8) == host_memory.Need(38.5, 47.3)
    assert host_memory.video_need(NVFP4) == host_memory.Need(30.3, 39.2)
    assert host_memory.video_need(NVFP4, 1.5) == host_memory.Need(31.8, 40.7)
    assert (host_memory.RAM_RECOMMENDED_GIB, host_memory.COMMIT_RECOMMENDED_GIB) == (52.1, 82.9)
    # The image model's host-RAM figures live in the table; its checks keep their names.
    assert still.HOST_FLOOR_GIB == host_memory.HOST_FLOOR_GIB == 6.0
    assert (still.KLEIN_HOST_LOAD_GIB, still.KLEIN_OFFLOAD_HOST_GIB) == (host_memory.IMAGE_LOAD_GIB,
                                                                         host_memory.IMAGE_OFFLOAD_GIB) == (3.0, 17.9)  # fmt: skip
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
    refused = host_memory.video_shortfall(SMALL, FP8)
    assert isinstance(refused, HostMemoryError) and refused.short == host_memory.RAM
    assert str(refused) == ("The computer has 22 GB of memory available; loading the video model needs 38 GB. Close "
                            "other programs, then try again.")  # fmt: skip
    assert refused.figures["need_ram_gib"] == 38.5 and refused.figures["avail_gib"] == 22.0
    # Short for the default file while the 4-bit one would load now: it is named, with its need and where it is picked.
    hint = host_memory.video_shortfall(Memory(47.6, 33.0, 15.0, 80.0), FP8)
    assert str(hint) == ("The computer has 33 GB of memory available; loading the video model needs 38 GB. Close other "
                         "programs, or pick the 4-bit model file (it needs 30 GB) in Settings > Models > Video.")  # fmt: skip
    # The 4-bit file picked: its own need decides, and nothing smaller is offered.
    assert host_memory.video_shortfall(Memory(47.6, 33.0, 15.0, 80.0), NVFP4) is None
    four = host_memory.video_shortfall(Memory(47.6, 29.0, 15.0, 80.0), NVFP4)
    assert str(four) == ("The computer has 29 GB of memory available; loading the video model needs 30 GB. Close other "
                         "programs, then try again.")  # fmt: skip
    # Its LoRAs' run-time factors are page-locked beside it: they count.
    lora = host_memory.video_shortfall(Memory(47.6, 31.0, 15.0, 80.0), NVFP4, extra_gib=1.5)
    assert lora is not None and lora.figures["need_ram_gib"] == 31.8


def test_too_little_commit_is_refused_with_the_page_file_fix() -> None:
    """Enough RAM but a small page file: Windows cannot commit the worker's weights and card memory."""
    refused = host_memory.video_shortfall(Memory(61.6, 46.0, 20.0, 60.0), FP8)
    assert refused is not None and refused.short == host_memory.COMMIT
    assert str(refused) == ("Windows can give the app 40 GB more memory (RAM plus page file); the video model needs 47 "
                            "GB. Close other programs, or let Windows size the page file (Advanced system settings > "
                            "Virtual memory).")  # fmt: skip
    assert host_memory.video_shortfall(Memory(61.6, 46.0, 20.0, 67.3), FP8) is None  # 47.3 left: exactly enough
    assert host_memory.video_shortfall(Memory(61.6, 46.0, 20.0, 59.2), NVFP4) is None  # the 4-bit file: 39.2


def test_the_plain_texts_fit_the_pages_status_line() -> None:
    """The page shows a failure's first 200 characters (``crashRules.plainError``): every text fits with three-digit
    figures, and none names a slice code, an exception or a GiB."""
    texts = [str(host_memory.video_shortfall(Memory(512, 100.0, 50, 900), FP8, extra_gib=900)),
             host_memory.ram_short_text(150.0, 137.6, four_bit_gib=130.3),
             host_memory.commit_short_text(150.0, 846.8), host_memory.FILL_FAILED]  # fmt: skip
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

    def host_memory(self) -> Memory | None:
        self.reads += 1
        return self.memory

    def worker_loaded(self) -> bool:
        return self.loaded

    def video_mode(self, bundle_id: str) -> tuple[str, float]:
        return self.modes.get(bundle_id, (FP8, 0.0))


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
    assert row == {"what": "this render", "mode": FP8, "need_ram_gib": 38.5, "need_commit_gib": 47.3, "credit_gib": 0.0,
                   "avail_gib": 46.0, "commit_avail_gib": 80.6, "loaded": "checked"}  # fmt: skip
    started = Host(OWNER, serving="b@1", loaded=False)  # a worker started (a crash restart) that has not rendered
    assert _owner(started).check_video_memory("b@1", "this render")["credit_gib"] == 0.0
    cannot = Host(SMALL)
    cannot.renderer = RendererCannot()  # a renderer with no worker of its own
    assert _owner(cannot).check_video_memory("b@1", "this render") is None and cannot.reads == 0


def test_the_lane_refuses_a_fill_that_does_not_fit_and_credits_a_switched_workers_weights() -> None:
    with pytest.raises(HostMemoryError) as short:
        _owner(Host(SMALL)).check_video_memory("b@1", "this render")
    assert short.value.short == host_memory.RAM and "needs 38 GB" in str(short.value)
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
                                       "model needs 38 GB.")  # fmt: skip
        assert site.renderer.requests == [] and site.renderer.running is None
        rt.host_memory = lambda: OWNER
        opening = site.published(rt.submit_seed(site.image, SEED))
        assert opening.recipe["host_memory"]["loaded"] == "checked"
        assert opening.recipe["host_memory"]["need_ram_gib"] == 38.5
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
