"""W59 (ADR 0030): what a PC with little memory is told, and the director it loads only when something needs it.

* The thresholds, derived from the one table (``host_memory.py``), each at, just below and just above.
* The 4-bit video model recommended where it is picked: its text, its action (the download, else the pick), and when
  it is not shown (a large PC, unreadable memory, a 4-bit file already picked, LoRAs that make the 4-bit file need more).
* The director switch's default, as the page gets it (``GET /api/page-rules``), and the doctor's words.
* The launch: below the threshold the real ``start_scene_runtime`` selects the director and starts nothing; from the
  threshold on, and with unreadable memory, it starts it at launch exactly as before. Then what starts a deferred
  director (a directed opening or direction, a caption, a suggestion) and what does not (undirected work, a kept
  caption), once for several needs at once, and in plain words when it does not start.

The computer's memory is always injected; nothing here reads or fills the machine's, and no model is loaded.
"""

from __future__ import annotations

import shutil
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from i_am_the_director_now import doctor, host_memory
from i_am_the_director_now.application import models_in_use as miu
from i_am_the_director_now.application import runtime_startup, runtime_support
from i_am_the_director_now.application.runtime_ports import DirectorNotDownloaded, PlannedDirector, ServiceDirector
from i_am_the_director_now.domain.coordinator import AppStopping
from i_am_the_director_now.host_memory import FP8, LEAN, NVFP4, Memory
from i_am_the_director_now.models import layout, resolver
from i_am_the_director_now.server import page_rules
from i_am_the_director_now.settings import Settings
from i_am_the_director_now.steering import director as director_module
from i_am_the_director_now.steering.split import SplitResult

from .test_api import BASE, GPU, SEED, TIMEOUT, Rig, _seed
from .test_director_download import CAPTION, Director, Service
from .test_lora_strength import StrengthRig
from .test_models_video_choices import owner  # noqa: F401  (a fixture)
from .test_nvfp4_selection import nvfp4_transformer
from .test_startup_launch import REPO, RecordingClient

DIRECTOR_AT, LEAN_AT = 39.4, 46.0


def mem(total: float) -> Memory:
    """A computer with ``total`` GiB of RAM (what is available now plays no part here)."""
    return Memory(total_gib=total, avail_gib=total - 14.0, commit_gib=14.0, commit_limit_gib=total + 20.0)


# --- the thresholds ---------------------------------------------------------------------------------------------------


def test_both_thresholds_are_the_sum_of_the_tables_parts() -> None:
    """Windows 12.3 + the lean worker (FP8 24.1, NVFP4 17.5) + the floor 6.0 + the director 3.6 = 46.0 and 39.4 (35.8
    without the director). A 48 GB PC is above both, a 32 GB one below both."""
    beside = host_memory.SYSTEM.ram_gib + host_memory.DIRECTOR.ram_gib
    needs = [host_memory.video_need(mode, retention=LEAN).ram_gib for mode in (FP8, NVFP4)]
    assert needs == [30.1, 23.5]  # the floor is in each, once
    assert [host_memory.RAM_LEAN_GIB, host_memory.RAM_DIRECTOR_GIB] == [round(beside + need, 1) for need in needs]
    assert host_memory.RAM_DIRECTOR_GIB == DIRECTOR_AT < host_memory.RAM_LEAN_GIB == LEAN_AT < host_memory.RAM_RECOMMENDED_GIB
    assert not host_memory.director_starts_off(mem(47.6)) and host_memory.director_starts_off(mem(31.7))


@pytest.mark.parametrize("total, off", [(39.3, True), (39.4, False), (39.5, False), (None, False)])
def test_the_director_starts_off_below_its_threshold_only(total, off) -> None:  # noqa: ANN001
    memory = None if total is None else mem(total)
    assert host_memory.director_starts_off(memory) is off
    off_note, on_note = host_memory.director_notes(memory)
    assert (off_note is not None, on_note is not None) == (off, off)


def test_the_notes_beside_the_switch() -> None:
    assert host_memory.director_notes(mem(31.7)) == (
        "Off because this PC has 32 GB of memory: the director takes up to 3.6 GB that the video model needs. Your "
        "words go to the video model as typed. You can turn it on.",
        "The director takes up to 3.6 GB of this PC's 32 GB of memory, from its first use until the app closes. Turned "
        "off, your words go to the video model as typed.")  # fmt: skip


def _in_normal_use(total: float) -> Memory:
    """A computer with ``total`` GiB where Windows and the loaded director hold exactly the table's figures (one
    decimal, as the table has) and Windows can commit enough."""
    avail = round(total - host_memory.SYSTEM.ram_gib - host_memory.DIRECTOR.ram_gib, 1)
    return Memory(total_gib=total, avail_gib=avail, commit_gib=0.0, commit_limit_gib=200.0)


@pytest.mark.parametrize("total", [46.0, 46.1, 47.6, 52.0, 52.1, 54.5, 54.6, 61.6])
def test_at_or_above_the_threshold_the_load_check_does_not_refuse_the_default_model(total) -> None:  # noqa: ANN001
    """The advice and the load check agree: where nothing is recommended, the check passes (lean, or full where that
    fits) when Windows and the director use what the table says."""
    memory = _in_normal_use(total)
    retention = host_memory.video_retention(memory, FP8)
    assert host_memory.four_bit_advice(memory, FP8) is None
    assert host_memory.video_shortfall(memory, FP8, retention=LEAN) is None
    assert host_memory.video_shortfall(memory, FP8, retention=retention) is None
    assert retention == (host_memory.FULL if total >= 54.6 else LEAN)  # 52.1 to 54.5: full does not fit now, so lean


@pytest.mark.parametrize("total", [45.9, 45.0, 43.6, 43.5])
def test_below_the_threshold_the_load_check_refuses_what_the_advice_warned_of(total) -> None:  # noqa: ANN001
    """The other way round, 43.6 (the threshold before) included: in the same use the default model is refused for RAM,
    the 4-bit one would load and is named, and Settings recommended it."""
    memory = _in_normal_use(total)
    refused = host_memory.video_shortfall(memory, FP8, retention=host_memory.video_retention(memory, FP8))
    assert refused is not None and refused.short == host_memory.RAM and "4-bit model file" in str(refused)
    assert host_memory.four_bit_advice(memory, FP8) is not None


@pytest.mark.parametrize("total, shown", [(43.5, True), (43.6, True), (45.0, True), (45.9, True), (46.0, False),
                                          (46.1, False), (47.6, False), (None, False)])  # fmt: skip
def test_the_4_bit_model_is_recommended_below_its_threshold_only(total, shown) -> None:  # noqa: ANN001
    memory = None if total is None else mem(total)
    assert (host_memory.four_bit_advice(memory, FP8) is not None) is shown
    assert host_memory.four_bit_advice(memory, NVFP4) is None  # a 4-bit file is picked already


@pytest.mark.parametrize("total, extra, closed", [(35.7, 0.0, True), (35.8, 0.0, False), (36.8, 1.0, False), (36.7, 1.0, True)])
def test_the_recommendation_promises_nothing_a_small_pc_cannot_keep(total, extra, closed) -> None:  # noqa: ANN001
    """Below what Windows and the 4-bit model need without the director, it says that other programs may have to be
    closed; LoRAs' factors count; its cost is always said."""
    text = host_memory.four_bit_advice(mem(total), FP8, extra)
    assert text is not None and f"{host_memory.gb(total)} GB" in text  # this PC's memory
    assert f"{host_memory.gb(host_memory.video_need(FP8, retention=LEAN).ram_gib)} GB" in text  # instead of the 8-bit's
    assert ("closed" in text) is closed  # that other programs may have to be closed


def test_the_4_bit_model_is_not_recommended_when_the_loras_make_it_need_more() -> None:
    """A 4-bit model holds its LoRAs' factors in RAM: from 6.6 GiB of them it needs as much as the default (30.1)."""
    assert host_memory.four_bit_advice(mem(31.7), FP8, 6.5) is not None
    assert host_memory.four_bit_advice(mem(31.7), FP8, 6.6) is None


def test_a_refusal_names_the_4_bit_model_only_when_it_would_load_with_its_loras() -> None:
    """RAM or commit short for the default file run lean: the 4-bit file is named exactly when it fits now with what it
    would hold for the LoRAs; with the 4-bit file picked, nothing is."""
    def refused(avail: float, commit_left: float = 60.0, extra: float = 0.0, mode: str = FP8) -> str:
        memory = Memory(31.7, avail, 10.0, 10.0 + commit_left)
        error = host_memory.video_shortfall(memory, mode, retention=LEAN, four_bit_extra_gib=extra)
        assert error is not None
        return str(error)

    assert "the 4-bit model file (it needs 24 GB)" in refused(23.5)
    assert "4-bit" not in refused(23.4)
    assert "the 4-bit model file (it needs 26 GB)" in refused(25.5, extra=2.0)
    assert "4-bit" not in refused(25.4, extra=2.0)
    assert "4-bit" not in refused(25.0, commit_left=34.7)  # its commit does not fit either
    assert "the 4-bit model (35 GB)" in refused(31.0, commit_left=34.8)
    assert "4-bit" not in refused(31.0, commit_left=34.7)
    assert "4-bit" not in refused(23.0, mode=NVFP4)


# --- where the video model is picked ------------------------------------------------------------------------------------


def _video(rig: StrengthRig, total: float | None) -> dict:
    rig.runtime.host_memory = lambda: None if total is None else mem(total)
    group = next(g for g in rig.runtime.models_in_use()["groups"] if g["id"] == "video")
    return group["video"]


@pytest.fixture
def models(tmp_path, owner):  # noqa: ANN001, ANN201, F811
    rig = StrengthRig(tmp_path / "rig", owner)
    rig.start()
    yield rig
    rig.runtime.close()


def test_settings_recommends_the_4_bit_file_that_is_there_and_drops_it_once_it_is_picked(models) -> None:  # noqa: ANN001
    assert _video(models, LEAN_AT)["recommendation"] is None and _video(models, None)["recommendation"] is None
    found = _video(models, 31.7)["recommendation"]
    assert found["text"].startswith("This PC has 32 GB of memory.")
    assert found["pick"] == {"key": "transformer", "choice": "Sturgeon-nvfp4.safetensors", "label": "Use Sturgeon-nvfp4"}
    assert _video(models, 31.7)["model_file"]["selected"] is None  # shown, never picked for the user
    models.runtime.set_model_pick(found["pick"]["key"], found["pick"]["choice"])
    picked = _video(models, 31.7)
    assert picked["model_file"]["in_effect"] == "Sturgeon-nvfp4.safetensors" and picked["recommendation"] is None


def test_settings_recommends_the_download_when_no_4_bit_file_is_there(models) -> None:  # noqa: ANN001
    """Without any 4-bit file the action is the optional download beside it; a 4-bit file that is there and official
    goes before the user's own (the memory figures are the official file's)."""
    planned = SimpleNamespace(slots=(), loras=(), identity=())
    offer = [{"download": {"model": "ltx-nvfp4-transformer"}}]
    found = miu.four_bit_recommendation(planned, offer, mem(31.7))
    assert found is not None and found["pick"] is None
    assert miu.four_bit_recommendation(planned, [], mem(31.7)) is None  # nothing to act on
    official = "ltx-2.5-22b-distilled-transformer-nvfp4.safetensors"
    report = SimpleNamespace(slot="transformer", status="selected", kept_4bit=("mine-nvfp4.safetensors", official),
                             options=(("mine-nvfp4.safetensors", "a", layout.OVERRIDE), (official, "b", layout.SYSTEM)))
    planned = SimpleNamespace(slots=(report,), loras=(), identity=())
    found = miu.four_bit_recommendation(planned, [], mem(31.7))
    assert found is not None and found["pick"]["choice"] == official
    assert found["pick"]["label"] == "Use LTX-2.5 distilled NVFP4"


def test_the_selection_tells_which_candidates_are_kept_4_bit(owner) -> None:  # noqa: ANN001, F811
    bundle = resolver.select_bundle(owner.settings, "ltx", picks={})
    report = next(r for r in bundle.slots if r.slot == "transformer")
    assert report.kept_4bit == ("Sturgeon-nvfp4.safetensors",) and "kept_4bit" not in report.to_json()
    nvfp4_transformer(owner.slot("transformer") / "Alder-nvfp4.safetensors")
    again = resolver.select_bundle(owner.settings, "ltx", picks={})
    assert next(r for r in again.slots if r.slot == "transformer").kept_4bit == (
        "Alder-nvfp4.safetensors", "Sturgeon-nvfp4.safetensors")  # fmt: skip


def test_the_loras_factors_count_for_a_4_bit_pick_of_a_default_bundle(owner) -> None:  # noqa: ANN001, F811
    bundle = resolver.select_bundle(owner.settings, "ltx", picks={})
    assert {lora.id for lora in bundle.loras} == {"driftwood", "sunbeam-2-base"}
    assert miu.video_memory_mode(bundle) == (FP8, 0.0)
    assert miu.lora_factors_gib(bundle) == 0.1  # a few bytes, rounded up to 0.1 GiB
    assert miu.lora_factors_gib(None) == 0.0


# --- the page and the doctor ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("total, on", [(31.7, False), (39.3, False), (39.4, True), (61.6, True), (None, True)])
def test_the_page_gets_the_switches_default_from_the_server(tmp_path, total, on) -> None:  # noqa: ANN001
    rig = Rig(tmp_path)
    with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE) as c:
        assert c.get("/").status_code == 200
        memory = None if total is None else mem(total)
        rig.runtime.host_memory = lambda: memory
        served = c.get("/api/page-rules").json()
        assert served == page_rules.rules(memory)
        off_note, on_note = host_memory.director_notes(memory)
        assert served["director"] == {"default_on": on, "off_note": off_note, "on_note": on_note}
        assert (off_note is None) is on


def test_the_page_holds_no_threshold_and_one_director_key() -> None:
    web = REPO / "web" / "src"
    holders = [p.name for p in sorted(web.rglob("*.ts*")) if '"iatdn.director"' in p.read_text(encoding="utf-8")]
    assert holders == ["directorSwitch.ts"]
    assert "39.4" not in (web / "directorSwitch.ts").read_text(encoding="utf-8")


def test_the_doctor_says_the_same_in_its_own_words() -> None:
    def ram(total: float) -> doctor.Check:
        return doctor.check_ram(None, lambda: mem(total))  # type: ignore[arg-type]

    for total in (LEAN_AT, 46.1, 47.6, 61.6):
        assert "4-bit" not in ram(total).fix and "director is off" not in ram(total).detail
    for total, off, closed in ((45.9, False, False), (43.6, False, False), (39.4, False, False), (39.3, True, False),
                               (35.8, True, False), (35.7, True, True)):  # fmt: skip
        check = ram(total)
        assert check.status == doctor.WARN
        assert "pick the 4-bit video model" in check.fix and "unless you use it already" in check.fix
        assert "24 GB available to load instead of 30 GB" in check.fix
        assert "look different and take longer" in check.fix
        assert ("the director is off unless you turn it on in the page" in check.detail) is off
        assert ("not tested on a PC this small" in check.detail) is off
        assert ("needs other programs closed" in check.detail) is closed


# --- the launch -----------------------------------------------------------------------------------------------------------


def _launch(tmp_path: Path, monkeypatch, memory: Memory | None):  # noqa: ANN001, ANN202
    """The real ``start_scene_runtime`` with stand-in model selections and a director service that records its starts;
    the director's model is there. Returns the runtime and the starts (each one's keyword arguments)."""
    clone = tmp_path / "clone"
    shutil.copytree(REPO / "config", clone / "config")
    settings = Settings(repo_root=clone, port=8799, state_root=tmp_path / "state")
    gpu = SimpleNamespace(bundle_id=GPU, loras=(), cast_loras=(), reference_sheet=None, to_json=lambda: {"bundle_id": GPU})
    monkeypatch.setattr(runtime_startup, "launch_video_selection", lambda *a, **k: gpu)
    monkeypatch.setattr(runtime_startup, "bundle_options", lambda *a, **k: runtime_startup.no_bundle_options())
    monkeypatch.setattr(runtime_startup, "identity_loras_of", lambda selection: ())
    monkeypatch.setattr(runtime_startup, "record_lora_detections", lambda store, selection: None)
    monkeypatch.setattr(runtime_startup, "launch_director_missing", lambda s: False)
    monkeypatch.setattr(runtime_support, "host_memory_now", lambda: memory)
    from i_am_the_director_now.inference import client as client_module
    from i_am_the_director_now.media import ffmpeg

    monkeypatch.setattr(ffmpeg.FFmpegTools, "from_settings", classmethod(lambda cls, s: SimpleNamespace()))
    monkeypatch.setattr(client_module, "GpuWorkerClient", RecordingClient)
    selected: list[dict] = []

    def select(settings, name, **kw):  # noqa: ANN001, ANN003, ANN202
        assert name == "director"
        selected.append(kw)
        return SimpleNamespace(bundle_id="director@planned", picks={}, slots=(),
                               to_json=lambda: {"bundle_id": "director@planned"})  # fmt: skip

    starts: list[dict] = []

    def start(settings, **kw):  # noqa: ANN001, ANN003, ANN202
        starts.append(kw)
        return Service(Director())

    monkeypatch.setattr(resolver, "select_bundle", select)
    monkeypatch.setattr(director_module, "start_director_service", start)
    return runtime_startup.start_scene_runtime(settings), starts, selected


@pytest.mark.parametrize("total", [39.4, 61.6, None])
def test_a_larger_pc_starts_the_director_at_launch_as_before(tmp_path, monkeypatch, total) -> None:  # noqa: ANN001
    runtime, starts, selected = _launch(tmp_path, monkeypatch, None if total is None else mem(total))
    try:
        assert len(starts) == 1 and set(starts[0]) == {"disabled", "catalog", "picks", "server_factory"}
        assert selected == []  # the service selects its own bundle, as before
        assert not runtime.director_deferred and not runtime.director_missing and runtime.director.running
        assert runtime.cast.captioner is runtime.director
        assert runtime.models["director"]["source"] == "default"
        runtime.director.split_direction("she waves")
        assert len(starts) == 1
    finally:
        runtime.close()


def test_a_small_pc_selects_the_director_and_loads_it_at_its_first_use(tmp_path, monkeypatch) -> None:
    runtime, starts, selected = _launch(tmp_path, monkeypatch, mem(39.3))
    try:
        assert starts == [] and len(selected) == 1 and set(selected[0]) == {"disabled", "picks"}
        assert runtime.director_deferred and not runtime.director_missing and not runtime.director.running
        assert runtime.snapshot().director_id == "director@planned" == runtime.director.bundle_id
        assert runtime.cast.captioner is runtime.director and runtime.models["director"]["bundle_id"] == "director@planned"
        assert runtime.models_context.director.bundle_id == "director@planned"
        assert runtime.director_gate().names == ()  # its model is there: nothing is asked for
        assert runtime.director.caption_key()[0] == "director@planned" and starts == []  # a kept caption loads nothing
        runtime.director.caption_image(Path("crop.png"))
        assert len(starts) == 1 and set(starts[0]) == {"disabled", "catalog", "picks", "server_factory"}
        assert runtime.director.running and not runtime.director_deferred
        director_id = runtime.director.bundle_id
        assert director_id != "director@planned" and runtime.snapshot().director_id == director_id  # what really runs
        assert runtime.models["director"]["source"] == "default"
        runtime.director.split_direction("she waves")
        assert len(starts) == 1
        service = runtime.director.service
    finally:
        runtime.close()
    assert service.closed


# --- what loads a deferred director ---------------------------------------------------------------------------------------


class Splitting(Director):
    def split_direction(self, text):  # noqa: ANN001, ANN201
        return SplitResult((text,), None, 1.0, self.bundle_id, None)


class DeferredRig(Rig):
    """The API rig on a PC too small to load the director at launch. ``fails``: how often it does not start first."""

    def __init__(self, root: Path, fails: int = 0) -> None:
        super().__init__(root)
        self.fake = Splitting()
        self.fails = fails
        self.starts = 0
        self.starting = threading.Event()
        self.gate = threading.Event()
        self.gate.set()
        planned = SimpleNamespace(bundle_id=self.fake.bundle_id, picks={}, slots=(), to_json=lambda: {})
        self.director = ServiceDirector(None, Service(self.fake).prompts, planned=PlannedDirector(planned))
        self.services: list[Service] = []

    def start(self) -> Service:
        self.starts += 1
        self.starting.set()
        assert self.gate.wait(TIMEOUT)
        if self.starts <= self.fails:
            raise RuntimeError("llama-server exited during its startup probe")
        self.services.append(Service(self.fake))
        return self.services[-1]

    def factory(self, settings):  # noqa: ANN001, ANN201
        runtime = super().factory(settings)
        runtime.start_director = self.start
        runtime.director_deferred = True
        self.director.start_on_demand = runtime.start_deferred_director
        return runtime


@pytest.fixture
def small(tmp_path):  # noqa: ANN001, ANN201
    rig = DeferredRig(tmp_path)
    with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE) as c:
        assert c.get("/").status_code == 200
        yield rig, c
    assert rig.runtime.faults == []


def test_undirected_work_never_loads_the_director(small) -> None:  # noqa: ANN001
    """The director off: an opening and a direction as typed, and a scene opened from its picture alone."""
    rig, c = small
    rig.wait_published(_seed(c, prompt=SEED, direct=True).json()["revision"])
    rig.wait_published(c.post("/api/scene", json={"instruction": "she waves", "direct": True}).json()["revision"])
    assert _seed(c).status_code == 202  # no words: nothing to direct
    assert rig.starts == 0 and rig.runtime.director_deferred
    status = c.get("/api/director/status").json()
    assert status["server_alive"] is False and "loaded when something first needs it" in status["deferred"]


def test_the_first_directed_work_loads_the_director_once(small) -> None:  # noqa: ANN001
    rig, c = small
    rig.wait_published(_seed(c, prompt=SEED, direct=True).json()["revision"])
    assert rig.starts == 0
    record = rig.wait_published(c.post("/api/scene", json={"instruction": "she waves"}).json()["revision"])
    assert str(record.direction_mode) == "image_grounded_enhancement" and rig.starts == 1
    rig.wait_published(c.post("/api/scene", json={"instruction": "she smiles"}).json()["revision"])
    assert rig.starts == 1 and not rig.runtime.director_deferred
    status = c.get("/api/director/status").json()
    assert "deferred" not in status and status["server_alive"] is True


def test_a_directed_opening_loads_the_director(small) -> None:  # noqa: ANN001
    rig, c = small
    record = rig.wait_published(_seed(c, prompt=SEED).json()["revision"])
    assert str(record.direction_mode) == "image_grounded_enhancement" and rig.starts == 1


def test_several_needs_at_once_share_one_start(small) -> None:  # noqa: ANN001
    rig, _ = small
    rig.gate.clear()
    results: list = []
    needs = [threading.Thread(target=lambda: results.append(rig.director.caption_image(Path("x.png")).text))
             for _ in range(4)]  # fmt: skip
    for t in needs:
        t.start()
    rig.gate.set()
    for t in needs:
        t.join(TIMEOUT)
    assert results == [CAPTION] * 4 and rig.starts == 1


def test_a_director_that_does_not_start_says_so_plainly_and_the_next_need_tries_again(tmp_path) -> None:  # noqa: ANN001
    rig = DeferredRig(tmp_path, fails=1)
    with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE) as c:
        assert c.get("/").status_code == 200
        failed = rig.runtime.wait_for_revision(_seed(c, prompt=SEED).json()["revision"], TIMEOUT)
        assert str(failed.status) == "failed"
        assert failed.error == ("the director's server could not be started; try again, and restart the app if it fails "
                                "again")  # fmt: skip
        assert rig.runtime.director_deferred and not rig.director.running
        assert str(rig.wait_published(_seed(c, prompt=SEED).json()["revision"]).direction_mode) == "image_grounded_enhancement"
        assert rig.starts == 2


def test_closing_starts_no_director_and_stops_one_that_was_starting(tmp_path) -> None:  # noqa: ANN001
    rig = DeferredRig(tmp_path)
    runtime = rig.factory(rig.settings)
    rig.gate.clear()
    errors: list[Exception] = []

    def need() -> None:
        try:
            rig.director.caption_image(Path("x.png"))
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    started = threading.Thread(target=need)
    started.start()
    assert rig.starting.wait(TIMEOUT)
    runtime.close()
    rig.gate.set()
    started.join(TIMEOUT)
    assert [(type(e), str(e)) for e in errors] == [(AppStopping, "the app is stopping")]
    assert rig.services[0].closed and not rig.director.running
    with pytest.raises(DirectorNotDownloaded, match="the app is closing"):
        rig.director.caption_image(Path("x.png"))
    assert rig.starts == 1


def test_settings_says_a_deferred_director_is_not_loaded(models) -> None:  # noqa: ANN001
    def group() -> dict:
        return next(g for g in models.runtime.models_in_use()["groups"] if g["id"] == "director")

    assert group()["bundle"]["note"] == "The director has these files loaded."
    models.runtime.director_deferred = True
    bundle = group()["bundle"]
    assert bundle["loaded"] is None and not bundle["pending"]
    assert bundle["note"] == "The director is not loaded: it loads when something first needs it."
    parts = [c for c in group()["components"] if c["id"] in ("model.gguf", "mmproj.gguf")]
    assert len(parts) == 2 and all(p["loaded"] is None and p["loaded_path"] is None for p in parts)
