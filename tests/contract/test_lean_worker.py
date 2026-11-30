"""The lean video worker (post-S13 W57, ADR 0028): the retention policies on upstream's placement interface, the release
of a full worker's optional parts, the protocol's ``release_parts`` / ``parts_released`` messages, and the client's lean
start and release over the real worker process (the test-only fake pipeline: no torch weights, no GPU).

Whether the lean worker gives the same video (it does, bit for bit) and what it keeps in host RAM were measured on the
GPU (ADR 0028); here the mechanism is checked."""

from __future__ import annotations

import io
import json
import os
import shutil
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from ltx_core.loader.placement import Placement
from ltx_core.loader.units import PatchedUnitSpec

from i_am_the_director_now.host_memory import FULL, LEAN
from i_am_the_director_now.inference import ltx_adapter, protocol, recipe, worker
from i_am_the_director_now.inference.client import GpuWorkerClient, WorkerConfig, WorkerError
from i_am_the_director_now.inference.fake_pipeline import FAKE_KEPT_BYTES, FAKE_OPTIONAL_BYTES
from i_am_the_director_now.inference.protocol import ErrorMessage, PartsReleased, ReleasePartsRequest, RenderRequest

REPO = Path(__file__).resolve().parents[2]
IMAGES = REPO / "tests" / "fixtures" / "images"
FAKE_BUNDLE = "fake-ltx@000000000000"
PINNED = Placement(torch.device("cpu"), pin_memory=True)


def _unit(*paths: Path) -> PatchedUnitSpec:
    """A duck-typed patched spec: the policies read only ``clean.load_mapping.paths``."""
    spec = PatchedUnitSpec.__new__(PatchedUnitSpec)
    object.__setattr__(spec, "clean", SimpleNamespace(load_mapping=SimpleNamespace(paths=tuple(paths))))
    return spec


# --- the policies ---------------------------------------------------------------------------------------------------


def test_the_lean_policy_keeps_only_the_units_read_from_the_transformer_alone(tmp_path) -> None:
    gemma, transformer = tmp_path / "gemma.safetensors", tmp_path / "transformer.safetensors"
    vae, upscaler = tmp_path / "vae.safetensors", tmp_path / "upscaler.safetensors"
    full = ltx_adapter._retention_registry(gemma, transformer).placement_policy
    lean = ltx_adapter._retention_registry(gemma, transformer, lean=True).placement_policy
    assert isinstance(full, ltx_adapter.RetainAllButCheckpoint) and isinstance(lean, ltx_adapter.RetainOnlyCheckpoint)
    for paths, kept_full, kept_lean in (
        ((transformer,), True, True),  # the transformer's blocks and resident units
        ((transformer, gemma), True, False),  # the embeddings processor (both files)
        ((vae,), True, False),  # the video encoder and decoder
        ((vae, upscaler), True, False),  # the spatial upscaler
        ((upscaler,), True, False),
        ((gemma,), False, False),  # the text encoder: never retained
        ((tmp_path / "x" / ".." / "transformer.safetensors",), True, True),  # resolved paths
    ):
        assert (full.placement(_unit(*paths)) == PINNED) is kept_full, paths
        assert (lean.placement(_unit(*paths)) == PINNED) is kept_lean, paths
    with pytest.raises(ValueError, match="transformer"):
        ltx_adapter._retention_registry(gemma, lean=True)


class _Entry(SimpleNamespace):
    pass


class _Registry:
    """The registry's surface the release touches (its lock, its states, ``pop_state``, the policy)."""

    def __init__(self, policy, states) -> None:  # noqa: ANN001
        self._lock = threading.RLock()
        self._states = dict(states)
        self.placement_policy = policy

    def pop_state(self, key):  # noqa: ANN001, ANN201
        return self._states.pop(key, None)


def test_a_release_drops_exactly_the_states_the_lean_policy_would_not_keep(tmp_path) -> None:
    gemma, transformer, vae = (tmp_path / n for n in ("gemma.safetensors", "transformer.safetensors", "vae.safetensors"))

    def entry(nbytes: int, *paths: Path, device: str = "cpu") -> _Entry:
        return _Entry(spec=_unit(*paths), placement=Placement(torch.device(device), pin_memory=device == "cpu"),
                      buffer=torch.empty(nbytes, dtype=torch.uint8), tensors={})  # fmt: skip

    registry = _Registry(ltx_adapter._retention_registry(gemma, transformer).placement_policy, {
        "transformer.block0": entry(1000, transformer), "transformer.block1": entry(2000, transformer),
        "embeddings": entry(300, transformer, gemma), "vae": entry(40, vae)})  # fmt: skip
    freed = ltx_adapter.release_optional_parts(registry, transformer)
    assert freed == 340 and set(registry._states) == {"transformer.block0", "transformer.block1"}
    assert isinstance(registry.placement_policy, ltx_adapter.RetainOnlyCheckpoint)  # every later build: lean
    assert ltx_adapter.release_optional_parts(registry, transformer) == 0  # nothing left to drop


# --- the protocol ---------------------------------------------------------------------------------------------------


def test_the_release_messages_round_trip_and_a_render_request_is_unchanged() -> None:
    line = protocol.encode(ReleasePartsRequest())
    assert json.loads(line) == {"protocol": protocol.PROTOCOL_VERSION, "type": "release_parts"}
    assert protocol.decode_server_message(line) == ReleasePartsRequest()
    answer = PartsReleased(FAKE_OPTIONAL_BYTES, FAKE_KEPT_BYTES, 12.5)
    assert protocol.decode_worker_message(protocol.encode(answer)) == answer
    with pytest.raises(protocol.ProtocolError):
        protocol.decode_server_message(b'{"protocol":1,"type":"release_parts","lean":true}')
    with pytest.raises(protocol.ProtocolError):
        PartsReleased(-1, 0, 0.0)
    request = RenderRequest.continuation(anchor_path=os.path.realpath(IMAGES / "portrait.jpg"), job_id="job_0001",
                                         revision=1, model_bundle_id=FAKE_BUNDLE, prompt="The person sets the table.",
                                         seed=1, output_dir=os.path.realpath(IMAGES))  # fmt: skip
    assert "lean" not in protocol.encode(request).decode("ascii") and "release" not in protocol.encode(request).decode()


class _Engine:
    model_bundle_id = FAKE_BUNDLE

    def __init__(self, fails: bool = False) -> None:
        self.fails = fails

    def release_parts(self) -> tuple[int, int]:
        if self.fails:
            raise RuntimeError("could not drop")
        return 340, 3000


def test_the_worker_answers_a_release_between_requests() -> None:
    for fails, kind in ((False, PartsReleased), (True, ErrorMessage)):
        out = io.BytesIO()
        w = worker.Worker(engine=_Engine(fails), out=worker.ProtocolOut(out), generation=1, roots=())  # type: ignore[arg-type]
        w.release_parts()
        (sent,) = [protocol.decode_worker_message(x) for x in out.getvalue().splitlines(keepends=True)]
        assert isinstance(sent, kind)
        if fails:
            assert (sent.job_id, sent.code, sent.fatal) == (None, "INTERNAL", False)
        else:
            assert (sent.freed_bytes, sent.retained_bytes) == (340, 3000)


# --- the client over the real worker process ------------------------------------------------------------------------


@pytest.fixture
def client(tmp_path):
    media = tmp_path / "media"
    media.mkdir()
    envs: list[dict[str, str]] = []

    def spawn(args, **kw):  # noqa: ANN001, ANN003, ANN202
        from i_am_the_director_now.childproc import ManagedChild

        envs.append(dict(kw["env"]))
        return ManagedChild(args, **kw)

    c = GpuWorkerClient(WorkerConfig(allow_roots=(media,), cwd=tmp_path, ready_timeout_s=60.0,
                                     log_file=tmp_path / "gpu-worker.log", extra_env=(("IATDN_GPU_WORKER_FAKE", "1"),)),
                        bundle_probe=lambda: FAKE_BUNDLE, spawn=spawn)  # fmt: skip
    c.envs = envs  # type: ignore[attr-defined]
    c.media = media  # type: ignore[attr-defined]
    try:
        yield c
    finally:
        c.stop()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows job objects and process APIs")
def test_a_full_worker_releases_its_parts_and_stays_up_and_a_lean_start_says_so(client, tmp_path) -> None:
    assert client.retention() is None and client.use_retention(FULL) is None  # no worker: only the next start
    ready = client.start()
    assert client.retention() == FULL and recipe.LEAN_ENV not in client.envs[-1]  # a full start: as before
    released = client.use_retention(LEAN)
    assert released == {"freed_gib": round(FAKE_OPTIONAL_BYTES / 2**30, 2), "retained_gib": round(FAKE_KEPT_BYTES / 2**30, 2),
                        "ms": released["ms"]}  # fmt: skip
    assert client.retention() == LEAN and client.use_retention(LEAN) is None  # once lean, nothing more to drop
    status = client.status()
    assert status.worker_pid == ready.worker_pid and status.generation == 1 and status.restarts == 0  # kept serving
    shutil.copy(IMAGES / "portrait.jpg", client.media / "anchor.jpg")
    out = client.media / "staging" / "job_0001"
    out.mkdir(parents=True)
    done = client.render(RenderRequest.continuation(anchor_path=os.path.realpath(client.media / "anchor.jpg"),
                                                    job_id="job_0001", revision=1, model_bundle_id=FAKE_BUNDLE,
                                                    prompt="The person sets the table.", seed=1,
                                                    output_dir=os.path.realpath(out)), timeout_s=30.0)  # fmt: skip
    assert done.worker_pid == ready.worker_pid  # the released worker renders on
    client.use_retention(FULL)  # a lean worker stays lean until it restarts
    assert client.retention() == LEAN
    client.stop()
    client.use_retention(LEAN)
    client.start()
    assert client.envs[-1][recipe.LEAN_ENV] == "1" and client.retention() == LEAN
    client.use_retention(FULL)
    client.stop()
    client.start()
    assert recipe.LEAN_ENV not in client.envs[-1] and client.retention() == FULL
    assert {k: v for k, v in client.envs[0].items()} == {k: v for k, v in client.envs[-1].items()}  # full: as before
    log = (tmp_path / "gpu-worker.log").read_text(encoding="utf-8", errors="replace")
    assert "optional parts released" in log and "lean retention" in log
    with pytest.raises(ValueError):
        client.use_retention("half")


def test_a_release_the_worker_cannot_answer_stops_it(monkeypatch) -> None:
    """No answer within the ceiling (or the worker exited, or an error): the worker is stopped, so its memory goes back
    that way, and the caller is told (the GPU owner then records the stop)."""
    import queue

    import i_am_the_director_now.inference.client as client_module

    class Silent:
        def get(self, timeout: float) -> None:
            raise queue.Empty

    c = GpuWorkerClient(WorkerConfig(allow_roots=(REPO,), cwd=REPO), bundle_probe=lambda: FAKE_BUNDLE)
    stopped: list[bool] = []
    child = SimpleNamespace(stdin=io.BytesIO(), poll=lambda: None)
    c._child, c._ready = child, SimpleNamespace(model_bundle_id=FAKE_BUNDLE)  # type: ignore[assignment]
    c._reader = SimpleNamespace(messages=Silent())  # type: ignore[assignment]
    monkeypatch.setattr(c, "stop", lambda: stopped.append(True))
    monkeypatch.setattr(client_module, "RELEASE_TIMEOUT_S", 0.05)
    with pytest.raises(WorkerError, match="could not release its optional parts \\(no answer\\)"):
        c.use_retention(LEAN)
    assert stopped == [True] and json.loads(child.stdin.getvalue()) == {"protocol": 1, "type": "release_parts"}
