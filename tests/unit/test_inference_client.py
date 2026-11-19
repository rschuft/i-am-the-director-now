"""GPU-worker client without a real child: torch isolation, bundle-missing status, spawn policy."""

import io
import subprocess
import sys

import pytest

from i_am_the_director_now import childproc
from i_am_the_director_now.childproc import BELOW_NORMAL_PRIORITY_CLASS, CREATE_NO_WINDOW, DETACHED_PROCESS
from i_am_the_director_now.inference import protocol
from i_am_the_director_now.inference.client import (
    BUNDLE_MISSING_MESSAGE,
    WORKER_MODULE,
    GpuWorkerClient,
    WorkerConfig,
    WorkerUnavailable,
    ltx_bundle_probe,
)
from i_am_the_director_now.inference.protocol import Ready
from i_am_the_director_now.settings import Settings

FAKE_BUNDLE = "fake-ltx@000000000000"


@pytest.mark.parametrize(
    "module",
    [
        "i_am_the_director_now.inference.client",
        "i_am_the_director_now.inference.protocol",
        "i_am_the_director_now.inference.worker",
        "i_am_the_director_now.inference.fake_pipeline",
    ],
)
def test_server_side_inference_modules_do_not_import_torch(module) -> None:
    code = f"import sys, {module}; print('torch' in sys.modules, 'ltx_core' in sys.modules)"
    out = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, check=True, creationflags=0x08000000
    )
    assert out.stdout.strip() == "False False"


def test_missing_bundle_is_a_status_not_a_crash(tmp_path) -> None:
    spawned: list = []
    settings = Settings(repo_root=tmp_path)  # no .local/models/bundles.json
    client = GpuWorkerClient(
        WorkerConfig(allow_roots=(tmp_path,), cwd=tmp_path),
        bundle_probe=ltx_bundle_probe(settings),
        spawn=lambda *a, **k: spawned.append((a, k)),
    )
    status = client.status()
    assert status.state == "bundle_missing" and status.message == BUNDLE_MISSING_MESSAGE
    assert not status.ready and status.pid is None and status.generation == 0
    with pytest.raises(WorkerUnavailable, match="bootstrap -Models"):
        client.start()
    assert spawned == []
    assert client.status().state == "bundle_missing"


def test_worker_spawn_policy(tmp_path, monkeypatch) -> None:
    captured: dict = {}
    ready = Ready(
        worker_pid=777, generation=1, model_bundle_id=FAKE_BUNDLE, recipe_id="r", fake=True, device=None,
        load_ms=1.0, load_count=1, cuda_init_count=0,
    )  # fmt: skip

    class FakePopen:
        def __init__(self, args, **kwargs) -> None:
            captured.update(kwargs, args=args)
            self.pid = 4242
            self.stdin = io.BytesIO()
            self.stdout = io.BytesIO(protocol.encode(ready))
            self.stderr = io.BytesIO(b"worker log line\n")
            self.code = None

        def poll(self):
            return self.code

        def wait(self, timeout=None):
            self.code = 0
            return 0

    class FakeJob:
        def assign(self, pid: int) -> None: ...

        def terminate(self) -> None: ...

        def close(self) -> None: ...

    monkeypatch.setattr(subprocess, "Popen", FakePopen)
    monkeypatch.setattr(childproc, "_Job", FakeJob)
    monkeypatch.setenv("HF_TOKEN", "secret")
    monkeypatch.setenv("IATDN_GPU_WORKER_FAKE", "1")  # inherited switches never reach the worker
    client = GpuWorkerClient(
        WorkerConfig(allow_roots=(tmp_path,), cwd=tmp_path, ready_timeout_s=5),
        bundle_probe=lambda: FAKE_BUNDLE,
    )
    assert client.start() == ready
    flags = captured["creationflags"]
    assert flags & CREATE_NO_WINDOW and flags & BELOW_NORMAL_PRIORITY_CLASS and not flags & DETACHED_PROCESS
    assert captured["stdin"] is subprocess.PIPE and captured["stdout"] is subprocess.PIPE
    assert captured["stderr"] is subprocess.PIPE
    args = captured["args"]
    assert args[1:4] == ["-I", "-m", WORKER_MODULE]
    assert args[args.index("--generation") + 1] == "1" and args[args.index("--bundle-id") + 1] == FAKE_BUNDLE
    assert "HF_TOKEN" not in captured["env"] and "IATDN_GPU_WORKER_FAKE" not in captured["env"]
    status = client.status()
    assert status.ready and status.state == "ready" and status.generation == 1 and status.fake
    assert status.pid == 4242 and status.worker_pid == 777
    client.stop()
    assert client.status().state == "stopped"


def test_warm_idle_prompt_is_an_explicit_worker_flag(tmp_path) -> None:
    from i_am_the_director_now.inference.client import build_worker_args

    cfg = WorkerConfig(allow_roots=(tmp_path,), cwd=tmp_path)
    assert "--warm-idle-prompt" not in build_worker_args(cfg, 1, FAKE_BUNDLE)  # tests and the lazy path
    warm = WorkerConfig(allow_roots=(tmp_path,), cwd=tmp_path, warm_idle_prompt=True)
    assert build_worker_args(warm, 2, FAKE_BUNDLE)[-1] == "--warm-idle-prompt"


def test_the_warm_up_passes_the_idle_prompt_in_effect_at_each_start(tmp_path) -> None:
    import base64

    from i_am_the_director_now.inference import worker as worker_module
    from i_am_the_director_now.inference.client import build_worker_args

    current = {"text": "The people breathe calmly.\nNobody speaks."}
    cfg = WorkerConfig(allow_roots=(tmp_path,), cwd=tmp_path, warm_idle_prompt=True, idle_prompt=lambda: current["text"])
    args = build_worker_args(cfg, 1, FAKE_BUNDLE)
    encoded = args[args.index("--idle-prompt-b64") + 1]
    assert base64.b64decode(encoded).decode("utf-8") == current["text"]
    assert worker_module.decode_idle_prompt(encoded) == current["text"]
    assert worker_module.decode_idle_prompt(None) == worker_module.recipe.IDLE_PROMPT
    current["text"] = "An edit made after the first start."  # a restarted worker warms the newer text
    args = build_worker_args(cfg, 2, FAKE_BUNDLE)
    assert worker_module.decode_idle_prompt(args[args.index("--idle-prompt-b64") + 1]) == current["text"]
    # Without warm-up nothing is passed; a bad value never reaches the worker.
    assert "--idle-prompt-b64" not in build_worker_args(WorkerConfig(allow_roots=(tmp_path,), cwd=tmp_path), 1, FAKE_BUNDLE)
    current["text"] = "bad \x01 control"
    with pytest.raises(protocol.ProtocolError):
        build_worker_args(cfg, 3, FAKE_BUNDLE)
    with pytest.raises(protocol.ProtocolError):
        worker_module.decode_idle_prompt("%%%")
