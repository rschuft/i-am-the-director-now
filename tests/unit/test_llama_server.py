"""llama-server supervision without a subprocess or network (fake child, stubbed HTTP)."""

import hashlib
from pathlib import Path

import pytest

from i_am_the_director_now.settings import Settings
from i_am_the_director_now.steering import llama_server as ls
from i_am_the_director_now.steering.llama_server import (
    LlamaServer,
    LlamaServerConfig,
    LlamaServerError,
    build_server_args,
    default_thread_count,
    parse_chat_response,
    resolve_llama_server,
)

ALIAS = "director@0314792d7f1f"


def _cfg(tmp_path: Path, **kw) -> LlamaServerConfig:
    return LlamaServerConfig(
        server_exe=tmp_path / "llama-server.exe",
        model=tmp_path / "model.gguf",
        mmproj=tmp_path / "mmproj.gguf",
        model_alias=ALIAS,
        cwd=tmp_path,
        threads=6,
        ready_timeout_s=kw.pop("ready_timeout_s", 2.0),
        **kw,
    )


def _flag(args: list[str], name: str) -> str:
    return args[args.index(name) + 1]


def test_server_args_are_cpu_only_loopback_and_bounded(tmp_path) -> None:
    args = build_server_args(_cfg(tmp_path), 51234)
    assert args[0].endswith("llama-server.exe")
    assert _flag(args, "--host") == "127.0.0.1" and _flag(args, "--port") == "51234"
    assert _flag(args, "--ctx-size") == "8192" and _flag(args, "--parallel") == "1"
    assert _flag(args, "--threads") == "6" == _flag(args, "--threads-batch")
    assert _flag(args, "--device") == "none" and _flag(args, "--n-gpu-layers") == "0"
    assert "--no-mmproj-offload" in args and _flag(args, "--fit") == "off"
    assert _flag(args, "--model").endswith("model.gguf") and _flag(args, "--mmproj").endswith("mmproj.gguf")
    assert _flag(args, "--alias") == ALIAS
    assert "--jinja" in args and _flag(args, "--reasoning") == "off"
    assert "--cache-prompt" in args and "--no-webui" in args and "--offline" in args
    assert not {"--chat-template", "--chat-template-file", "--tools", "--agent", "--api-key", "--props"} & set(args)


@pytest.mark.parametrize(("logical", "expected"), [(32, 8), (16, 4), (8, 2), (4, 2), (64, 8)])
def test_thread_budget_leaves_cores_free(logical: int, expected: int) -> None:
    assert default_thread_count(logical) == expected


class FakeChild:
    instances: list["FakeChild"] = []

    def __init__(self, args, *, env, cwd, log_file=None) -> None:
        self.args, self.env, self.cwd = args, env, cwd
        self.pid = 1000 + len(FakeChild.instances)
        self.code = None
        self.output = type("Tail", (), {"lines": staticmethod(lambda: ["log line"])})()
        FakeChild.instances.append(self)

    def poll(self):
        return self.code

    def terminate_tree(self, timeout: float = 10.0):
        self.code = 1
        return 1

    def gone(self) -> bool:  # the whole tree's exit is confirmed (``ManagedChild.gone``)
        return self.code is not None


class StuckChild(FakeChild):
    """A server whose launcher exits when its tree is ended, while a process of its tree stays until ``goes``."""

    def __init__(self, args, *, env, cwd, log_file=None) -> None:
        super().__init__(args, env=env, cwd=cwd, log_file=log_file)
        self.goes = False
        self.ends = 0

    def terminate_tree(self, timeout: float = 10.0):
        self.ends += 1
        return super().terminate_tree(timeout)

    def gone(self) -> bool:
        return self.code is not None and self.goes


@pytest.fixture
def fake_http(monkeypatch):
    calls: list[tuple[str, str]] = []

    def request(self, method, path, payload, *, timeout_s):
        calls.append((method, path))
        if path == "/health":
            return 200, {"status": "ok"}
        if path == "/v1/models":
            return 200, {"data": [{"id": ALIAS}]}
        if path == "/props":
            return 200, {"modalities": {"vision": True}}
        return 200, {"choices": [{"message": {"content": "Red"}, "finish_reason": "stop"}], "timings": {}}

    monkeypatch.setattr(LlamaServer, "_request", request)
    FakeChild.instances = []
    return calls


def test_start_validates_and_sanitizes_child_environment(tmp_path, fake_http, monkeypatch) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_secret")
    monkeypatch.setenv("LLAMA_ARG_N_GPU_LAYERS", "99")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    server = LlamaServer(_cfg(tmp_path), spawn=FakeChild)
    server.start()
    child = FakeChild.instances[0]
    assert server.alive and server.pid == child.pid
    assert server.multimodal.ok and server.multimodal.model_id == ALIAS
    env = child.env
    assert "HF_TOKEN" not in env and "LLAMA_ARG_N_GPU_LAYERS" not in env
    assert env["CUDA_VISIBLE_DEVICES"] == "-1"
    key = env["LLAMA_API_KEY"]
    assert len(key) >= 32 and key not in " ".join(child.args)
    assert [p for _, p in fake_http] == ["/health", "/v1/models", "/props", "/v1/chat/completions"]
    server.stop()
    assert not server.alive and child.code == 1


def test_validation_failure_stops_server(tmp_path, fake_http, monkeypatch) -> None:
    orig = LlamaServer._request

    def no_vision(self, method, path, payload, *, timeout_s):
        if path == "/props":
            return 200, {"modalities": {"vision": False}}
        return orig(self, method, path, payload, timeout_s=timeout_s)

    monkeypatch.setattr(LlamaServer, "_request", no_vision)
    server = LlamaServer(_cfg(tmp_path), spawn=FakeChild)
    with pytest.raises(LlamaServerError, match="vision"):
        server.start()
    assert not server.alive and FakeChild.instances[0].code == 1


def test_wrong_probe_answer_fails_validation(tmp_path, fake_http, monkeypatch) -> None:
    orig = LlamaServer._request

    def blue(self, method, path, payload, *, timeout_s):
        if path == "/v1/chat/completions":
            return 200, {"choices": [{"message": {"content": "Blue"}, "finish_reason": "stop"}]}
        return orig(self, method, path, payload, timeout_s=timeout_s)

    monkeypatch.setattr(LlamaServer, "_request", blue)
    with pytest.raises(LlamaServerError, match="incorrectly"):
        LlamaServer(_cfg(tmp_path), spawn=FakeChild).start()


def test_a_server_whose_exit_is_not_confirmed_is_kept_and_nothing_starts_beside_it(tmp_path, fake_http) -> None:
    """Stop ends the server's tree and forgets it only once its exit is confirmed (``gone``). Until then it is never used
    again, and a start tries once more to end it and starts nothing while it may still be there."""
    server = LlamaServer(_cfg(tmp_path), spawn=StuckChild)
    server.start()
    stuck = FakeChild.instances[0]
    server.stop()  # never raises: a close stays bounded
    assert stuck.ends == 1 and not server.alive and server.pid is None
    with pytest.raises(LlamaServerError, match="could not be ended"):
        server.start()
    assert stuck.ends == 2 and len(FakeChild.instances) == 1  # tried again; no second server beside it
    with pytest.raises(LlamaServerError, match="could not be ended"):
        server.chat({"messages": []}, timeout_s=1.0)  # a request does not reach it either (one more attempt)
    assert stuck.ends == 3 and len(FakeChild.instances) == 1
    stuck.goes = True  # its last process went
    server.start()
    assert stuck.ends == 4 and len(FakeChild.instances) == 2 and server.pid == FakeChild.instances[1].pid
    server.stop()
    assert not server.alive


def test_child_exit_during_startup_reports_log(tmp_path, monkeypatch) -> None:
    def spawn(args, **kw):
        child = FakeChild(args, **kw)
        child.code = 3
        return child

    monkeypatch.setattr(LlamaServer, "_request", lambda *a, **k: (_ for _ in ()).throw(OSError("refused")))
    with pytest.raises(LlamaServerError, match="exited during startup"):
        LlamaServer(_cfg(tmp_path), spawn=spawn).start()


def test_crash_restart_is_lazy_and_bounded(tmp_path, fake_http) -> None:
    server = LlamaServer(_cfg(tmp_path), spawn=FakeChild, max_restarts=2)
    server.start()
    for expected in (1, 2):
        FakeChild.instances[-1].code = -1  # crash
        assert not server.alive
        reply = server.chat({"messages": []}, timeout_s=1.0)
        assert reply.content == "Red" and server.restarts == expected
        assert reply.pid == FakeChild.instances[-1].pid
    FakeChild.instances[-1].code = -1
    with pytest.raises(LlamaServerError, match="restart budget"):
        server.chat({"messages": []}, timeout_s=1.0)


def test_chat_timeout_and_http_errors(tmp_path, fake_http, monkeypatch) -> None:
    server = LlamaServer(_cfg(tmp_path), spawn=FakeChild)
    server.start()

    def slow(self, method, path, payload, *, timeout_s):
        raise TimeoutError("timed out")

    monkeypatch.setattr(LlamaServer, "_request", slow)
    with pytest.raises(ls.LlamaRequestTimeout):
        server.chat({}, timeout_s=0.01)
    monkeypatch.setattr(LlamaServer, "_request", lambda *a, **k: (500, {"error": "boom"}))
    with pytest.raises(LlamaServerError, match="HTTP 500"):
        server.chat({}, timeout_s=1.0)
    assert server.alive  # a failed request does not take the service down


def _until(check, what: str) -> None:
    import threading

    done = threading.Event()
    for _ in range(2000):  # bounded: 2000 x 5 ms
        if check():
            return
        done.wait(0.005)
    raise AssertionError(f"timed out waiting for {what}")


def test_a_waiting_direction_goes_before_every_waiting_caption_and_the_one_in_flight_finishes(tmp_path, fake_http,
                                                                                            monkeypatch) -> None:  # fmt: skip
    """W4: the director's one slot (``--parallel 1``): a scene request that waits goes before every waiting background
    request (Cast caption drafts); first come, first served within each; a request in flight is never cut off."""
    import threading

    server = LlamaServer(_cfg(tmp_path), spawn=FakeChild)
    server.start()
    order: list[str] = []
    release = {name: threading.Event() for name in ("c0", "c1", "c2", "c3", "c4", "d1", "d2")}
    started = threading.Event()

    def request(self, method, path, payload, *, timeout_s):
        name = payload["name"]
        order.append(name)
        started.set()
        assert release[name].wait(5)
        return 200, {"choices": [{"message": {"content": name}, "finish_reason": "stop"}], "timings": {}}

    monkeypatch.setattr(LlamaServer, "_request", request)
    replies: dict[str, str] = {}

    def run(name: str, background: bool) -> None:
        chat = server.chat_background if background else server.chat
        replies[name] = chat({"name": name}, timeout_s=5.0).content

    threads = [threading.Thread(target=run, args=("c0", True))]
    threads[0].start()
    assert started.wait(5)  # c0 is in flight
    for i, name in enumerate(("c1", "c2", "c3", "c4")):
        threads.append(threading.Thread(target=run, args=(name, True)))
        threads[-1].start()
        _until(lambda n=i + 1: server.gate.waiting() == (0, n), f"{name} waiting")
    for i, name in enumerate(("d1", "d2")):
        threads.append(threading.Thread(target=run, args=(name, False)))
        threads[-1].start()
        _until(lambda n=i + 1: server.gate.waiting() == (n, 4), f"{name} waiting")
    for name in ("c0", "d1", "d2", "c1", "c2", "c3", "c4"):
        release[name].set()
    for t in threads:
        t.join(10)
    assert order == ["c0", "d1", "d2", "c1", "c2", "c3", "c4"]  # c0 finished; the directions jumped the captions
    assert replies == {name: name for name in release} and server.gate.waiting() == (0, 0)


def test_a_failed_request_frees_the_slot_for_the_next(tmp_path, fake_http, monkeypatch) -> None:
    server = LlamaServer(_cfg(tmp_path), spawn=FakeChild)
    server.start()
    monkeypatch.setattr(LlamaServer, "_request", lambda *a, **k: (500, {"error": "boom"}))
    with pytest.raises(LlamaServerError):
        server.chat_background({}, timeout_s=1.0)
    with pytest.raises(LlamaServerError):
        server.chat({}, timeout_s=1.0)
    assert server.gate.waiting() == (0, 0)


def test_the_director_drafts_captions_through_the_background_line() -> None:
    from i_am_the_director_now.steering.director import BackgroundTransport

    class Transport:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def chat(self, payload, timeout_s):  # noqa: ANN001, ANN201
            self.calls.append("chat")

        def chat_background(self, payload, timeout_s):  # noqa: ANN001, ANN201
            self.calls.append("background")

    t = Transport()
    BackgroundTransport(t).chat({}, 1.0)
    plain = type("Plain", (), {"chat": lambda self, payload, timeout_s: t.calls.append("plain")})()
    BackgroundTransport(plain).chat({}, 1.0)  # a transport without a background line: its chat
    assert t.calls == ["background", "plain"]


def test_parse_chat_response() -> None:
    body = {"choices": [{"message": {"content": "x", "reasoning_content": "hidden"}, "finish_reason": "length"}],
            "timings": {"prompt_n": 3}}  # fmt: skip
    reply = parse_chat_response(body, 7)
    assert (reply.content, reply.finish_reason, reply.timings, reply.pid) == ("x", "length", {"prompt_n": 3}, 7)
    with pytest.raises(LlamaServerError):
        parse_chat_response({"choices": []}, None)


def _install(tmp_path: Path, archive_sha: str) -> Settings:
    root = tmp_path / "clone"
    install = root / ".local" / "tools" / "llama"
    install.mkdir(parents=True)
    (root / "pyproject.toml").write_text("", encoding="utf-8")
    (root / "components.lock.toml").write_text(
        f'[llama_cpp]\nrelease_tag = "v0.7.0"\nbinary_build_tag = "b11669"\narchive_sha256 = "{"a" * 64}"\n'
        'install_dir = ".local/tools/llama"\nserver = "llama-server.exe"\n',
        encoding="utf-8",
    )
    exe = install / "llama-server.exe"
    exe.write_bytes(b"MZ fake")
    digest = hashlib.sha256(exe.read_bytes()).hexdigest()
    (install / "SHA256SUMS").write_text(f"# archive {archive_sha}\n{digest}  llama-server.exe\n", encoding="utf-8")
    return Settings(repo_root=root)


def test_resolve_llama_server_verifies_pinned_install(tmp_path) -> None:
    settings = _install(tmp_path, "a" * 64)
    assert resolve_llama_server(settings).name == "llama-server.exe"
    (settings.tools_dir / "llama" / "llama-server.exe").write_bytes(b"tampered")
    with pytest.raises(LlamaServerError, match="SHA-256"):
        resolve_llama_server(settings)


def test_resolve_llama_server_rejects_other_build(tmp_path) -> None:
    with pytest.raises(LlamaServerError, match="not the pinned"):
        resolve_llama_server(_install(tmp_path, "b" * 64))
