"""The measurement-only VRAM cap (post-S13 W48b, ``inference/vram_cap.py``): the setting, the capped card's figures,
how it reaches the worker (never inherited), the room check and the image model's child. No GPU: torch's CUDA calls
are faked where a function makes them."""

from __future__ import annotations

import io
import json

import pytest

from i_am_the_director_now import device_memory
from i_am_the_director_now.application import runtime_support
from i_am_the_director_now.inference import client as client_module
from i_am_the_director_now.inference import vram_cap
from i_am_the_director_now.settings import Settings

# The real function (the unit conftest replaces the module attribute with a roomy fake in every test).
REAL_DEVICE_FREE_GIB = runtime_support.device_free_gib
ENV = vram_cap.VRAM_CAP_ENV
GIB = 2**30


def test_the_setting_is_a_positive_number_of_gib_or_nothing() -> None:
    assert ENV == "IATDN_GPU_WORKER_VRAM_CAP_GIB"  # a worker-only name: dropped when inherited
    assert vram_cap.cap_gib({}) is None and vram_cap.cap_gib({ENV: "  "}) is None
    assert vram_cap.cap_gib({ENV: "24"}) == 24.0 and vram_cap.cap_gib({ENV: "15.5"}) == 15.5
    for bad in ("abc", "0", "-1", "nan", "inf"):
        with pytest.raises(vram_cap.VramCapError, match=ENV):
            vram_cap.cap_gib({ENV: bad})


def test_the_capped_card_has_the_same_memory_in_use_and_never_more_than_the_real_one() -> None:
    assert vram_cap.capped_free(30.0, 31.84, None) == (30.0, 31.84)  # no cap: the real figures
    free, total = vram_cap.capped_free(30.0, 31.84, 24.0)  # 1.84 GiB in use (the desktop) on a 24 GiB card
    assert total == 24.0 and free == pytest.approx(22.16)  # not rounded (up): a decision never gets more than was read
    assert vram_cap.capped_free(20.0, 31.847, 24.0)[0] == 24.0 - (31.847 - 20.0)
    assert vram_cap.capped_free(10.0, 31.84, 16.0) == (0.0, 16.0)  # more in use than the capped card holds
    assert vram_cap.capped_free(30.0, 31.84, 48.0) == (30.0, 31.84)  # a cap above the card is the card


def test_the_client_hands_the_cap_to_the_worker_explicitly_and_only_when_set(tmp_path, monkeypatch) -> None:
    settings = Settings(repo_root=tmp_path, port=8765)
    monkeypatch.delenv(ENV, raising=False)
    assert client_module.default_worker_config(settings).extra_env == ()  # unset: the worker's environment as before
    monkeypatch.setenv(ENV, "16")
    config = client_module.default_worker_config(settings)
    assert config.extra_env == ((ENV, "16.0"),)
    env = client_module.worker_environment(config)
    assert env[ENV] == "16.0"  # set by the client ...
    monkeypatch.setenv(ENV, "abc")
    with pytest.raises(vram_cap.VramCapError):  # a bad value stops the app before any worker starts
        client_module.default_worker_config(settings)
    monkeypatch.setenv(ENV, "16")
    plain = client_module.worker_environment(client_module.WorkerConfig(allow_roots=(tmp_path,), cwd=tmp_path,
                                                                         log_file=tmp_path / "w.log"))  # fmt: skip
    assert ENV not in plain  # ... never inherited


def test_the_room_check_reads_the_capped_card(monkeypatch) -> None:
    monkeypatch.setattr(device_memory, "read", lambda: device_memory.Card(30.0, 31.84))  # ADR 0031: memory.free
    monkeypatch.delenv(ENV, raising=False)
    assert REAL_DEVICE_FREE_GIB() == 30.0
    monkeypatch.setenv(ENV, "24")
    assert REAL_DEVICE_FREE_GIB() == pytest.approx(22.16)
    monkeypatch.setattr(device_memory, "read", lambda: None)
    assert REAL_DEVICE_FREE_GIB() is None  # unreadable stays unreadable


def test_the_worker_caps_its_allocator_to_what_the_capped_card_has_free(monkeypatch) -> None:
    import torch

    calls: list[tuple[float, object]] = []
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: pytest.fail("torch's own view decides nothing"))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda d: type("P", (), {"total_memory": 32 * GIB})())
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda f, d=None: calls.append((f, d)))
    # ADR 0031: read before the worker's context (worker_card), device-wide; its own context is then taken off (13.84 -
    # 0.62; before, torch's view, which left other processes out and the context in). No headroom, as before.
    monkeypatch.setattr(device_memory, "read", lambda: device_memory.Card(29.84, 32.0))
    assert vram_cap.worker_card({}) is None and vram_cap.cap_worker("cuda:0", None) is None and calls == []  # unset
    figures = vram_cap.cap_worker("cuda:0", vram_cap.worker_card({ENV: "16"}))
    assert calls and calls[0][1] == "cuda:0"
    assert figures["capped_total_gib"] == 16.0 and figures["allocator_limit_gib"] == pytest.approx(13.22, abs=0.01)
    monkeypatch.setattr(device_memory, "read", lambda: None)
    with pytest.raises(vram_cap.VramCapError, match="cannot be read"):  # its measurement would mean nothing
        vram_cap.worker_card({ENV: "16"})


def _serve(tmp_path, monkeypatch, fit: dict) -> dict:
    from i_am_the_director_now.imagegen import driver

    class Runner:
        fused = 0

        def __init__(self, job, events, *, offload: bool = False, lean: bool = False) -> None:  # noqa: ANN001
            fractions.append("offload" if offload else "whole")

    fractions: list[float] = []
    monkeypatch.setattr(driver, "Flux2Klein", Runner)
    monkeypatch.setattr(driver, "memory", lambda: {})
    monkeypatch.setattr(driver.host_memory, "read", lambda: None)  # never this computer's
    monkeypatch.setattr(driver, "_render_views", lambda runner, job, events: {"end_still": 1.0})
    import torch

    monkeypatch.setattr(device_memory, "read", lambda: device_memory.Card(30.0, 32.0))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda d: type("P", (), {"total_memory": 32 * GIB})())
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda f, *a: fractions.append(f))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda: 0)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: 0)
    path = tmp_path / "job.json"
    path.write_text(json.dumps({"family": "flux2-klein", "loras": [], "views": [], "fit": fit}), encoding="utf-8")
    out = io.StringIO()
    driver.serve(iter([str(path)]), out)
    result = json.loads(out.getvalue().splitlines()[0][len(driver.RESULT_MARK):])
    result["fractions"] = fractions
    return result


def test_the_image_model_checks_and_caps_against_the_capped_card(tmp_path, monkeypatch) -> None:
    """ADR 0031: the limit also takes off the process's own CUDA context (0.62), and what a card that is not whole-sized
    does depends on whether klein has it to itself (``exclusive``)."""
    real = _serve(tmp_path, monkeypatch, {})  # 30 of 32 GiB free: klein loads, limited to free - headroom - context
    assert real["ok"] and real["free_gib_before"] == 30.0 and real["total_gib"] == 32.0 and "vram_cap_gib" not in real
    assert real["fractions"] == [pytest.approx((28.5 - 0.62) / 32), "whole"] and real["idle"]["free_gib"] == 30.0
    assert "mode" not in real  # the RESULT as before W51
    big = _serve(tmp_path, monkeypatch, {"vram_cap_gib": 26.0})  # 24 GiB free on a 26 GiB card: it fits
    assert big["ok"] and big["free_gib_before"] == 24.0 and big["total_gib"] == 26.0
    assert big["fractions"] == [pytest.approx((22.5 - 0.62) / 32), "whole"] and big["idle"]["free_gib"] == 24.0
    # 22 GiB free on a 24 GiB card: below the 22.5 klein needs whole. Beside the worker no fit; alone offloaded
    busy = _serve(tmp_path, monkeypatch, {"vram_cap_gib": 24.0})
    assert busy.get("no_fit") is True and busy["free_gib_before"] == 22.0 and busy["fractions"] == []
    assert "mode" not in busy
    for cap, free in ((24.0, 22.0), (16.0, 14.0), (12.0, 10.0)):
        alone = _serve(tmp_path, monkeypatch, {"exclusive": True, "vram_cap_gib": cap})
        assert alone["ok"] and alone["mode"] == "offload"
        assert alone["fractions"] == [pytest.approx((free - 1.5 - 0.62) / 32), "offload"]
    # 4 GiB free on a 6 GiB card: below the offloaded need (3.9 + 1.5)
    tiny = _serve(tmp_path, monkeypatch, {"exclusive": True, "vram_cap_gib": 6.0})
    assert tiny.get("no_fit") is True and "mode" not in tiny and tiny["fractions"] == []


def test_klein_is_told_the_cap_only_when_it_is_set(tmp_path, monkeypatch) -> None:
    from .test_end_hold import KleinRig, _ok

    rig = KleinRig(tmp_path)
    monkeypatch.setenv(ENV, "24")
    rig.results.put(_ok(13.3))
    rig.maker.make(rig.job(1), keep_resident=False)
    assert rig.children[0].jobs[0]["fit"]["vram_cap_gib"] == 24.0
    monkeypatch.delenv(ENV)
    rig.results.put(_ok(13.3))
    rig.maker.make(rig.job(2), keep_resident=False)
    assert "vram_cap_gib" not in rig.children[1].jobs[0]["fit"]  # the request exactly as before
