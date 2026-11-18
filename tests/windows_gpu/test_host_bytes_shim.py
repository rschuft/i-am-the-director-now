"""Windows host_bytes shim on the real GPU: page-lock, async H2D round trip, clean unregister.

No model weights. Run explicitly:
    .venv\\Scripts\\python.exe -I -m pytest -m windows_gpu tests/windows_gpu/test_host_bytes_shim.py
"""

import gc
import importlib
import sys

import pytest

pytestmark = [pytest.mark.windows_gpu, pytest.mark.skipif(sys.platform != "win32", reason="Windows shim")]


class RecordingCudart:
    """Delegates to the real cudart and records every register/unregister result."""

    def __init__(self, real) -> None:
        self.real = real
        self.registered: list[tuple[int, int, int]] = []
        self.unregistered: list[tuple[int, int]] = []

    def cudaHostRegister(self, ptr, nbytes, flags):  # noqa: N802 - CUDA name
        code = int(self.real.cudaHostRegister(ptr, nbytes, flags))
        self.registered.append((ptr, nbytes, code))
        return code

    def cudaHostUnregister(self, ptr):  # noqa: N802 - CUDA name
        code = int(self.real.cudaHostUnregister(ptr))
        self.unregistered.append((ptr, code))
        return code


@pytest.mark.parametrize("size", [8 << 20, 64 << 20])
def test_shimmed_host_bytes_pins_round_trips_and_unregisters(monkeypatch, size) -> None:
    import torch

    from i_am_the_director_now.inference import ltx_adapter

    assert torch.cuda.is_available()
    modules = [importlib.import_module(name) for name in ltx_adapter.HOST_BYTES_BINDERS]
    for module in modules:
        monkeypatch.setattr(module, "host_bytes", module.host_bytes)
    ltx_adapter.install_windows_host_bytes_shim()
    real = torch.cuda.cudart()
    recorder = RecordingCudart(real)
    monkeypatch.setattr(torch.cuda, "cudart", lambda: recorder)

    # The name every upstream binder now resolves (e.g. streaming_builder's host pool).
    streaming_builder = importlib.import_module("ltx_core.loader.streaming_builder")
    buffer = streaming_builder.host_bytes(size, pin=True)
    ptr = buffer.data_ptr()
    assert buffer.numel() == size and buffer.dtype == torch.uint8
    assert recorder.registered == [(ptr, size, 0)]
    assert buffer.is_pinned()

    pattern = torch.arange(size, dtype=torch.int64).remainder_(251).to(torch.uint8)
    buffer.copy_(pattern)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        on_gpu = buffer.to("cuda", non_blocking=True)
    stream.synchronize()
    assert torch.equal(on_gpu.cpu(), pattern)
    back = torch.empty_like(buffer)
    back.copy_(on_gpu)
    assert torch.equal(back, pattern)

    del buffer, on_gpu
    gc.collect()
    assert recorder.unregistered == [(ptr, 0)], "release must unregister the page-locked range"
    # (No second cudaHostUnregister probe here: its expected error would stay pending in the
    # CUDA runtime's last-error slot and surface in the next torch CUDA call.)
