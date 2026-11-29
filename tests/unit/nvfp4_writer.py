"""A small NVFP4 writer for tests (S14): the layout of ltx-kernels docs/NVFP4.md, written independently of the app.

Per row and block of 16 values: block scale ``e4m3(amax / 6 / tensor_scale)``, codes the nearest E2M1 value of
``x / (tensor_scale * block)``, element ``2j`` in the high nibble, block scales zero-padded to 128x4 tiles and placed at
the cuBLAS tiled offset ``tile*512 + (row%32)*16 + ((row%128)//32)*4 + col%4``.
"""

from __future__ import annotations

import torch

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])


def tiled_offset(row: int, col: int, padded_cols: int) -> int:
    tile = (row // 128) * (padded_cols // 4) + col // 4
    return tile * 512 + (row % 32) * 16 + ((row % 128) // 32) * 4 + col % 4


def swizzle(plain: torch.Tensor) -> torch.Tensor:
    rows, cols = plain.shape
    pr, pc = (rows + 127) // 128 * 128, (cols + 3) // 4 * 4
    flat = torch.zeros(pr * pc, dtype=torch.uint8)
    raw = plain.view(torch.uint8)
    for r in range(rows):
        for c in range(cols):
            flat[tiled_offset(r, c, pc)] = raw[r, c]
    return flat.view(pr, pc).view(torch.float8_e4m3fn)


def quantize(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(packed U8 [N, K/2], tiled block scales F8_E4M3, tensor scale F32 [])`` of a float ``[N, K]`` weight."""
    w = w.float()
    n, k = w.shape
    tensor_scale = (w.abs().amax() / (448.0 * 6.0)).clamp(min=1e-12)
    blocks = w.view(n, k // 16, 16)
    block = (blocks.abs().amax(-1) / 6.0 / tensor_scale).clamp(max=448.0).to(torch.float8_e4m3fn)
    total = (block.float() * tensor_scale).unsqueeze(-1)
    scaled = torch.where(total > 0, blocks / torch.where(total > 0, total, 1.0), 0.0).clamp(-6, 6)
    codes = (scaled.unsqueeze(-1) - E2M1).abs().argmin(-1).view(n, k)
    packed = ((codes[:, 0::2] << 4) | codes[:, 1::2]).to(torch.uint8)
    return packed, swizzle(block), tensor_scale.reshape(())


def reference_dequantize(packed: torch.Tensor, tiled: torch.Tensor, tensor_scale: torch.Tensor) -> torch.Tensor:
    """Element by element, from the layout's definition (float32): ``e2m1[code] * (tensor_scale * block)``."""
    n, half = packed.shape
    pc = tiled.shape[1]
    flat = tiled.view(torch.uint8).reshape(-1)
    out = torch.empty(n, half * 2)
    ts = float(tensor_scale)
    for r in range(n):
        for j in range(half):
            byte = int(packed[r, j])
            for i, code in enumerate((byte >> 4, byte & 15)):
                col = 2 * j + i
                b = flat[tiled_offset(r, col // 16, pc)].view(torch.float8_e4m3fn).float()
                out[r, col] = float(E2M1[code]) * float(torch.tensor(ts, dtype=torch.float32) * b)
    return out
