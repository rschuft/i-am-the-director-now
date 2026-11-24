"""Contract (post-S13 C2d): the ``mask`` background setting's loss mask reaches the trainer's own loss, on the CPU.

Runs the training environment's Python (the real ``ltx_trainer``: ``PrecomputedDataset``, the flexible strategy's
``_prepare_training_inputs`` / ``process_modality`` and ``compute_modality_loss``) with the driver's
:func:`~i_am_the_director_now.training.driver.use_loss_masks` installed, on a tiny precomputed dataset (two one-frame
items, a 2x3 latent grid, random latents): each item carries its own mask, the batch's video loss mask is exactly the
person cells, the background tokens stay noised in the input, an error on a background token costs nothing and an
error on a person token is averaged over the person tokens only (upstream's normalization). ``-B``: nothing is written
into the training environment. Skips when the environment is not built (``IATDN_TEST_TRAINING_VENV`` names another).
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

import i_am_the_director_now

SRC = Path(i_am_the_director_now.__file__).resolve().parents[1]
REPO = SRC.parent
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
MARK = "IATDN-LOSS-MASK "

SCRIPT = r'''
import json, sys
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, sys.argv[1])
root = Path(sys.argv[2])

from i_am_the_director_now.training import driver
driver.isolate_app_packages()
driver.stub_wandb()
import torch
from torch.utils.data import default_collate
from ltx_core.types import SpatioTemporalScaleFactors
from ltx_trainer.datasets import PrecomputedDataset
from ltx_trainer.training_strategies.flexible.strategy import FlexibleStrategy

class Events:
    def __init__(self):
        self.rows = []
    def emit(self, kind, **data):
        self.rows.append({"event": kind, **data})

torch.manual_seed(0)
for name in ("a", "b"):
    (root / "latents" / "stills").mkdir(parents=True, exist_ok=True)
    (root / "conditions" / "stills").mkdir(parents=True, exist_ok=True)
    torch.save({"latents": torch.randn(128, 1, 2, 3), "num_frames": 1, "height": 2, "width": 3, "fps": 24},
               root / "latents" / "stills" / f"{name}.pt")
    torch.save({"video_prompt_embeds": torch.randn(4, 8), "audio_prompt_embeds": torch.randn(4, 8),
                "prompt_attention_mask": torch.ones(4, dtype=torch.bool)}, root / "conditions" / "stills" / f"{name}.pt")
masks = {"stills/a": ["010", "011"], "stills/b": ["111", "000"]}
events = Events()
driver.use_loss_masks(masks, events)
ds = PrecomputedDataset(str(root), data_sources={"latents": "video_latents", "conditions": "conditions"})
items = [ds[0], ds[1]]
out = {"names": [str(p) for p in ds.sample_files["video_latents"]],
       "item_masks": [it[driver.LOSS_MASK_KEY].int().tolist() for it in items]}

class Sampler:
    def sample_for(self, clean):
        return torch.full((clean.shape[0],), 0.5)

strategy = object.__new__(FlexibleStrategy)
strategy.config = SimpleNamespace(video=SimpleNamespace(is_generated=True, latents_dir="latents", conditions=[]),
                                  audio=None, share_sigmas=False)
strategy._timestep_sampler = Sampler()
strategy._reference_scale_factors = None
strategy._video_scale_factors = SpatioTemporalScaleFactors.default()
batch = default_collate(items)
inputs = strategy._prepare_training_inputs(batch)
mask = inputs.video_loss_mask
out["loss_mask"] = mask.int().tolist()
out["timesteps"] = inputs.video.timesteps.values.tolist()
clean = torch.cat([items[0]["video_latents"]["latents"].reshape(128, -1).T[None],
                   items[1]["video_latents"]["latents"].reshape(128, -1).T[None]])
out["background_noised"] = bool((inputs.video.latent[~mask] - clean[~mask]).abs().min() > 0)
targets = inputs.video_targets
off = targets.clone()
off[~mask] += 5.0  # wrong everywhere the loss ignores
out["loss_background_error"] = strategy._combine_modality_losses(off, None, inputs).tolist()
one = targets.clone()
one[0, 1] += 1.0  # item a: token 1 is a person cell (row 0, column 1)
one[1, 0] += 1.0  # item b: token 0 is a person cell
out["loss_person_error"] = strategy._combine_modality_losses(one, None, inputs).tolist()
out["events"] = events.rows
try:
    driver.use_loss_masks({"stills/a": ["010", "011"]}, Events())
    ds[1]
except KeyError as exc:
    out["missing"] = str(exc)
try:
    driver.use_loss_masks({"stills/a": ["0101", "0110"], "stills/b": ["111", "000"]}, Events())
    ds[0]
except ValueError as exc:
    out["misfit"] = str(exc)
print("IATDN-LOSS-MASK " + json.dumps(out), flush=True)
'''


def _training_python() -> Path | None:
    venv = Path(os.environ.get("IATDN_TEST_TRAINING_VENV") or REPO / ".local" / "tools" / "training-venv")
    python = venv / "Scripts" / "python.exe"
    return python if python.is_file() else None


def test_the_person_mask_reaches_the_trainers_own_loss(tmp_path) -> None:
    python = _training_python()
    if python is None:
        pytest.skip("the training environment is not built (scripts: the first training builds it)")
    done = subprocess.run([str(python), "-B", "-I", "-c", SCRIPT, str(SRC), str(tmp_path / "pre")], capture_output=True,
                          text=True, timeout=600, creationflags=NO_WINDOW, check=False)  # fmt: skip
    line = next((ln for ln in done.stdout.splitlines() if ln.startswith(MARK)), None)
    assert done.returncode == 0 and line is not None, done.stderr[-3000:]
    out = json.loads(line[len(MARK):])
    assert [Path(n).as_posix() for n in out["names"]] == ["stills/a.pt", "stills/b.pt"]
    # Each item carries its own grid (one frame), and the batch's loss mask is exactly the person cells.
    assert out["item_masks"] == [[[[0, 1, 0], [0, 1, 1]]], [[[1, 1, 1], [0, 0, 0]]]]
    assert out["loss_mask"] == [[0, 1, 0, 0, 1, 1], [1, 1, 1, 0, 0, 0]]
    assert out["background_noised"]  # the background stays in the input, noised like every token
    assert all(t == 0.5 for row in out["timesteps"] for t in row)  # every token at the sampled noise level
    assert out["loss_background_error"] == [0.0, 0.0]  # background errors cost nothing
    # One unit of error on one person cell over 128 channels: masked mean = 1/(6*128)*128 / (k/6) = 1/k.
    assert out["loss_person_error"] == pytest.approx([1 / 3, 1 / 3], rel=1e-5)
    assert {"event": "loss_mask_applied", "tokens": 6, "loss_tokens": 6, "upstream_tokens": 12} in out["events"]
    assert any(e["event"] == "loss_masks" and e["items"] == 2 for e in out["events"])
    assert "stills/b" in out["missing"] and "not 3 cells" in out["misfit"]  # fail closed, never unmasked
