"""Reference-sheet conditioning for the pinned LTX pipeline (post-S13 I7; GPU worker only).

Identity hold through Lightricks' LTX-2.5 IC-LoRA Ingredients: the LoRA is fused into the identity-hold bundle
(``models/reference_sheet.py``, ``resolver.select_bundle(reference_sheet=True)``), and every stage of the render
also attends to ONE composite reference sheet (``media/reference_sheet.py``) supplied as a static video, the
model card's input: "the still sheet looped to the output's length and frame rate", at the output resolution
(downscale factor 1).

The conditioning is upstream's own IC-LoRA reference path, unchanged (ltx-pipelines 1.6.2):
``ltx_pipelines.iclora_utils.append_ic_lora_reference_video_conditionings``, the function
``chunks/conditionings.py`` ``reference_video_conditionings_for_chunk`` calls for every chunk of
``ICLoraPipeline``. It preprocesses the reference frames (``video_preprocess``: resize and centre-crop to the
stage's pixel size, [-1, 1]), encodes them with the pipeline's VAE encoder (untiled, as upstream does for an
untiled stage), and appends a ``VideoConditionByReferenceLatent``: clean tokens (denoise mask ``1 - strength``
= 0) at the SAME space/time coordinates as the target's, never output frames. The only adaptation is where the
frames come from: upstream decodes a video file (``SequentialVideoFrameSource``); here the frames are the sheet
still repeated (the function's own ``frames=`` input), so no video file is written.

Where it is applied: our ``DistilledPipeline`` builds its per-chunk conditionings with ``_video_conditionings``
(``distilled.py``); :meth:`ReferenceSheetConditioning.wrap` appends the reference items after upstream's items
in every stage (wrapping like the motion prefix and the MSR references do). Both stages: the LoRA is fused into
the whole bundle, so this is ``ICLoraPipeline``'s ``--stage-2-ic-lora`` layout (``resolve_ic_lora_stages(
stage_2_ic_lora=True)``: LoRA and reference on stage 1 at half size and on the full-size stage 2); upstream's
default keeps stage 2 plain, which a fused LoRA cannot. The motion prefix (latent 0), the scene reference guide
(an out-of-clip keyframe) and the seam residual are unchanged; ``reference_prefix_frames`` is the chunk's own
carry (0: the app renders one chunk).

Length: :data:`recipe.INGREDIENTS_REFERENCE_FRAMES` ``None`` repeats the sheet over the whole render (313 or 289
frames, the card's rule); an int N uses only the first N frames' coordinates (the trained 121-frame bucket).
"""

from __future__ import annotations

import hashlib
import inspect
import logging
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import torch
from ltx_core.conditioning import ConditioningItem, VideoConditionByReferenceLatent
from ltx_core.types import VIDEO_SCALE_FACTORS
from ltx_pipelines.chunks import Chunk, MakeVideoConditionings
from ltx_pipelines.iclora_utils import append_ic_lora_reference_video_conditionings
from ltx_pipelines.utils.types import LoadedImageConditioning
from PIL import Image

from i_am_the_director_now.inference import recipe
from i_am_the_director_now.inference.engine import WorkerFailure
from i_am_the_director_now.inference.protocol import ReferenceSheetRef

log = logging.getLogger("i_am_the_director_now.gpu_worker.ingredients")

# The upstream code this module calls, guarded by source hash (ltx-pipelines / ltx-core 1.6.2).
_UPSTREAM_SHA256 = {
    "append_ic_lora_reference_video_conditionings": "7c06a7a9bb434d544af3405ed0af3633c0595647c0fe5c80e101acc62e913681",
    "VideoConditionByReferenceLatent.apply_to": "724a5bb347f52e946225ebeb0b8b4ad31220b19cf986e1c62272c8bd3ef341e9",
}


def _source_sha256(obj: Any) -> str:
    return hashlib.sha256(inspect.getsource(obj).encode("utf-8")).hexdigest()


def check_upstream() -> None:
    """Fail loudly if the upstream reference path changed (re-review this module)."""
    for name, obj in (("append_ic_lora_reference_video_conditionings", append_ic_lora_reference_video_conditionings),
                      ("VideoConditionByReferenceLatent.apply_to", VideoConditionByReferenceLatent.apply_to)):  # fmt: skip
        digest = _source_sha256(obj)
        if digest != _UPSTREAM_SHA256[name]:
            raise RuntimeError(f"upstream {name} changed (sha256 {digest}); re-review inference/ingredients.py")


def reference_frames(pixel_frames: int, policy: int | None = None) -> int:
    """Frames of the static reference video for a chunk of ``pixel_frames`` (see the module doc)."""
    policy = recipe.INGREDIENTS_REFERENCE_FRAMES if policy is None else policy
    if not policy:
        return pixel_frames
    frames = min(int(policy), pixel_frames)
    t = VIDEO_SCALE_FACTORS.time
    return ((frames - 1) // t) * t + 1  # on the causal grid


class ReferenceSheetConditioning:
    """One job's reference sheet, conditioned into every stage at that stage's size."""

    def __init__(self, ref: ReferenceSheetRef, still: torch.Tensor) -> None:
        check_upstream()
        self.ref = ref
        self.still = still  # (1, H, W, 3) uint8, CPU: one frame as upstream's frame sources yield it
        self.encoded: list[dict[str, Any]] = []  # per stage: size, frames, reference latent shape (log/evidence)

    @classmethod
    def load(cls, ref: ReferenceSheetRef) -> ReferenceSheetConditioning:
        with open(ref.path, "rb") as fh:
            data = fh.read()
        if hashlib.sha256(data).hexdigest() != ref.sha256:
            raise WorkerFailure(f"reference sheet {ref.path} does not match its SHA-256")
        with Image.open(ref.path) as opened:
            pixels = np.asarray(opened.convert("RGB"), dtype=np.uint8).copy()
        return cls(ref, torch.from_numpy(pixels).unsqueeze(0))

    def items(self, chunk: Chunk, image_conditioner: Any) -> list[ConditioningItem]:
        assert chunk.video is not None
        height = chunk.video.shape[-2] * VIDEO_SCALE_FACTORS.height
        width = chunk.video.shape[-1] * VIDEO_SCALE_FACTORS.width
        frames = reference_frames(chunk.layout.pixel_frames)
        dtype, device = chunk.video.dtype, chunk.video.device

        def encode(encoder: Any) -> list[ConditioningItem]:
            still = self.still.to(device)

            def repeated() -> Iterator[torch.Tensor]:
                for _ in range(frames):
                    yield still

            items: list[ConditioningItem] = []
            append_ic_lora_reference_video_conditionings(
                items, [(self.ref.path, float(recipe.INGREDIENTS_STRENGTH))], height=height, width=width,
                num_frames=frames, starting_frame=0, video_encoder=encoder, dtype=dtype, device=device,
                reference_downscale_factor=1, reference_temporal_scale_factor=1, conditioning_attention_strength=1.0,
                conditioning_attention_mask=None, tiling_config=None, frames=repeated(),
                reference_prefix_frames=chunk.layout.prev_video_carry_frames,
            )  # fmt: skip
            shapes = [list(item.latent.shape) for item in items if isinstance(item, VideoConditionByReferenceLatent)]
            self.encoded.append({"width": width, "height": height, "frames": frames, "latents": shapes})
            log.info("reference sheet at %dx%d: %d frames -> latent %s, strength %g", width, height, frames, shapes,
                     float(recipe.INGREDIENTS_STRENGTH))  # fmt: skip
            return items

        return image_conditioner(encode)

    def wrap(self, upstream: Callable[[list[LoadedImageConditioning], int], MakeVideoConditionings],
             image_conditioner: Any) -> Callable[[list[LoadedImageConditioning], int], MakeVideoConditionings]:  # fmt: skip
        """The pipeline's ``_video_conditionings`` with the reference appended after its items, every stage."""

        def video_conditionings(images: list[LoadedImageConditioning], num_frames: int) -> MakeVideoConditionings:
            inner = upstream(images, num_frames)

            def make(chunk: Chunk) -> list[ConditioningItem]:
                items = inner(chunk)
                if chunk.video is None:
                    return items
                return [*items, *self.items(chunk, image_conditioner)]

            return make

        return video_conditionings
