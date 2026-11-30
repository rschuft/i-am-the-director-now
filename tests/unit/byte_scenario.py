"""A fixed scene script whose worker requests must stay byte for byte the same (post-S13 I8: without an Ingredients
scene nothing changes; W37: nor once Ingredients was removed).

Only API that the pre-I8 build (a5f46b1) has too, so ``dev/switch_i8/byte_identity.py`` runs it against either source
tree and ``test_scene_model.py`` compares the requests with the ones the pre-I8 build encoded (``GOLDEN``). Three
scenes on a launch with the MSR adapter installed: identity hold off; MSR switched on and off inside a scene
(I5b's per-segment switch); a scene that starts with MSR on; then off again. Upload ids come from a counting
``uuid.uuid4``; the temporary root is written as ``<root>``.
"""

from __future__ import annotations

import inspect
import json
import uuid
from pathlib import Path
from typing import Any

from i_am_the_director_now.application.runtime import SceneRuntime
from i_am_the_director_now.domain.types import Phase
from i_am_the_director_now.inference.protocol import encode
from i_am_the_director_now.models.reference_adapter import ReferenceAdapterInfo

from .test_scene_runtime import GPU, PNG_MAGIC, SEED, TIMEOUT, FakeDirector, FakeMedia, FakeRenderer

# Post-S13 D6: the scenes render the pre-D6 12 s length (on a tree that has the parameter), so the bytes compare.
LEGACY = {"fixed_length": 288} if "fixed_length" in inspect.signature(SceneRuntime).parameters else {}
HOLD_MSR = "ltx25-distilled@feedfacecafe"
ADAPTER = ReferenceAdapterInfo(
    id="licon-msr-v2", sha256="ab" * 32, ref="overrides/lora/licon-msr-v2/msr.safetensors",
    method="Licon MSR (Multiple Subject Reference) for LTX-2.5", embedding_keys=(("slot", "msr.slot"),),
    embedding_dim=128, frequencies=16,
)  # fmt: skip
BUNDLES = {False: GPU, "msr": HOLD_MSR}


def build(root: Path, renderer: Any = None, **kwargs: Any) -> tuple[SceneRuntime, Any, Path]:
    """A runtime as start_scene_runtime builds it with the MSR adapter offered (fake services)."""
    media = FakeMedia(root / "media")
    renderer = renderer if renderer is not None else FakeRenderer()
    image = root / "table.png"
    image.write_bytes(PNG_MAGIC + b"pixels of a table")
    rt = SceneRuntime(director=FakeDirector(), renderer=renderer, media=media, gpu_bundle_id=GPU,
                      reference_adapter=ADAPTER, hold_bundles=dict(BUNDLES),
                      **{**LEGACY, **kwargs})  # fmt: skip
    return rt, renderer, image


def _published(rt: SceneRuntime, revision: int) -> None:
    record = rt.wait_for_revision(revision, TIMEOUT)
    assert record.status is Phase.PUBLISHED, record


def script(rt: SceneRuntime, image: Path) -> None:
    """The scenes (no Ingredients scene among them)."""
    _published(rt, rt.submit_seed(image, SEED))
    _published(rt, rt.submit_instruction("pours the wine"))
    _published(rt, rt.submit_instruction("smiles", direct=True))
    rt.set_identity_hold(True)  # MSR inside the scene: from the next segment (I5b)
    _published(rt, rt.submit_instruction("looks up"))
    rt.set_identity_hold(False)
    _published(rt, rt.submit_instruction("waves"))
    rt.set_identity_hold(True)  # a scene that starts with MSR on: image only, then a direction
    _published(rt, rt.submit_seed(image))
    _published(rt, rt.submit_instruction("nods"))
    rt.set_identity_hold(False)
    _published(rt, rt.submit_seed(image, SEED))


def run(root: Path, renderer: Any = None, **kwargs: Any) -> list[str]:
    """The script's encoded worker requests, the root written as ``<root>``."""
    counter = iter(range(1, 1_000_000))
    real = uuid.uuid4
    uuid.uuid4 = lambda: uuid.UUID(int=next(counter) << 64)  # upload ids differ in their first 16 hex digits
    try:
        rt, renderer, image = build(root, renderer, **kwargs)
        try:
            script(rt, image)
        finally:
            rt.close()
    finally:
        uuid.uuid4 = real
    escaped = json.dumps(str(root))[1:-1]
    return [encode(request).decode("utf-8").replace(escaped, "<root>") for request in renderer.requests]
