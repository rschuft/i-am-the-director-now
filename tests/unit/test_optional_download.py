"""S14: the optional NVFP4 transformer is downloaded only when the Owner asks in Settings > Models (asked first with its
size, then the one download service, then the models selected again), and the lock pins the official file."""

from __future__ import annotations

import pytest

from i_am_the_director_now.application.runtime_downloads import Downloading, DownloadsMixin
from i_am_the_director_now.models import downloads as dl
from i_am_the_director_now.models.downloads import ModelsNeeded
from i_am_the_director_now.models.manifest import BUNDLE_SPECS, LTX_NVFP4_TRANSFORMER, ModelLock
from tests.unit.test_models import REPO_ROOT


class Downloads:
    def __init__(self) -> None:
        self.requirements = dl.app_requirements()
        self.started: list = []

    def offer(self, op, names=None, mode=None):  # noqa: ANN001
        return {"operation": op, "models": [{"name": n} for n in names], "enough_space": True, "text": "?", "no_text": ""}

    def start(self, op, on_ready, names=None, key=None, who=None):  # noqa: ANN001
        self.started.append((op, tuple(names), on_ready))
        return {"running": True}


class Runtime(DownloadsMixin):
    def __init__(self) -> None:
        self.downloads = Downloads()
        self.reloaded = 0

    def reload_models(self):
        self.reloaded += 1
        return {"loaded": []}


def test_asked_first_then_downloaded_then_the_models_are_selected_again() -> None:
    rt = Runtime()
    with pytest.raises(ModelsNeeded) as asked:
        rt.download_optional_model("ltx-nvfp4-transformer", None)
    assert asked.value.offer["operation"] == dl.VIDEO_OPTION
    result = rt.download_optional_model("ltx-nvfp4-transformer", True)
    assert isinstance(result, Downloading)
    ((op, names, on_ready),) = rt.downloads.started
    assert (op, names) == (dl.VIDEO_OPTION, ("ltx-nvfp4-transformer",))
    on_ready()
    assert rt.reloaded == 1
    with pytest.raises(LookupError):
        rt.download_optional_model("ltx", True)  # only the optional video files are offered here


def test_no_operation_asks_for_it_on_its_own() -> None:
    req = next(r for r in dl.app_requirements() if r.name == "ltx-nvfp4-transformer")
    assert req.operations == (dl.VIDEO_OPTION,) and req.spec.on_request and req.spec.optional and req.spec.gated
    assert all("ltx-nvfp4-transformer" not in [x.name for x in dl.app_requirements() if op in x.operations]
               for op in dl.OPERATIONS if op != dl.VIDEO_OPTION)  # fmt: skip
    text = dl.offer_text([{"label": req.label, "bytes": 18_721_548_408}], dl.VIDEO_OPTION)
    assert text.startswith("Download LTX-2.5 NVFP4 transformer (4-bit, optional) (18.7 GB)? It is optional.")


def test_the_lock_pins_the_official_nvfp4_file() -> None:
    spec = BUNDLE_SPECS["ltx-nvfp4-transformer"]
    assert spec is LTX_NVFP4_TRANSFORMER and spec.directory == "video/ltx-2.5"
    assert spec.local(spec.files[0]) == "transformer/ltx-2.5-22b-distilled-transformer-nvfp4.safetensors"
    locked = ModelLock.load(REPO_ROOT / "models.lock.json").bundles["ltx-nvfp4-transformer"]
    assert (locked.repository, locked.revision) == ("Lightricks/LTX-2.5", "49b093a39c19169a8a81721dcc541e07e945232f")
    (f,) = locked.files
    assert (f.path, f.bytes, f.sha256) == ("diffusion_models/ltx-2.5-22b-distilled-transformer-nvfp4.safetensors",
                                           18_721_548_408,
                                           "4b94231e734c1950f8f6826cb8bd8715d94be5b3e04f8256ee060c5bc3886c30")  # fmt: skip
    assert f.verification == "verified"  # verified against the bytes by the app's own download (S14)
