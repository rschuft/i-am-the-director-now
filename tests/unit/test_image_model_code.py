"""A model folder can only name the classes the app uses (W78).

An image model's ``model_index.json`` names a ``[library, class]`` for each pipeline component, and its text encoder's
``config.json`` a model type. The app loads each component with a class written in its code (``detect``
``Family.components``, ``driver.component_classes``); a folder that names anything else is refused by the detection
(the models page says why), and again by the image driver before it imports or loads anything of the model (the job's
failure says why). The modules named here are made up; nothing in this file is a real model.
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pytest

from i_am_the_director_now.imagegen import detect, still
from i_am_the_director_now.models import layout

from . import imagegen_fakes as fakes
from .test_end_hold import KleinRig
from .test_image_overlay import real_matplotlib  # noqa: F401 - the fixture

KLEIN = "flux2-klein-4b"
MADE_UP = "w78_made_up_module"  # a module no model may make the app import


def _with(**changes) -> dict:  # noqa: ANN003
    index = dict(fakes.FLUX_INDEX)
    for name, spec in changes.items():
        if spec is None:
            index.pop(name, None)
        else:
            index[name] = spec
    return index


TAMPERED = {
    "a module of its own": _with(vae=[MADE_UP, "Decoder"]),
    "another diffusers class": _with(vae=["diffusers", "AutoencoderKL"]),
    "an automatic transformers class": _with(text_encoder=["transformers", "AutoModel"]),
    "an automatic tokenizer": _with(tokenizer=["transformers", "AutoTokenizer"]),
    "a diffusers pipeline module": _with(scheduler=["flux2", "FlowMatchEulerDiscreteScheduler"]),
    "no tokenizer": _with(tokenizer=None),
    "a part klein does not have": _with(feature_extractor=[MADE_UP, "Extractor"]),
    "a string where the class goes": _with(tokenizer="ab"),
}


def _system(models: Path) -> Path:
    return fakes.diffusers_folder(layout.image_root(layout.system_root(models)), KLEIN, fakes.FLUX_INDEX,
                                  fakes.FLUX_CONFIG)  # fmt: skip


def _override_index(models: Path, index: dict) -> Path:
    folder = layout.image_root(layout.overrides_root(models)) / KLEIN
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "model_index.json").write_text(json.dumps(index), encoding="utf-8")
    return folder


@pytest.mark.parametrize("index", TAMPERED.values(), ids=TAMPERED.keys())
def test_a_model_index_naming_other_code_is_refused_with_the_reason(tmp_path, index) -> None:
    models = tmp_path / "models"
    _system(models)
    _override_index(models, index)  # the override's model_index.json over the system copy's parts
    found = detect.scan_installed(models)
    assert found.models == ()
    [refused] = [r for r in found.rejected if r.id == KLEIN]
    assert "model_index.json names" in refused.reason and "the app loads" in refused.reason
    alone = fakes.diffusers_folder(tmp_path / "alone", KLEIN, index, fakes.FLUX_CONFIG)  # a complete folder of its own
    assert detect.scan(alone.parent).models == ()


def test_the_refusal_names_what_the_folder_names_and_what_the_app_uses(tmp_path) -> None:
    models = tmp_path / "models"
    _system(models)
    _override_index(models, TAMPERED["a module of its own"])
    [refused] = detect.scan_installed(models).rejected
    assert refused.reason == (f"its model_index.json names {MADE_UP}.Decoder for the vae; a FLUX.2 [klein] model uses "
                              "diffusers.AutoencoderKLFlux2 there, and the app loads no other code")  # fmt: skip


@pytest.mark.parametrize("config, words", [
    ({"model_type": "llama", "architectures": ["LlamaForCausalLM"]}, "names the model type llama"),
    ({"model_type": "qwen3", "auto_map": {"AutoModelForCausalLM": f"{MADE_UP}.Model"}}, "code of its own (auto_map)"),
    (None, "its text_encoder folder has no config.json"),
])  # fmt: skip
def test_a_text_encoder_naming_another_model_or_its_own_code_is_refused(tmp_path, config, words) -> None:
    models = tmp_path / "models"
    system = _system(models)
    target = system / "text_encoder" / "config.json"
    if config is None:
        target.unlink()
    else:
        target.write_text(json.dumps(config), encoding="utf-8")
    found = detect.scan_installed(models)
    assert found.models == () and words in found.rejected[0].reason


def test_the_official_index_and_a_transformers_5_save_load_as_before(tmp_path) -> None:
    """The official files name Qwen2TokenizerFast; transformers 5 saves the same class as Qwen2Tokenizer. An optional
    part written as ``[null, null]`` names no code."""
    for n, index in enumerate((fakes.FLUX_INDEX, _with(tokenizer=["transformers", "Qwen2Tokenizer"]),
                               _with(feature_extractor=[None, None]))):  # fmt: skip
        models = tmp_path / f"m{n}"
        _system(models)
        _override_index(models, index)
        found = detect.scan_installed(models)
        assert [m.id for m in found.models] == [KLEIN] and found.rejected == ()


def _made_up_module(tmp_path: Path, monkeypatch) -> Path:  # noqa: ANN001
    """A module on the path that writes a mark when imported; returns the mark's path."""
    site = tmp_path / "site"
    site.mkdir()
    mark = tmp_path / "imported.txt"
    (site / f"{MADE_UP}.py").write_text(
        f"from pathlib import Path\nPath({str(mark)!r}).write_text('x', encoding='utf-8')\n"
        "class Decoder:\n    @classmethod\n    def from_pretrained(cls, *a, **k):\n        return 'built'\n",
        encoding="utf-8")  # fmt: skip
    monkeypatch.syspath_prepend(str(site))
    monkeypatch.delitem(sys.modules, MADE_UP, raising=False)
    return mark


def _job_model(models: Path) -> dict:
    """The job's model as the app writes it: the override's model_index.json, every part from the system copy."""
    system = layout.image_root(layout.system_root(models)) / KLEIN
    override = layout.image_root(layout.overrides_root(models)) / KLEIN
    parts = [["model_index.json", str(override / "model_index.json"), "override"],
             *([p, str(system / p), "system"] for p in ("scheduler", "text_encoder", "tokenizer", "transformer", "vae"))]
    return {"id": KLEIN, "family": "flux2-klein", "layout": "diffusers", "path": str(override),
            "components": str(override), "parts": parts}  # fmt: skip


def test_the_driver_imports_no_module_a_model_folder_names(tmp_path, monkeypatch) -> None:
    """A folder changed after its detection: the driver checks it again before it imports anything."""
    from i_am_the_director_now.imagegen import driver

    mark = _made_up_module(tmp_path, monkeypatch)
    models = tmp_path / "models"
    _system(models)
    _override_index(models, {"vae": [MADE_UP, "Decoder"]} | {k: v for k, v in fakes.FLUX_INDEX.items() if k != "vae"})
    model = _job_model(models)
    monkeypatch.setitem(sys.modules, "diffusers", None)  # nothing of diffusers may be imported before the check
    with pytest.raises(detect.ImageModelRejected, match=f"names {MADE_UP}.Decoder for the vae"):
        driver.elsewhere(model, {}, None, "cpu")
    with pytest.raises(detect.ImageModelRejected, match=f"names {MADE_UP}.Decoder for the vae"):
        driver.check_model_code(model)
    assert MADE_UP not in sys.modules and not mark.exists()


def test_the_driver_loads_an_overlay_part_with_the_class_the_app_uses(tmp_path, monkeypatch, real_matplotlib) -> None:
    from i_am_the_director_now.imagegen import driver

    built: list = []

    def fake(name: str) -> type:
        return type(name, (), {"from_pretrained": classmethod(lambda cls, where, **kw: built.append((name, where))
                                                               or name)})  # fmt: skip

    classes = {spec: fake(spec[1]) for _, specs in detect.FAMILIES["flux2-klein"].components for spec in specs}
    monkeypatch.setattr(driver, "component_classes", lambda: classes)
    models = tmp_path / "models"
    system = _system(models)
    _override_index(models, _with(tokenizer=["transformers", "Qwen2Tokenizer"]))
    out = driver.elsewhere(_job_model(models), {"transformer": "t", "text_encoder": "e"}, None, "cpu")
    assert out == {"scheduler": "FlowMatchEulerDiscreteScheduler", "tokenizer": "Qwen2Tokenizer",
                   "vae": "AutoencoderKLFlux2"}  # fmt: skip
    assert sorted(built) == [("AutoencoderKLFlux2", str(system / "vae")),
                             ("FlowMatchEulerDiscreteScheduler", str(system / "scheduler")),
                             ("Qwen2Tokenizer", str(system / "tokenizer"))]  # fmt: skip


def test_the_driver_s_fixed_classes_are_the_family_s(real_matplotlib) -> None:
    """``component_classes`` imports exactly the classes the detection lets a folder name."""
    from i_am_the_director_now.imagegen import driver

    classes = driver.component_classes()
    allowed = {spec for _, specs in detect.FAMILIES["flux2-klein"].components for spec in specs}
    assert set(classes) == allowed
    assert all(cls.__name__ in (name, name.removesuffix("Fast")) for (_, name), cls in classes.items())


def test_the_pipeline_is_not_built_from_a_folder_that_names_other_code(tmp_path, monkeypatch) -> None:
    """``Flux2Klein`` (render and serve) refuses before it imports torch's or diffusers' model code or loads a part,
    also when the text encoder's config names another model."""
    from i_am_the_director_now.imagegen import driver

    models = tmp_path / "models"
    system = _system(models)
    _override_index(models, fakes.FLUX_INDEX)
    (system / "text_encoder" / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
    monkeypatch.setitem(sys.modules, "diffusers", None)
    monkeypatch.setattr(driver, "klein_transformer", lambda *a, **k: pytest.fail("a part was loaded"))
    events = type("E", (), {"emit": lambda self, *a, **k: None})()
    with pytest.raises(detect.ImageModelRejected, match="names the model type llama"):
        driver.Flux2Klein({"model": _job_model(models), "loras": []}, events)


def test_a_render_whose_model_names_other_code_fails_with_the_reason(tmp_path, monkeypatch) -> None:
    from i_am_the_director_now.imagegen import driver, jobs
    from i_am_the_director_now.training.driver import Events

    models = tmp_path / "models"
    _system(models)
    _override_index(models, TAMPERED["a module of its own"])
    monkeypatch.setitem(sys.modules, "diffusers", None)
    monkeypatch.setattr(driver, "memory", lambda: {})
    monkeypatch.setattr(driver.vram_cap, "read_card", lambda cap: driver.device_memory.Card(29.8, 31.84))
    monkeypatch.setattr(driver, "limit_vram", lambda card: 27.0)
    job = tmp_path / "job.json"
    job.write_text(json.dumps({"family": "flux2-klein", "model": _job_model(models), "views": [], "loras": []}),
                   encoding="utf-8")  # fmt: skip
    events = tmp_path / "events.jsonl"
    with pytest.raises(detect.ImageModelRejected):
        driver.render(job, Events(events))
    last = json.loads(events.read_text(encoding="utf-8").splitlines()[-1])
    assert last["event"] == "refused" and f"names {MADE_UP}.Decoder for the vae" in last["reason"]
    # The job runner's existing path: a refused event is the job's failure, in these words.
    assert jobs.JobFailed(last["reason"]).user_words == last["reason"]


def test_the_resident_driver_answers_refused_and_the_edit_says_why(tmp_path, monkeypatch) -> None:
    import torch

    from i_am_the_director_now.imagegen import driver

    models = tmp_path / "models"
    _system(models)
    _override_index(models, TAMPERED["a module of its own"])
    monkeypatch.setattr(driver, "memory", lambda: {})
    monkeypatch.setattr(driver.vram_cap, "read_card", lambda cap: driver.device_memory.Card(30.0, 32.0))
    monkeypatch.setattr(driver, "limit_vram", lambda card: 28.0)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setitem(sys.modules, "diffusers", None)
    path = tmp_path / "j" / "job.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"family": "flux2-klein", "model": _job_model(models), "loras": [], "views": [],
                                "fit": {}}), encoding="utf-8")  # fmt: skip
    out = io.StringIO()
    assert driver.serve(iter([str(path)]), out) == 1
    result = json.loads(out.getvalue().splitlines()[0][len(driver.RESULT_MARK):])
    assert result["ok"] is False and f"names {MADE_UP}.Decoder for the vae" in result["refused"]
    (tmp_path / "rig").mkdir()
    rig = KleinRig(tmp_path / "rig")
    rig.results.put(result)
    with pytest.raises(still.StillStopped) as stopped:
        rig.maker.make(rig.job(), keep_resident=True)
    assert stopped.value.user_words == f"the image model was not loaded: {result['refused']}"
