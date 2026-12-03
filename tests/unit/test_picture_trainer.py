"""W87: the picture LoRA's trainer (``training/picture_driver.py``, ``training/picture_recipe.py``), with fakes.

The real trainer is diffusers' pinned DreamBooth script; here a made-up script with the same names (``parse_args``,
``main``, ``Flux2Transformer2DModel``, ``Qwen3ForCausalLM``, ``Accelerator``, ``datasets.load_dataset``) stands in for
it, and the app's loaders are fakes. Nothing loads a model or touches the GPU.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from i_am_the_director_now.models import layout
from i_am_the_director_now.training import environment, export, picture_driver, picture_recipe
from i_am_the_director_now.training.driver import Events, HandoffRefused

_spec = importlib.util.spec_from_file_location("imagegen_fakes", Path(__file__).with_name("imagegen_fakes.py"))
fakes = importlib.util.module_from_spec(_spec)
sys.modules["imagegen_fakes"] = fakes
_spec.loader.exec_module(fakes)

REPO = Path(__file__).resolve().parents[2]
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
FLAGS = {"--gradient_checkpointing", "--cache_latents", "--use_aspect_ratio_buckets", "--push_to_hub"}

# A made-up trainer script with the real one's names. Its own loaders fail the test if they ever run.
FAKE_SCRIPT = r'''
import json
import types
from pathlib import Path

RAN = []


class Flux2Transformer2DModel:
    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        raise AssertionError("the script's own transformer loader ran")


class Qwen3ForCausalLM:
    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        raise AssertionError("the script's own text-encoder loader ran")


class Accelerator:
    def __init__(self, log_with=None, **kwargs):
        self.log_with = log_with

    def init_trackers(self, name, config=None):
        return None

    def log(self, values, step=None, log_kwargs={}):
        return None


def parse_args(input_args=None):
    values, words = {}, list(input_args)
    while words:
        word = words.pop(0)
        if word in FLAGS:
            values[word[2:]] = True
        else:
            values[word[2:]] = words.pop(0)
    values["max_train_steps"] = int(values["max_train_steps"])
    return types.SimpleNamespace(**{"report_to": "tensorboard", **values})


def main(args):
    RAN.append("main")
    from datasets import load_dataset

    data = load_dataset(args.dataset_name)
    transformer = Flux2Transformer2DModel.from_pretrained(args.pretrained_model_name_or_path, subfolder="transformer")
    text_encoder = Qwen3ForCausalLM.from_pretrained(args.pretrained_model_name_or_path, subfolder="text_encoder")
    accelerator = Accelerator(log_with=args.report_to)
    accelerator.init_trackers("dreambooth")
    for step in range(1, args.max_train_steps + 1):
        accelerator.log({"loss": 1.0 / step, "lr": 1e-4}, step=step)
        accelerator.log({"loss": 9.0, "lr": 1e-4}, step=step)  # the same step again: reported once
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "pytorch_lora_weights.safetensors").write_bytes(b"made up")
    seen = {"captions": data["train"]["text"], "images": len(data["train"]["image"]), "transformer": transformer,
            "text_encoder": text_encoder, "tracker": accelerator.log_with}
    (out / "seen.json").write_text(json.dumps(seen), encoding="utf-8")
'''.replace("FLAGS", repr(FLAGS))


def _picture(path: Path, colour: tuple[int, int, int]) -> str:
    from PIL import Image

    Image.new("RGB", (1344, 784), colour).save(path)
    return str(path)


class Rig:
    """A job's folder with the fake script (pinned by a made-up lock), a model folder and the fake loaders."""

    def __init__(self, root: Path, monkeypatch) -> None:
        self.root = root
        self.script = root / "tools" / "train_fake.py"
        self.script.parent.mkdir(parents=True)
        self.script.write_text(FAKE_SCRIPT, encoding="utf-8")
        self.sha = hashlib.sha256(self.script.read_bytes()).hexdigest()
        self.lock = root / "components.lock.toml"
        self.lock.write_text("[picture_trainer]\n"
                             'repository = "https://github.com/made-up/trainer.git"\n'
                             f'commit = "{"c" * 40}"\npath = "examples/train_fake.py"\nbytes = 1\n'
                             f'sha256 = "{self.sha}"\ninstall_dir = ".local/tools/picture-trainer"\n',
                             encoding="utf-8")  # fmt: skip
        self.model = root / "models" / "downloaded" / "image" / "flux2-klein-4b"
        self.base = layout.image_training_dir(root / "models") / "transformer"
        self.loads: list[tuple[str, Path]] = []
        self.checked: list[Path] = []
        monkeypatch.setattr(picture_driver, "components_lock", lambda: self.lock)
        monkeypatch.setattr(picture_driver, "check_model", self.checked.append)
        from i_am_the_director_now.imagegen import driver as image_driver

        monkeypatch.setattr(image_driver, "klein_transformer", lambda folder, events, device: self._load("transformer", folder))
        monkeypatch.setattr(image_driver, "klein_text_encoder",
                            lambda folder, events, device: self._load("text_encoder", folder))  # fmt: skip
        monkeypatch.delitem(sys.modules, picture_driver.SCRIPT_MODULE, raising=False)
        monkeypatch.delitem(sys.modules, "datasets", raising=False)
        pictures = root / "pictures"
        pictures.mkdir()
        self.items = [(_picture(pictures / f"p{i}.png", (40 * i, 90, 120)), f"a made-up person, view {i}")
                      for i in range(3)]  # fmt: skip
        self.events_file = root / "events.jsonl"
        self.needs: list[dict] = []

    def _load(self, part: str, folder: Path) -> str:
        self.loads.append((part, Path(folder)))
        return f"app's {part}"

    def config(self, *extra: str, steps: int = 3) -> Path:
        path = picture_recipe.write_job(self.root / "job", script=self.script, model=self.model,
                                        base_transformer=self.base, items=self.items, trigger="zq7actor",
                                        steps=steps)  # fmt: skip
        data = json.loads(path.read_text(encoding="utf-8"))
        data["args"] += list(extra)
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    def train(self, config: Path, needs=None) -> Path:
        def fine(phase, events, **kwargs):
            self.needs.append({"phase": phase, **kwargs})

        return picture_driver.train(config, Events(self.events_file), needs=needs or fine)

    def events(self) -> list[dict]:
        if not self.events_file.is_file():
            return []
        return [json.loads(line) for line in self.events_file.read_text(encoding="utf-8").splitlines()]

    def ran(self) -> bool:
        module = sys.modules.get(picture_driver.SCRIPT_MODULE)
        return module is not None and bool(getattr(module, "RAN", None))


@pytest.fixture
def rig(tmp_path, monkeypatch) -> Rig:
    return Rig(tmp_path, monkeypatch)


def test_the_two_large_loads_go_through_the_apps_loaders_and_never_the_scripts_own(rig) -> None:
    weights = rig.train(rig.config())
    seen = json.loads((weights.parent / "seen.json").read_text(encoding="utf-8"))
    assert (seen["transformer"], seen["text_encoder"]) == ("app's transformer", "app's text_encoder")
    assert rig.loads == [("transformer", rig.base), ("text_encoder", rig.model / "text_encoder")]
    assert rig.checked == [rig.model]  # the installed model's code is checked before it loads


def test_each_picture_reaches_the_script_with_its_own_caption_after_the_trigger(rig) -> None:
    weights = rig.train(rig.config())
    seen = json.loads((weights.parent / "seen.json").read_text(encoding="utf-8"))
    assert seen["images"] == 3
    assert seen["captions"] == [f"zq7actor a made-up person, view {i}" for i in range(3)]


def test_each_step_is_reported_once_with_its_loss_and_time_and_no_tracker_runs(rig) -> None:
    weights = rig.train(rig.config(steps=4))
    events = rig.events()
    train = [e for e in events if e["event"] == "phase" and e.get("phase") == "train"]
    steps = [e for e in events if e["event"] == "step"]
    assert len(train) == 1 and train[0]["total"] == 4
    assert [(e["step"], e["total"], e["loss"]) for e in steps] == [(s, 4, 1.0 / s) for s in range(1, 5)]
    assert all(e["step_s"] >= 0 for e in steps)
    (done,) = [e for e in events if e["event"] == "done"]
    assert done["checkpoint"] == str(weights) and done["step"] == 4
    assert json.loads((weights.parent / "seen.json").read_text(encoding="utf-8"))["tracker"] is None


def test_the_handoff_check_runs_first_with_the_picture_needs_and_a_refusal_loads_nothing(rig) -> None:
    def short(phase, events, **kwargs):
        rig.needs.append(kwargs)
        raise HandoffRefused("the GPU has 3.0 GiB free")

    with pytest.raises(HandoffRefused):
        rig.train(rig.config(), needs=short)
    assert rig.needs == [{"need_vram_gib": picture_recipe.HANDOFF_VRAM_FREE_GIB,
                          "need_host_gib": picture_recipe.HANDOFF_HOST_FREE_GIB,
                          "need_commit_gib": picture_recipe.HANDOFF_COMMIT_FREE_GIB}]  # fmt: skip
    assert picture_driver.SCRIPT_MODULE not in sys.modules and rig.loads == [] and rig.checked == []


def test_a_script_whose_bytes_are_not_the_pinned_ones_is_refused_before_any_of_it_runs(rig) -> None:
    marker = rig.root / "ran.txt"
    rig.script.write_text(f"open({str(marker)!r}, 'w').close()\n" + FAKE_SCRIPT, encoding="utf-8")
    with pytest.raises(picture_driver.ScriptRefused, match="not the pinned"):
        rig.train(rig.config())
    assert not marker.exists() and picture_driver.SCRIPT_MODULE not in sys.modules and rig.loads == []


@pytest.mark.parametrize("extra", [("--push_to_hub",), ("--hub_model_id", "someone/x"), ("--hub_token", "made-up"),
                                   ("--validation_prompt", "zq7actor"), ("--report_to", "wandb")],
                         ids=lambda extra: extra[0])  # fmt: skip
def test_arguments_that_reach_the_hub_or_validate_are_refused_before_the_script_runs(rig, extra) -> None:
    with pytest.raises(picture_driver.ScriptRefused, match="never runs"):
        rig.train(rig.config(*extra))
    assert not rig.ran() and rig.loads == []


def test_the_recipes_arguments_never_name_the_hub_or_validation() -> None:
    args = picture_recipe.script_args(model=Path("m"), pictures=Path("p.json"), output_dir=Path("o"), trigger="zq7")
    named = {a for a in args if a.startswith("--")}
    assert not named & {*picture_recipe.HUB_ARGUMENTS, *picture_recipe.VALIDATION_ARGUMENTS, "--report_to"}
    assert args[args.index("--max_train_steps") + 1] == "1000" and args[args.index("--rank") + 1] == "32"


def test_the_trainer_never_hides_diffusers(rig, monkeypatch) -> None:
    """The video driver hides diffusers from its trainer (``isolate_app_packages``); the picture trainer runs on it."""
    monkeypatch.delitem(sys.modules, "diffusers", raising=False)  # as in a fresh trainer process
    rig.train(rig.config())
    assert sys.modules.get("diffusers", "not imported") is not None


def test_the_hub_library_is_offline_in_the_trainers_process(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv(picture_driver.OFFLINE_VARIABLE, raising=False)
    monkeypatch.setattr(picture_driver, "train", lambda config, events: None)
    assert picture_driver.main(["train", str(tmp_path / "c.json"), str(tmp_path / "e.jsonl")]) == 0
    import os

    assert os.environ[picture_driver.OFFLINE_VARIABLE] == "1"


PROBE_CHILD = r'''
import sys
from pathlib import Path
from i_am_the_director_now.training import picture_driver
picture_driver.components_lock = lambda: Path(sys.argv[1])
print(picture_driver.PROBE_MARK + __import__("json").dumps(picture_driver.probe(Path(sys.argv[2])), sort_keys=True))
'''
ORDER_SCRIPT = r'''
import sys
import diffusers  # noqa: F401
print("LTX_CORE_BEFORE_SCRIPT", any(name.startswith("ltx_core") for name in sys.modules))
'''


def test_the_probe_imports_the_script_before_the_apps_loaders_in_its_own_process(tmp_path) -> None:
    script = tmp_path / "order.py"
    script.write_text(ORDER_SCRIPT, encoding="utf-8")
    lock = tmp_path / "components.lock.toml"
    lock.write_text(f'[picture_trainer]\nrepository = "https://github.com/x/y.git"\ncommit = "{"c" * 40}"\n'
                    f'path = "order.py"\nbytes = 1\nsha256 = "{hashlib.sha256(script.read_bytes()).hexdigest()}"\n'
                    'install_dir = ".local/tools/picture-trainer"\n', encoding="utf-8")  # fmt: skip
    done = subprocess.run([sys.executable, "-I", "-c", PROBE_CHILD, str(lock), str(script)], capture_output=True,
                          text=True, timeout=600, check=False, creationflags=NO_WINDOW)  # fmt: skip
    assert done.returncode == 0, done.stderr[-2000:]
    assert "LTX_CORE_BEFORE_SCRIPT False" in done.stdout
    line = next(x for x in done.stdout.splitlines() if x.startswith(picture_driver.PROBE_MARK))
    versions = json.loads(line[len(picture_driver.PROBE_MARK):])
    assert versions["diffusers"] and versions["script"] == hashlib.sha256(script.read_bytes()).hexdigest()


def test_the_picture_probe_runs_the_driver_in_the_training_environment(tmp_path) -> None:
    from types import SimpleNamespace

    settings = SimpleNamespace(training_venv_dir=tmp_path / "venv", cache_dir=tmp_path / "cache")
    asked: list[list[str]] = []

    def check(args, env):
        asked.append(list(args))
        return 0, "noise\n" + picture_driver.PROBE_MARK + '{"diffusers": "0.43.0"}\n'

    assert environment.picture_probe(settings, tmp_path / "s.py", check=check) == {"diffusers": "0.43.0"}
    assert asked == [[str(environment.venv_python(tmp_path / "venv")), "-I", "-m",
                      "i_am_the_director_now.training.picture_driver", "probe", str(tmp_path / "s.py")]]  # fmt: skip

    def failing(args, env):
        return 1, "Traceback (most recent call last):\n  ...\nImportError: cannot import name 'Flux2KleinPipeline'\n"

    with pytest.raises(environment.TrainingEnvironmentError, match="Flux2KleinPipeline"):
        environment.picture_probe(settings, tmp_path / "s.py", check=failing)


STUB_CHILD = r'''
from i_am_the_director_now.training import driver
driver.stub_pillow_heif()
import pillow_heif
print("REGISTERED", pillow_heif.register_heif_opener())
'''


def test_pillow_heif_is_a_stand_in_that_registers_nothing() -> None:
    done = subprocess.run([sys.executable, "-I", "-c", STUB_CHILD], capture_output=True, text=True, timeout=120,
                          check=False, creationflags=NO_WINDOW)  # fmt: skip
    assert done.returncode == 0 and "REGISTERED None" in done.stdout, done.stderr[-1500:]


def test_the_export_is_a_klein_lora_with_the_actors_identity_and_the_transformers_size(tmp_path) -> None:
    from i_am_the_director_now.imagegen import detect

    lora = tmp_path / "pytorch_lora_weights.safetensors"
    tensors = {f"transformer.single_transformer_blocks.{i}.attn.to_out.lora_{p}.weight": ("BF16", shape)
               for i in range(2) for p, shape in (("A", (32, 64)), ("B", (64, 32)))}  # fmt: skip
    fakes.write_safetensors(lora, tensors, {"lora_adapter_metadata": json.dumps({"transformer.lora_alpha": 32})})
    meta = export.picture_metadata_for(trigger="zq7actor", actor_id="actor_0123456789abcdef", job_id="job-1", steps=1000,
                                       recipe=picture_recipe.recipe_summary(), trainer="made-up trainer",
                                       dataset={"pictures": 10}, base_model=picture_recipe.BASE_MODEL_LABEL,
                                       base_image_model=layout.PICTURE_TRAINING_BASE, family=detect.KLEIN_FAMILY,
                                       transformer=(5, 3072), actor_name="Made Up")  # fmt: skip
    trained = layout.image_trained_dir(tmp_path / "models")
    folder = export.install(trained, "actor_0123456789abcdef", "made-up-1a2b", lora, meta)
    file = folder / "made-up-1a2b.safetensors"
    found = detect.detect_single(folder, file, {})
    assert isinstance(found, detect.ImageLora) and (found.family, found.rank, found.alpha) == (detect.KLEIN_FAMILY, 32, 32)
    header = export.header_metadata(file)
    assert {k: header[k] for k in ("iatdn.kind", "iatdn.trigger", "iatdn.actor_id", "iatdn.family",
                                   "iatdn.base_image_model", "iatdn.transformer_blocks",
                                   "iatdn.transformer_width")} == {
        "iatdn.kind": "identity", "iatdn.trigger": "zq7actor", "iatdn.actor_id": "actor_0123456789abcdef",
        "iatdn.family": "flux2-klein", "iatdn.base_image_model": "flux2-klein-4b", "iatdn.transformer_blocks": "5",
        "iatdn.transformer_width": "3072"}  # fmt: skip
    assert export.lora_actor_id(folder) == "actor_0123456789abcdef"


def test_the_trainer_script_and_the_base_transformer_are_pinned() -> None:
    from i_am_the_director_now.models.manifest import (
        BUNDLE_SPECS, FLUX2_KLEIN_BASE_TRANSFORMER, TRAINING_SPECS, VERIFIED, ModelLock,
    )  # fmt: skip

    pin = picture_recipe.script_pin(REPO / "components.lock.toml")
    assert (pin.commit, pin.sha256, pin.bytes) == ("423ab90580b2847998591669b8326f47b6d14d8b",
                                                   "abb165f73fe31190370759a799836af6c7eb779640af3033c7a3c568eb684d56",
                                                   87383)  # fmt: skip
    assert pin.url.startswith("https://raw.githubusercontent.com/huggingface/diffusers/423ab90580b2")
    assert picture_recipe.script_file(Path("C"), pin) == Path(r"C\.local\tools\picture-trainer") / pin.commit / pin.file_name
    spec = BUNDLE_SPECS["flux2-klein-4b-base-transformer"]
    assert spec is FLUX2_KLEIN_BASE_TRANSFORMER and spec in TRAINING_SPECS and spec.on_request and not spec.gated
    locked = ModelLock.load(REPO / "models.lock.json").bundles[spec.name]
    assert locked.revision == spec.revision and all(f.verification == VERIFIED for f in locked.files)
    assert {f.path: (f.bytes, f.sha256) for f in locked.files} == {
        "transformer/config.json": (531, "c8a88c1433f24e52c01f46766c9f519e76d91d1c00bfb43fe0db2e4ed3c84d70"),
        "transformer/diffusion_pytorch_model.safetensors": (
            7751109744, "e109674697ffa1a3983126e32512f5428a9442bd8df59f9c95566ee90a473bb6")}  # fmt: skip
    assert Path("M", "downloaded", *spec.directory.split("/")) == layout.image_training_dir(Path("M"))
