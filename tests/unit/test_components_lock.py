"""components.lock.toml stays consistent with pyproject.toml and uv.lock."""

import re
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load(name: str) -> dict:
    return tomllib.loads((REPO_ROOT / name).read_text(encoding="utf-8"))


COMPONENTS = _load("components.lock.toml")
PYPROJECT = _load("pyproject.toml")
UV_LOCK = _load("uv.lock")
SHA256 = re.compile(r"^[0-9a-f]{64}$")


def _locked(name: str) -> dict:
    (pkg,) = [p for p in UV_LOCK["package"] if p["name"] == name]
    return pkg


def test_direct_pins_match_components() -> None:
    deps = set(PYPROJECT["project"]["dependencies"])
    stack = COMPONENTS["python_stack"]
    for name in ("torch", "torchvision", "transformers"):
        assert f"{name}=={stack[name]}" in deps
        assert _locked(name)["version"] == stack[name]
    for spec in COMPONENTS["ltx"]["packages"]:
        assert spec in deps


def test_torch_packages_come_from_cu132_indexes() -> None:
    stack = COMPONENTS["python_stack"]
    assert _locked("torch")["source"]["registry"].rstrip("/") == stack["torch_index"]
    assert _locked("torchvision")["source"]["registry"].rstrip("/") == stack["torch_index"]
    torchaudio = _locked("torchaudio")
    assert torchaudio["version"] == stack["torchaudio"]
    assert torchaudio["source"]["registry"] == stack["torchaudio_index"]
    assert [w["hash"] for w in torchaudio["wheels"]] == [f"sha256:{stack['torchaudio_wheel_sha256']}"]


def test_ltx_sources_pinned_to_exact_commit() -> None:
    ltx = COMPONENTS["ltx"]
    sources = PYPROJECT["tool"]["uv"]["sources"]
    for name in ("ltx-core", "ltx-pipelines"):
        assert sources[name]["git"] == ltx["repository"]
        assert sources[name]["rev"] == ltx["commit"]
        assert _locked(name)["source"]["git"].endswith(f"#{ltx['commit']}")


def test_excluded_packages_absent_from_lock() -> None:
    locked = {p["name"] for p in UV_LOCK["package"]}
    assert not locked & set(COMPONENTS["ltx"]["excluded"])


def test_binary_pins_are_sha256() -> None:
    for value in (
        COMPONENTS["uv"]["archive_sha256"],
        COMPONENTS["uv"]["exe_sha256"],
        COMPONENTS["llama_cpp"]["archive_sha256"],
        COMPONENTS["ffmpeg"]["ffmpeg_sha256"],
        COMPONENTS["ffmpeg"]["ffprobe_sha256"],
    ):
        assert SHA256.match(value)


def test_recipe_is_the_fp8_distilled_baseline() -> None:
    recipe = COMPONENTS["recipe"]
    assert recipe["id"] == "distilled-2.5-two-stage"
    assert recipe["quantization"] == "fp8-cast-from-bf16"
    assert recipe["video_vae"] == "conv"
    assert (recipe["width"], recipe["height"], recipe["fps"]) == (768, 448, 24)
    assert (recipe["action_frames"], recipe["continuation_render_frames"], recipe["opening_render_frames"]) == (288, 313, 289)
    assert (recipe["stage1_width"], recipe["stage1_height"]) == (384, 224)


def test_application_version_is_one_value_everywhere() -> None:
    from i_am_the_director_now import __version__

    assert PYPROJECT["project"]["version"] == __version__ == _locked("i-am-the-director-now")["version"]
    assert re.fullmatch(r"\d+\.\d+\.\d+", __version__)
