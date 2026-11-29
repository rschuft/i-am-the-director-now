"""Post-S13 W43: a pick, a switch or a strength whose parts are valid Windows names saves and reads back.

The Owner could not switch a video LoRA off: Settings > Models said "String should have at most 80 characters". W39
remembers a LoRA switch per transformer file, ``lora-with:<video model>:<transformer file>:<LoRA>``, and with real file
names that key was longer than the request body allowed (80); a key over 240 or a choice over 200 characters was also
dropped silently by the stored picks. Every size now follows from what a key is made of (``models.picks.MAX_KEY``: a
prefix and three Windows names of up to 255 characters; ``MAX_NAME``: one name), on every path from the request to the
stored picks and the GPU worker's copy.

Checked at the limit and one character over it (the pure picks, the request bodies, the API), and end to end with
synthetic long names: a 255-character video model folder and transformer file and a LoRA named as long as a LoRA slot
allows (``models.lora``: 64), switched off and given a strength through the API, read back after an app restart.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from i_am_the_director_now.models import lora as model_lora
from i_am_the_director_now.models import overrides as ov
from i_am_the_director_now.models import picks as model_picks
from i_am_the_director_now.models.resolver import select_bundle
from i_am_the_director_now.server.bodies import LoraStrengthBody, ModelPickBody

from . import test_model_overrides as tmo
from .test_api import BASE
from .test_lora_slot import CONNECTOR_CONFIG, GOOD, TRANSFORMER
from .test_lora_strength import StrengthRig

LTX = "ltx-2.5"
PLAIN = 'base_model = "LTX-2.5 distilled"\n'  # a plain video LoRA (W23)
WINDOWS_NAME = 255  # NTFS: a file or folder name of at most 255 UTF-16 units
MODEL = ("a-video-model-folder-named-at-the-windows-limit-" * 6)[:WINDOWS_NAME]
FILE = ("a-merged-transformer-file-named-at-the-windows-limit-" * 5)[:WINDOWS_NAME - 12] + ".safetensors"
LORA = ("a style LoRA named as long as a LoRA slot allows " * 2)[:64]


def test_the_sizes_are_three_windows_names_and_one() -> None:
    assert model_picks.MAX_NAME == WINDOWS_NAME and len(MODEL) == len(FILE) == WINDOWS_NAME
    widest = model_picks.file_switch_key("m" * WINDOWS_NAME, "f" * WINDOWS_NAME, "l" * WINDOWS_NAME)
    assert len(widest) == model_picks.MAX_KEY == 777
    name = "n" * WINDOWS_NAME
    for key in (model_picks.lora_switch_key(name, name), model_picks.lora_use_key(name, name, "generate"),
                model_picks.strength_key(name, name), model_picks.actor_lora_strength_key(name, name),
                model_picks.actor_strength_key(name), f"{model_picks.IMAGE_LORA_PREFIX}{name}:{name}"):  # fmt: skip
        assert len(key) <= model_picks.MAX_KEY, key[:40]


def test_the_stored_picks_keep_a_key_and_a_choice_at_the_limit_and_drop_one_character_more() -> None:
    key = model_picks.file_switch_key("m" * WINDOWS_NAME, "f" * WINDOWS_NAME, "l" * WINDOWS_NAME)
    name = "c" * model_picks.MAX_NAME
    kept = {key: "off", "transformer": name}
    assert model_picks.normalized(kept) == kept
    assert model_picks.normalized({key + "x": "off", "transformer": name + "x"}) == {}
    # The GPU worker selects with the same picks (canonical JSON in its environment), refusing none of them.
    assert model_picks.from_env({model_picks.PICKS_ENV: model_picks.to_env(kept)}) == kept
    # The real switch of the long names below is well within the limit.
    assert len(model_picks.file_switch_key(MODEL, FILE, LORA)) == 586


def test_the_request_bodies_take_the_stored_sizes() -> None:
    key, name = "k" * model_picks.MAX_KEY, "c" * model_picks.MAX_NAME
    assert ModelPickBody(key=key, choice=name).key == key
    assert LoraStrengthBody(key=key, value=0.5).key == key
    for body in ({"key": key + "k", "choice": "off"}, {"key": "transformer", "choice": name + "c"}):
        with pytest.raises(ValidationError):
            ModelPickBody(**body)
    with pytest.raises(ValidationError):
        LoraStrengthBody(key=key + "k", value=0.5)


@pytest.fixture
def long_names(tmp_path, monkeypatch):  # noqa: ANN001, ANN201
    """A clone with a second video model whose folder and transformer file are named at the Windows limit, and a plain
    video LoRA of that model named as long as a LoRA slot allows."""
    monkeypatch.setitem(tmo.STRUCTURES, "transformer", TRANSFORMER)
    monkeypatch.delenv(model_lora.LORA_DIR_ENV, raising=False)
    monkeypatch.delenv(ov.DISABLE_ENV, raising=False)
    monkeypatch.delenv(model_picks.PICKS_ENV, raising=False)
    write = tmo.write_safetensors
    with monkeypatch.context() as m:
        m.setattr(tmo, "write_safetensors", lambda path, tensors, fill=0, metadata=None: write(
            path, tensors, fill, metadata or CONNECTOR_CONFIG))  # fmt: skip
        site = tmo.Site(tmp_path / "clone")
    model = site.slot(f"video/{MODEL}")
    write(model / "transformer" / FILE, TRANSFORMER, 3, CONNECTOR_CONFIG)
    (model / "video-model.toml").write_text(f'base = "{LTX}"\n', encoding="utf-8")
    write(model / "lora" / LORA / "lora.safetensors", GOOD, 0, CONNECTOR_CONFIG)
    (model / "lora" / LORA / "manifest.toml").write_text(PLAIN, encoding="utf-8")
    return site


def _loras(view: dict) -> list[dict]:
    return next(g for g in view["groups"] if g["id"] == "video")["video"]["loras"]


def test_a_key_or_choice_at_the_limit_reaches_the_app_and_one_character_more_is_refused(long_names, tmp_path) -> None:  # noqa: ANN001
    rig = StrengthRig(tmp_path / "rig", long_names)
    with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE) as c:
        assert c.get("/").status_code == 200
        key = model_picks.FILE_SWITCH_PREFIX + "k" * (model_picks.MAX_KEY - len(model_picks.FILE_SWITCH_PREFIX))
        r = c.put("/api/settings/model-pick", json={"key": key, "choice": "off"})
        assert r.status_code == 409 and "there is no LoRA" in r.json()["detail"]  # accepted in size: no such LoRA
        r = c.put("/api/settings/model-pick", json={"key": key + "k", "choice": "off"})
        assert r.status_code == 422 and "at most 777 characters" in r.json()["detail"][0]["msg"]
        r = c.put("/api/settings/model-pick", json={"key": "transformer", "choice": "c" * model_picks.MAX_NAME})
        assert r.status_code == 409 and "is not one of the candidates" in r.json()["detail"]
        r = c.put("/api/settings/model-pick", json={"key": "transformer", "choice": "c" * (model_picks.MAX_NAME + 1)})
        assert r.status_code == 422
        strength = model_picks.STRENGTH_PREFIX + "s" * (model_picks.MAX_KEY - len(model_picks.STRENGTH_PREFIX))
        r = c.put("/api/settings/lora-strength", json={"key": strength, "value": 0.5})
        assert r.status_code == 409 and "there is no image LoRA" in r.json()["detail"]
        r = c.put("/api/settings/lora-strength", json={"key": strength + "s", "value": 0.5})
        assert r.status_code == 422
        assert rig.runtime.models_context.picks() == {}


def test_long_names_are_picked_switched_off_and_given_a_strength_and_read_back_after_a_restart(long_names, tmp_path) -> None:  # noqa: ANN001, E501
    rig = StrengthRig(tmp_path / "rig", long_names)
    switch = model_picks.file_switch_key(MODEL, FILE, LORA)
    strength = model_picks.strength_key(LTX, LORA)
    with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE) as c:
        assert c.get("/").status_code == 200
        for key, choice in ((model_picks.VIDEO_MODEL, MODEL), ("transformer", FILE)):
            r = c.put("/api/settings/model-pick", json={"key": key, "choice": choice})
            assert r.status_code == 200, r.text
        lora = next(lo for lo in _loras(r.json()["models"]) if lo["name"] == LORA)
        assert lora["on"] and lora["switch"]["key"] == switch
        r = c.put("/api/settings/model-pick", json={"key": switch, "choice": "off"})
        assert r.status_code == 200, r.text
        assert [lo["on"] for lo in _loras(r.json()["models"]) if lo["name"] == LORA] == [False]
        r = c.put("/api/settings/lora-strength", json={"key": strength, "value": 0.35})
        assert r.status_code == 200, r.text
    stored = {model_picks.VIDEO_MODEL: MODEL, "transformer": FILE, switch: "off", strength: "0.35"}

    # A new launch reads the picks back from the database: the same choices, the LoRA still off, its strength kept.
    with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE) as c:
        assert c.get("/").status_code == 200
        assert rig.runtime.models_context.picks() == stored
        view = c.get("/api/settings/models").json()["models"]
        lora = next(lo for lo in _loras(view) if lo["name"] == LORA)
        assert not lora["on"] and lora["switch"]["key"] == switch
    launch = rig.selections[-1]
    assert launch.picks[switch] == "off"
    bundle = select_bundle(long_names.settings, "ltx", picks=launch.picks)
    assert bundle.model == MODEL and LORA not in [x.id for x in bundle.loras]
    # The GPU worker, handed the same picks, selects the same bundle.
    worker = select_bundle(long_names.settings, "ltx", picks=model_picks.from_env(
        {model_picks.PICKS_ENV: model_picks.to_env(launch.picks)}))  # fmt: skip
    assert worker.bundle_id == bundle.bundle_id
    # Switched on again, the LoRA loads at its stored strength.
    on = select_bundle(long_names.settings, "ltx", picks={**launch.picks, switch: "on"})
    assert [(x.id, x.strength) for x in on.loras] == [(LORA, 0.35)]
