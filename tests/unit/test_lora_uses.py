"""Post-S13 L8: image LoRAs switched per use, and hold stills with LoRAs.

The Owner's decisions of 2026-11-25: "Might be good to pick use cases for lora in the settings, so we can toggle them on
or off as needed."; his LoRA of no known role "can go on every request unless performing outpaint"; "Maybe Fit
defaults to loras off but allows the user to toggle it on."

Uses: Generate, Fit, hold stills (``detect.USES``; W37 removed the reference sheets); switches
``lora-use:<model>:<name>:<use>``; the
old single switch ``lora-on:<model>:<name>`` stands for every use but Fit (post-S13 F2) without a per-use switch until
the first per-use switch replaces it. Every model file is a tiny synthetic file; no GPU.
"""

from __future__ import annotations

import importlib.util
import io
import json
import os
import sys
from pathlib import Path

import pytest

from i_am_the_director_now.imagegen import detect, recipe, start_jobs
from i_am_the_director_now.imagegen import still as stills
from i_am_the_director_now.models import picks

from .test_end_hold import KleinRig, _ok

_spec = importlib.util.spec_from_file_location("imagegen_fakes", Path(__file__).with_name("imagegen_fakes.py"))
fakes = importlib.util.module_from_spec(_spec)
sys.modules["imagegen_fakes"] = fakes
_spec.loader.exec_module(fakes)

KLEIN = "flux2-klein-4b"


def installed(tmp_path: Path, *, t2gloss: str = "override") -> detect.ImageModels:
    """The user's machine in small: the system's klein and his t2gloss LoRA in
    ``overrides\\image\\flux2-klein-4b\\lora\\`` (``t2gloss="system"``: in the system's klein instead)."""
    models = tmp_path / "models"
    fakes.image_slot(models / "downloaded", lora=False)
    tree = "overrides" if t2gloss == "override" else "downloaded"
    fakes.klein_lora(models / tree / "image" / KLEIN / "lora")
    return detect.scan_installed(models)


def lora(found: detect.ImageModels, lora_id: str) -> detect.ImageLora:
    return next(x for x in found.loras if x.id == lora_id)


# --- defaults per role, source and use -------------------------------------------------------------------------------

DEFAULTS = {  # (role, source) -> on for (generate, fit, stills)
    ("other", "override"): (True, False, True),
    ("other", "system"): (False, False, False),
}


@pytest.mark.parametrize("which, t2gloss", [("t2gloss", "override"), ("t2gloss", "system")])
def test_the_defaults_per_role_source_and_use(tmp_path, which, t2gloss) -> None:
    found = installed(tmp_path, t2gloss=t2gloss)
    x = lora(found, which)
    expected = DEFAULTS[(x.role, x.source)]
    for use, want in zip(detect.USES, expected, strict=True):
        assert detect.default_use(x, use)[0] is want and found.use_on({}, x, use) is want, (which, use)
    assert detect.USES == ("generate", "fit", "stills")


def test_each_use_takes_only_the_loras_on_for_it(tmp_path) -> None:
    found = installed(tmp_path)
    fit_klein, _, _ = start_jobs.choose_for(found, detect.FIT, {})
    assert fit_klein.model.id == KLEIN and fit_klein.applied == ()
    assert fit_klein.skipped == (("t2gloss", "off for Fit by default: Fit keeps the photo's look, so a LoRA that changes "
                                         "the look is off for Fit"),)  # fmt: skip
    generate, _, _ = start_jobs.choose_for(found, detect.GENERATE, {})
    assert [x.id for x in generate.applied] == ["t2gloss"] and generate.skipped == ()
    held, _ = stills.choose_for(found, {picks.IMAGE_MODEL: "my-other-klein"})  # the image-model pick is not the stills'
    assert held.model.id == KLEIN and [x.id for x in held.applied] == ["t2gloss"] and held.use == detect.STILLS


def test_a_per_use_switch_turns_one_use_on_or_off_and_leaves_the_others(tmp_path) -> None:
    found = installed(tmp_path)
    t2gloss = lora(found, "t2gloss")
    on_for_fit = {detect.use_key(t2gloss, detect.FIT): "on", picks.IMAGE_MODEL: KLEIN}
    assert detect.use_key(t2gloss, detect.FIT) == "lora-use:flux2-klein-4b:t2gloss:fit"
    fit, _, _ = start_jobs.choose_for(found, detect.FIT, on_for_fit)
    assert [x.id for x in fit.extra] == ["t2gloss"]
    off_for_stills = {detect.use_key(t2gloss, detect.STILLS): "off"}
    held, _ = stills.choose_for(found, off_for_stills)
    assert held.extra == () and held.skipped == (("t2gloss", "switched off for End pictures"),)
    assert [x.id for x in start_jobs.choose_for(found, detect.GENERATE, off_for_stills)[0].extra] == ["t2gloss"]
    with pytest.raises(ValueError):
        detect.use_key(t2gloss, "outpaint")


def test_the_old_single_switch_stands_for_every_use_but_fit_until_a_per_use_switch_is_set(tmp_path) -> None:
    found = installed(tmp_path)
    t2gloss = lora(found, "t2gloss")
    old = {detect.switch_key(t2gloss): "on"}  # the Owner switched it on before L8 (no data loss for the other uses)
    for use in (detect.GENERATE, detect.STILLS):
        assert found.use_on(old, t2gloss, use) is True and found.switched(old, t2gloss, use) == (True, "carried")
    # Post-S13 F2 (fix-forward of L8): never carried to Fit, which starts with look-changing LoRAs off (its default).
    assert detect.NOT_CARRIED == {detect.FIT}
    assert found.switched(old, t2gloss, detect.FIT) == (None, None) and found.use_on(old, t2gloss, detect.FIT) is False
    assert found.off_reason(old, t2gloss, detect.FIT).startswith("off for Fit by default")
    on_for_fit = {**old, detect.use_key(t2gloss, detect.FIT): "on"}  # only a Fit switch turns it on for Fit
    assert found.use_on(on_for_fit, t2gloss, detect.FIT) is True and found.switched(on_for_fit, t2gloss, detect.FIT) == (True, "set")
    mixed = {**old, detect.use_key(t2gloss, detect.STILLS): "off"}  # a per-use switch wins for its use
    assert found.use_on(mixed, t2gloss, detect.STILLS) is False and found.use_on(mixed, t2gloss, detect.GENERATE) is True
    assert found.off_reason({detect.switch_key(t2gloss): "off"}, t2gloss, detect.GENERATE) == (
        "switched off (the earlier single switch, for every use but Fit)")


def test_the_first_per_use_switch_writes_the_old_switch_into_every_use_but_fit_and_removes_it() -> None:
    from i_am_the_director_now.application import models_in_use as miu

    keys = {f"lora-use:flux2-klein-4b:t2gloss:{u}" for u in detect.USES} | {"lora-use:flux2-klein-4b-mine:a:fit"}
    stored = {"lora-on:flux2-klein-4b:t2gloss": "on", "lora-use:flux2-klein-4b:t2gloss:stills": "off", "image-model": KLEIN}
    miu.carry_over(stored, "lora-use:flux2-klein-4b:t2gloss:generate", keys)
    assert stored == {"image-model": KLEIN, "lora-use:flux2-klein-4b:t2gloss:stills": "off",
                      "lora-use:flux2-klein-4b:t2gloss:generate": "on"}  # fmt: skip  # post-S13 F2: no Fit key written
    again = dict(stored)
    miu.carry_over(again, "lora-use:flux2-klein-4b:t2gloss:fit", keys)  # nothing old left: nothing changes
    assert again == stored
    first_for_fit = {"lora-on:flux2-klein-4b:t2gloss": "on"}  # the first per-use switch is Fit's own: still not carried
    miu.carry_over(first_for_fit, "lora-use:flux2-klein-4b:t2gloss:fit", keys)
    assert first_for_fit == {"lora-use:flux2-klein-4b:t2gloss:generate": "on", "lora-use:flux2-klein-4b:t2gloss:stills": "on"}


# --- the sampling ------------------------------------------------------------------------------------------------------


def test_sampling_cites_its_source() -> None:
    klein = recipe.sampling("flux2-klein")
    assert (klein["steps"], klein["guidance"], klein["true_cfg"], klein["scheduler"]) == (4, 1.0, None, None)
    assert "FLUX.2-klein-4B model card" in klein["source"] and klein["scheduler_from"] == "the model folder"


# --- hold stills: LoRAs fused, and fused again when the switches change ---------------------------------------------


class StillsRig(KleinRig):
    """:class:`KleinRig` with a real scan (the t2gloss LoRA in the override tree) and the Owner's picks."""

    def __init__(self, tmp_path: Path) -> None:
        super().__init__(tmp_path)
        self.found = installed(tmp_path / "m")
        self.prefs: dict[str, str] = {}
        self.maker._scan = lambda s: self.found
        self.maker._picks = lambda: dict(self.prefs)


def test_hold_stills_fuse_the_loras_on_for_them_and_load_again_when_the_switches_change(tmp_path) -> None:
    rig = StillsRig(tmp_path)
    t2gloss = lora(rig.found, "t2gloss")
    rig.results.put(_ok(13.3) | {"fused_lora_weights": 6})
    first = rig.maker.make(rig.job(1), keep_resident=True)
    job = rig.children[0].jobs[0]
    assert [(x["id"], x["strength"], x["use"]) for x in job["loras"]] == [("t2gloss", 1.0, "stills")]
    assert job["use"] == "stills" and job["loras_skipped"] == [] and job["views"][0]["steps"] == 4
    assert first.residency == stills.RESIDENT and [x["id"] for x in first.loras] == ["t2gloss"]
    assert first.figures["fused_lora_weights"] == 6 and first.sampling["steps"] == 4
    assert first.figures["host_need_gib"] == stills.HOST_FLOOR_GIB + stills.KLEIN_HOST_LOAD_GIB + 0.1  # a tiny LoRA
    rig.results.put(_ok(13.3, load_s=0.0))
    rig.maker.make(rig.job(2), keep_resident=True)  # the same set: the resident child, no new load
    assert len(rig.children) == 1 and rig.children[0].alive
    rig.prefs[detect.use_key(t2gloss, detect.STILLS)] = "off"  # the Owner switches it off for hold stills
    rig.results.put(_ok(13.3))
    third = rig.maker.make(rig.job(3), keep_resident=True)
    assert not rig.children[0].alive and len(rig.children) == 2  # never a stale fusion: a new child, no LoRA
    assert rig.children[1].jobs[0]["loras"] == [] and third.loras == []
    assert third.loras_skipped == [{"id": "t2gloss", "reason": "switched off for End pictures"}]
    assert rig.maker.released == "the LoRAs on for keyframe edits changed: klein is loaded again with them"
    assert third.figures["host_need_gib"] == stills.HOST_FLOOR_GIB + stills.KLEIN_HOST_LOAD_GIB  # a load again
    del rig.prefs[detect.use_key(t2gloss, detect.STILLS)]
    rig.results.put(_ok(13.3))
    preloaded = rig.maker.preload(768, 448, tmp_path / "pre")  # a preload checks the set too
    assert not rig.children[1].alive and len(rig.children) == 3
    assert preloaded.figures["was_resident"] is False and rig.children[2].jobs[0]["loras"][0]["id"] == "t2gloss"


def test_fusing_loras_adds_their_measured_host_need_to_kleins_load(monkeypatch) -> None:
    """Measured (arm STILLS): the user's t2gloss LoRA (369,644,360 bytes) made klein's load lower available RAM by 2.71 GiB
    against 2.09 without it (+0.62 GiB): 2.0x the file, rounded up to 0.1 GiB, keeps the 0.7 GiB margin."""
    from types import SimpleNamespace

    monkeypatch.setattr(stills.os, "stat", lambda p: SimpleNamespace(st_size=369_644_360, st_mtime_ns=0))
    assert stills.lora_host_gib([{"path": "t2gloss.safetensors"}]) == 0.7 >= round(2.71 - 2.09, 2)
    assert stills.lora_host_gib([]) == 0.0


def test_a_replaced_lora_file_is_another_set(tmp_path) -> None:
    rig = StillsRig(tmp_path)
    rig.results.put(_ok(13.3))
    rig.maker.make(rig.job(1), keep_resident=True)
    path = Path(lora(rig.found, "t2gloss").path)
    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))  # the same name, a new file
    rig.results.put(_ok(13.3))
    rig.maker.make(rig.job(2), keep_resident=True)
    assert len(rig.children) == 2 and not rig.children[0].alive


def test_the_resident_driver_refuses_a_job_whose_loras_differ_from_its_fusion(tmp_path, monkeypatch) -> None:
    from i_am_the_director_now.imagegen import driver

    class Runner:
        def __init__(self, job, events) -> None:  # noqa: ANN001
            self.fused = len(job["loras"]) * 3

    gib = 2**30
    monkeypatch.setitem(driver.RUNNERS, "flux2-klein", Runner)
    monkeypatch.setattr(driver, "memory", lambda: {})
    monkeypatch.setattr(driver, "_render_views", lambda runner, job, events: {"end_still": 1.0})
    import torch

    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (30 * gib, 32 * gib))
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda *a: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda: 0)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: 0)
    jobs = []
    for n, loras in enumerate(([{"id": "t2gloss", "path": "a.safetensors", "strength": 1.0}],
                               [{"id": "t2gloss", "path": "a.safetensors", "strength": 1.0}], [])):  # fmt: skip
        path = tmp_path / f"j{n}" / "job.json"
        path.parent.mkdir()
        path.write_text(json.dumps({"family": "flux2-klein", "loras": loras, "views": [],
                                    "fit": {"headroom_gib": 1.5, "load_peak_gib": 20.7}}), encoding="utf-8")  # fmt: skip
        jobs.append(str(path))
    out = io.StringIO()
    assert driver.serve(iter(jobs), out) == 1  # the third job names another set: refused, the child ends
    results = [json.loads(line[len(driver.RESULT_MARK):]) for line in out.getvalue().splitlines()]
    assert results[0]["ok"] and results[0]["loras"] == ["t2gloss"] and results[0]["fused_lora_weights"] == 3
    assert results[1]["ok"] and results[1]["load_s"] == 0.0
    assert results[2]["ok"] is False and "fused with other LoRAs" in results[2]["error"]


# --- Settings > Models: a compact row of switches per LoRA ------------------------------------------------------------


def test_settings_shows_each_image_lora_with_a_switch_per_use(tmp_path) -> None:
    from i_am_the_director_now.application import models_in_use as miu

    found = installed(tmp_path)
    per_use = miu.uses_chosen(found, {}, stills=True)
    rows = {c["id"]: c for c in miu.image_lora_components(found, per_use, {})}
    t2gloss = {u["use"]: u for u in rows["lora-on:flux2-klein-4b:t2gloss"]["uses"]}
    assert {k: (u["on"], u["in_use"]) for k, u in t2gloss.items()} == {
        "generate": (True, True), "fit": (False, False), "stills": (True, True)}  # fmt: skip
    assert "available" not in t2gloss["fit"]  # W52: every use's model can take every LoRA
    assert t2gloss["fit"]["default_why"].startswith("Fit keeps the photo's look") and t2gloss["fit"]["set"] is False
    assert t2gloss["stills"]["applies_to"] == "the next held direction" and t2gloss["fit"]["key"] == "lora-use:flux2-klein-4b:t2gloss:fit"
    assert rows["lora-on:flux2-klein-4b:t2gloss"]["switch"] is None  # the single switch is gone for image LoRAs
    assert miu.applies_to("lora-use:flux2-klein-4b:t2gloss:fit") == "the next starting image (Fit)"


def test_the_api_stores_a_per_use_switch_carries_the_old_one_and_refuses_what_cannot_be_switched(tmp_path) -> None:
    from fastapi.testclient import TestClient

    from .test_models_in_use_api import BASE, ModelsRig, _component

    rig = ModelsRig(tmp_path)
    models = rig.site.settings.models_overrides_dir
    fakes.klein_lora(models / "image" / KLEIN / "lora")
    with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE) as c:
        assert c.get("/").status_code == 200
        rig.runtime.models_context.save_picks({"lora-on:flux2-klein-4b:t2gloss": "off"})  # stored before L8
        before = _component(c.get("/api/settings/models").json()["models"], "image", "lora-on:flux2-klein-4b:t2gloss")
        assert {u["use"]: (u["on"], u["carried"]) for u in before["uses"]} == {
            "generate": (False, True), "fit": (False, False), "stills": (False, True)}  # fmt: skip
        r = c.put("/api/settings/model-pick", json={"key": "lora-use:flux2-klein-4b:t2gloss:stills", "choice": "on"})
        assert r.status_code == 200
        row = _component(r.json()["models"], "image", "lora-on:flux2-klein-4b:t2gloss")
        uses = {u["use"]: (u["on"], u["set"]) for u in row["uses"]}
        assert uses == {"generate": (False, True), "fit": (False, False), "stills": (True, True)}
        assert c.put("/api/settings/model-pick", json={"key": "lora-on:flux2-klein-4b:t2gloss", "choice": "on"}).status_code == 409
        assert c.put("/api/settings/model-pick", json={"key": "lora-use:flux2-klein-4b:t2gloss:outpaint",
                                                       "choice": "on"}).status_code == 409  # fmt: skip
        stored = rig.runtime.model_picks()
    assert stored == {"lora-use:flux2-klein-4b:t2gloss:generate": "off",
                      "lora-use:flux2-klein-4b:t2gloss:stills": "on"}  # fmt: skip  # Fit keeps its default (F2)


def test_the_image_picks_carry_the_per_use_switches_to_the_jobs() -> None:
    from i_am_the_director_now.imagegen import jobs

    stored = {picks.PREFERENCE_KEY: {"lora-use:flux2-klein-4b:t2gloss:fit": "on", "lora-on:ltx-2.5:me": "off",
                                     "lora-on:flux2-klein-4b:old": "off", "video_vae": "x"}}  # fmt: skip
    assert jobs.image_picks(stored) == {"lora-use:flux2-klein-4b:t2gloss:fit": "on", "lora-on:flux2-klein-4b:old": "off"}
    assert picks.lora_use_key("flux2-klein-4b", "t2gloss", "fit") == "lora-use:flux2-klein-4b:t2gloss:fit"
