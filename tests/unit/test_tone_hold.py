"""Hold opening look (post-S13 T1): the anchor statistics, the bounded map, the GPU application, the plan, the
protocol key, the director's lighting request, the runtime's records and the Settings switch.

The pure parts are numpy; the GPU application runs on the CPU with torch (skipped without it). The runtime and
the app run as in test_api.py (fake director and renderer) with real, decodable anchor stills.
"""

from __future__ import annotations

import dataclasses
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import i_am_the_director_now.domain.tone_hold as tones
from i_am_the_director_now.inference import recipe
from i_am_the_director_now.inference.protocol import (
    MEDIA_FORMAT_MP4,
    Complete,
    ProtocolError,
    RenderRequest,
    ToneHold,
    decode_worker_message,
    encode,
)
from i_am_the_director_now.media import tone
from i_am_the_director_now.media.bundle import stage_file_record, write_part_manifest
from i_am_the_director_now.domain.runtime import StagedAnchor
from i_am_the_director_now.steering.director import changes_lighting, continuation_task_text, direction_notes
from i_am_the_director_now.steering.scene_context import SceneContext

from .test_api import BASE, SEED, BundleMedia, FakeDirector, Rig, _jpeg, _seed

# --- statistics ------------------------------------------------------------------------------------------


def _uniform(rgb: tuple[int, int, int], w: int = 64, h: int = 48) -> np.ndarray:
    return np.full((h, w, 3), rgb, dtype=np.uint8)


def test_uniform_grey_and_white_have_the_cielab_values_of_the_standard() -> None:
    white = tone.measure(_uniform((255, 255, 255)))
    assert white.L == pytest.approx(100.0, abs=1e-3) and abs(white.a) < 1e-2 and abs(white.b) < 1e-2
    grey = tone.measure(_uniform((119, 119, 119)))
    assert grey.L == pytest.approx(50.0, abs=0.3) and grey.sL < 1e-9
    assert grey.L05 == pytest.approx(grey.L50) and grey.L95 == pytest.approx(grey.L50)
    red = tone.measure(_uniform((255, 0, 0)))  # sRGB red: L* 53.24, a* 80.09, b* 67.20
    assert (red.L, red.a, red.b) == pytest.approx((53.24, 80.09, 67.20), abs=0.05)


def test_lab_round_trip_and_measure_image_equals_the_pixels(tmp_path: Path) -> None:
    rgb = np.random.default_rng(1).random((5, 16, 24, 3))
    assert np.abs(tone.lab_to_srgb(tone.srgb_to_lab(rgb)) - rgb).max() < 1e-9
    pixels = (np.random.default_rng(2).random((48, 64, 3)) * 255).astype(np.uint8)
    Image.fromarray(pixels).save(tmp_path / "a.png")
    assert tone.measure_image(tmp_path / "a.png") == tone.measure(pixels)


def test_statistics_are_global_block_means_not_detail() -> None:
    checker = np.indices((48, 64)).sum(axis=0) % 2  # one-pixel checkerboard: all detail, no tone change
    fine = np.where(checker[..., None] == 1, 200, 40).astype(np.uint8).repeat(3, axis=2)
    stats = tone.measure(fine)
    assert stats.sL == pytest.approx(0.0, abs=1e-6)  # every 8x8 block averages to the same value
    assert tone.ToneStats.from_json(json.loads(json.dumps(stats.to_json()))) == tone.ToneStats(**stats.to_json())


def test_stats_json_is_strict() -> None:
    good = tone.measure(_uniform((90, 120, 150))).to_json()
    with pytest.raises(ValueError):
        tone.ToneStats.from_json({**good, "extra": 1.0})
    with pytest.raises(ValueError):
        tone.ToneStats.from_json({**good, "L": float("nan")})
    with pytest.raises(ValueError):
        tone.ToneStats.from_json({**good, "L05": 90.0, "L95": 10.0})


# --- the bounded map ---------------------------------------------------------------------------------------


def _stats(**kw: float) -> tone.ToneStats:
    base = {"L": 50.0, "a": 2.0, "b": 3.0, "sL": 20.0, "sa": 4.0, "sb": 5.0, "L05": 20.0, "L50": 50.0, "L95": 80.0}
    base.update(kw)
    return tone.ToneStats(**base)


def test_a_tail_on_the_anchor_look_is_left_alone() -> None:
    params = tone.hold_params(_stats(), _stats())
    assert params.identity and params.bounded == ()
    lab = tone.srgb_to_lab(np.random.default_rng(3).random((8, 8, 3)))
    assert np.allclose(tone.apply_lab(lab, params, 1.0), lab)


def test_the_curve_maps_the_tail_knots_to_the_anchor_knots_within_the_bounds() -> None:
    anchor, tail = _stats(), _stats(L05=24.0, L50=46.0, L95=75.0)  # lifted shadows, darker mids and highlights
    params = tone.hold_params(anchor, tail)
    assert params.bounded == () and params.target == pytest.approx(anchor.knots)
    assert tone.curve(np.array(tail.knots), params) == pytest.approx(anchor.knots)
    far = tone.hold_params(anchor, _stats(L05=35.0, L50=30.0 + 30.0, L95=95.0))
    assert max(abs(t - s) for s, t in zip(far.source, far.target)) <= recipe.TONE_HOLD_MAX_SHIFT_L + 1e-9
    assert {"shift_L05", "shift_L50", "shift_L95"} <= set(far.bounded)


def test_the_curve_is_monotone_and_its_slope_is_bounded() -> None:
    anchor = _stats(L05=5.0, L50=50.0, L95=95.0)
    tail = _stats(L05=48.0, L50=50.0, L95=52.0)  # nearly flat: the wanted slopes would be about 20
    params = tone.hold_params(anchor, tail)
    assert {"slope_low", "slope_high"} <= set(params.bounded)
    xs = np.linspace(0.0, 100.0, 1001)
    ys = tone.curve(xs, params)
    slopes = np.diff(ys) / np.diff(xs)
    assert slopes.min() >= 1.0 / recipe.TONE_HOLD_MAX_SLOPE - 1e-9 and slopes.max() <= recipe.TONE_HOLD_MAX_SLOPE + 1e-9
    for w in (0.0, 0.3, 1.0):  # every weighted map is monotone too
        assert np.all(np.diff(xs + w * (ys - xs)) > 0)


def test_colour_moves_by_at_most_the_bounds() -> None:
    params = tone.hold_params(_stats(a=0.0, b=0.0, sa=0.0, sb=0.0), _stats(a=10.0, b=-7.0, sa=6.0, sb=6.0))
    assert params.shift == pytest.approx((-recipe.TONE_HOLD_MAX_SHIFT_AB, recipe.TONE_HOLD_MAX_SHIFT_AB))
    assert params.scale == pytest.approx((1 / recipe.TONE_HOLD_MAX_SCALE_AB,) * 2)
    assert {"shift_a", "shift_b", "scale_a", "scale_b"} <= set(params.bounded)


def test_weights_rise_smoothly_from_the_first_frame_to_the_last() -> None:
    w = tone.weights(recipe.SEGMENT_FRAMES)
    assert w[0] == 0.0 and w[-1] == 1.0 and np.all(np.diff(w) >= 0)
    assert w[1] < 1e-4 and 1.0 - w[-2] < 1e-4  # flat at both ends: no kink at a join
    assert np.abs(np.diff(w, 2)).max() < 1e-4  # smooth: no visible step within the segment


# --- the GPU application (CPU torch) --------------------------------------------------------------------------


def test_the_torch_application_follows_the_numpy_reference_and_holds_the_tail() -> None:
    torch = pytest.importorskip("torch")
    from i_am_the_director_now.inference import tone_hold

    rng = np.random.default_rng(4)
    base = rng.random((1, 48, 64, 3)) * 0.6 + 0.2
    frames = np.concatenate([np.clip(base * (1.0 - 0.002 * i), 0, 1) for i in range(40)])  # darkening drift
    anchor = tone.measure(base[0])
    batches = [torch.tensor(frames[:25], dtype=torch.float32), torch.tensor(frames[25:], dtype=torch.float32)]
    report = tone_hold.hold(batches, anchor, torch.device("cpu"))
    held = torch.cat(batches).numpy()
    params = tone.hold_params(anchor, tone.ToneStats.from_json(report["tail"]))
    assert report["params"] == params.to_json() and report["frames"] == 40
    weights = tone.weights(40)
    for i in (0, 17, 39):
        want = tone.lab_to_srgb(tone.apply_lab(tone.srgb_to_lab(frames[i]), params, weights[i]))
        assert np.abs(held[i] - want).max() < 2e-4
    assert np.abs(held[0] - frames[0]).max() < 2e-4  # the first frame is left as rendered (weight 0)
    before = abs(report["tail"]["L50"] - anchor.L50)
    after = abs(report["tail_held"]["L50"] - anchor.L50)
    assert after < 0.5 * before  # the tail's mean weight is below 1 (smoothstep): most, not all, is removed


# --- the plan -------------------------------------------------------------------------------------------------


def _plan(**kw):  # noqa: ANN202
    calls: list[str] = []
    start, upload = _stats(L=30.0), _stats(L=60.0)

    def measure_start():  # noqa: ANN202
        calls.append("start")
        return start

    def measure_upload():  # noqa: ANN202
        calls.append("upload")
        return upload

    args = {"enabled": True, "opening": False, "lighting_requested": False, "previous": None, "previous_revision": None,
            "measure_start": measure_start, "measure_upload": measure_upload}  # fmt: skip
    args.update(kw)
    return tones.plan(**args), calls


def test_the_opening_is_held_to_its_upload() -> None:
    plan, calls = _plan(opening=True)
    assert calls == ["start"] and plan.anchor is not None and plan.anchor.L == 30.0
    assert plan.record["action"] == "hold" and plan.record["anchor_source"] == {"kind": "upload"}
    off, _ = _plan(opening=True, enabled=False)
    assert off.anchor is None and off.record["action"] == "off" and off.record["anchor"]["L"] == 30.0


def test_a_continuation_keeps_the_recorded_anchor_and_a_lighting_change_re_anchors() -> None:
    recorded = {"enabled": True, "action": "hold", "anchor": _stats(L=42.0).to_json(),
                "anchor_source": {"kind": "upload"}}  # fmt: skip
    kept, calls = _plan(previous=recorded, previous_revision=3)
    assert calls == [] and kept.anchor.L == 42.0 and kept.record["anchor_source"] == {"kind": "upload"}
    relit, calls = _plan(previous=recorded, previous_revision=3, lighting_requested=True)
    assert relit.anchor is None and relit.record["action"] == "reanchor" and relit.record["anchor"]["L"] == 42.0
    after, calls = _plan(previous=relit.record, previous_revision=4)
    assert calls == ["start"] and after.anchor.L == 30.0  # the relit segment's last frame
    assert after.record["anchor_source"] == {"kind": "relit", "revision": 4}
    later, _ = _plan(previous=after.record, previous_revision=5)
    assert later.anchor.L == 30.0 and later.record["anchor_source"] == {"kind": "relit", "revision": 4}
    # Tracked while off too: switching on later holds the relit look.
    off_relit, _ = _plan(previous=recorded, previous_revision=3, lighting_requested=True, enabled=False)
    assert off_relit.record["action"] == "reanchor"


def test_no_record_falls_back_to_the_upload_then_the_start_and_an_unreadable_still_is_never_fatal() -> None:
    plan, calls = _plan(previous=None, previous_revision=2)
    assert calls == ["upload"] and plan.anchor.L == 60.0 and plan.record["anchor_source"] == {"kind": "upload"}
    plan, calls = _plan(measure_upload=lambda: None, previous_revision=2)
    assert plan.anchor.L == 30.0 and plan.record["anchor_source"] == {"kind": "start", "revision": 2}

    def broken():  # noqa: ANN202
        raise OSError("cannot identify image file")

    plan, _ = _plan(opening=True, measure_start=broken)
    assert plan.anchor is None and plan.record["action"] == "unmeasured" and "cannot identify" in plan.record["reason"]


# --- the protocol key ---------------------------------------------------------------------------------------


def _request(**kw) -> RenderRequest:  # noqa: ANN003
    return RenderRequest.seeded_opening(image_path="C:\\m\\u.png", job_id="job_1", revision=1,
                                        model_bundle_id="ltx25-distilled@0123456789ab", prompt="A woman smiles.",
                                        seed=7, output_dir="C:\\m\\out", **kw)  # fmt: skip


def test_the_request_key_round_trips_and_is_absent_when_off() -> None:
    plain = _request()
    assert "tone_hold" not in plain.to_json()
    held = _request(tone_hold=ToneHold(_stats()))
    data = json.loads(encode(held))
    assert data["tone_hold"] == {"anchor": _stats().to_json()}
    assert RenderRequest.from_json(data) == held
    assert {k: v for k, v in data.items() if k != "tone_hold"} == plain.to_json()
    for bad in ({"anchor": {}}, {"anchor": _stats().to_json(), "x": 1}, None, "on"):
        with pytest.raises(ProtocolError):
            RenderRequest.from_json({**plain.to_json(), "tone_hold": bad})


def test_complete_carries_the_report_only_when_given() -> None:
    args = ("job_1", 1, "seeded_opening", "ltx25-distilled@0123456789ab", "C:\\m\\out\\v.mp4", MEDIA_FORMAT_MP4, 768,
            448, 384, 224, 24, 288, True, 48000, 12.0,
            {"conditioning_ms": 1.0, "diffusion_ms": 1.0, "decode_ms": 1.0, "encode_ms": 1.0, "total_ms": 4.0},
            1, 1, 1, 1, 1, 0, 4242, 1, 1, 1)  # fmt: skip
    plain = Complete(*args)
    assert "tone" not in plain.to_json() and decode_worker_message(encode(plain)) == plain
    report = Complete(*args, tone={"params": {"source": [1, 2, 3]}})
    assert decode_worker_message(encode(report)) == report
    with pytest.raises(ProtocolError):
        Complete.from_json({**plain.to_json(), "tone": [1]})


# --- the director's lighting request --------------------------------------------------------------------------

LIGHTING = ("the lights dim to a warm evening glow", "sunset", "turn on a red lamp", "she switches off the light",
            "the room goes dark", "night falls over the city", "the lamp flickers", "a warm orange glow fills the room",
            "he turns the lights on", "the sun sets behind her")  # fmt: skip
NOT_LIGHTING = ("she smiles softly and nods", "she looks at the lamp", "he puts on a dark red scarf",
                "the camera slowly pulls back to a wider shot", "she turns her head away to look out of the window",
                "she looks calmly into the camera", "her face lights up with a smile", "set the table")  # fmt: skip


@pytest.mark.parametrize("text", LIGHTING)
def test_a_lighting_direction_is_a_requested_change(text: str) -> None:
    assert changes_lighting(text)
    note = direction_notes(text)
    assert "Updated appearance:" in note and "light" in note
    assert note in continuation_task_text(SceneContext(appearance="One woman.", appearance_origin="observed"), None, text)


@pytest.mark.parametrize("text", NOT_LIGHTING)
def test_other_directions_are_not(text: str) -> None:
    assert not changes_lighting(text)
    assert "changes the light" not in direction_notes(text)


def test_resolve_direction_marks_the_request(tmp_path: Path) -> None:
    from i_am_the_director_now.steering.director import AnchorRef, Director
    from i_am_the_director_now.steering.llama_server import ChatReply, solid_png
    from i_am_the_director_now.steering.prompt_loader import PromptLoader

    class Transport:
        def chat(self, payload, timeout_s):  # noqa: ANN001, ANN202
            return ChatReply("The woman looks up as the light around her softens and warms slowly.", "stop", {}, 1)

    (tmp_path / "d.md").write_text("# Director", encoding="utf-8")
    prompts = PromptLoader(tmp_path / "d.md", tmp_path / "a.md")
    png = tmp_path / "a.png"
    png.write_bytes(solid_png(8, 8, (10, 20, 30)))
    director = Director(Transport(), prompts, "director@0314792d7f1f")
    ctx = SceneContext(appearance="One woman sits at a table.", appearance_origin="observed", appearance_revision=1)
    sha = prompts.current().sha256
    assert director.resolve_direction(AnchorRef("a", png, 1), "the lights dim", ctx, sha).lighting_requested
    assert not director.resolve_direction(AnchorRef("a", png, 1), "she nods", ctx, sha).lighting_requested
    assert not director.resolve_opening(png, "sunset light", sha).lighting_requested  # an opening never re-anchors


# --- the runtime and the app ------------------------------------------------------------------------------------


def _png_bytes(rgb: tuple[int, int, int], size: tuple[int, int] = (576, 320)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, rgb).save(buf, "PNG")
    return buf.getvalue()


class LitMedia(BundleMedia):
    """Packages a real (decodable) last frame: darker each segment, so a re-anchor measures something new."""

    def package(self, request, result, direction):  # noqa: ANN001, ANN201
        staging = self.staging_root / request.job_id
        action = staging / "action.mp4"
        Path(result.media_path).rename(action)
        level = max(10, 200 - 30 * request.revision)
        anchor = staging / "anchor.png"
        anchor.write_bytes(_png_bytes((level, level - 5, level - 10), (request.width, request.height)))
        files = (stage_file_record(action, "action_video"), stage_file_record(anchor, "next_anchor"))
        ref = {"file": "anchor.png", "sha256": files[1].sha256}
        frame0 = {"frame_idx": 0, "sha256": hashlib.sha256(Path(request.conditioning[0].path).read_bytes()).hexdigest()}
        body = {"job_id": request.job_id, "provenance": {"conditioning": [frame0]},
                "media": {"action": {"video": {"frames": request.output_frames, "frame_rate": "24/1"}}}}  # fmt: skip
        write_part_manifest(staging, "action", files=files, anchor=ref, body=body)
        return StagedAnchor(anchor, ref["sha256"])


class LightingDirector(FakeDirector):
    """The fake director, marking lighting requests as the real one does (``changes_lighting``)."""

    def resolve_direction(self, anchor, instruction, context, prompt_sha):  # noqa: ANN001, ANN201
        result = super().resolve_direction(anchor, instruction, context, prompt_sha)
        return dataclasses.replace(result, lighting_requested=changes_lighting(instruction))


class ToneRig(Rig):
    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.director = LightingDirector()
        self.media = LitMedia(root / "media2")
        self.persistent = True


@pytest.fixture
def trig(tmp_path):  # noqa: ANN001, ANN201
    return ToneRig(tmp_path)


def _recorded(stats: tone.ToneStats) -> tone.ToneStats:
    return tone.ToneStats.from_json(stats.to_json())


def _client(rig: Rig) -> TestClient:
    return TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE)


def _direct(rig: Rig, c, text: str, direct: bool = False):  # noqa: ANN001, ANN202
    revision = c.post("/api/scene", json={"instruction": text, "direct": direct}).json()["revision"]
    return rig.wait_published(revision)


def test_the_switch_is_persisted_and_shown(trig: ToneRig) -> None:
    with _client(trig) as c:
        assert c.get("/").status_code == 200
        view = c.get("/api/settings").json()["tone_hold"]
        assert view["enabled"] is tones.DEFAULT and view["applies_to"] == "the next segment"
        assert c.get("/api/state").json()["tone_hold"]["enabled"] is tones.DEFAULT
        on = c.put("/api/settings/tone-hold", json={"enabled": True})
        assert on.status_code == 200 and on.json()["tone_hold"] == tones.view(True)
        assert on.json()["tone_hold"]["direct_note"] == tones.DIRECT_NOTE
        assert c.put("/api/settings/tone-hold", json={"enabled": "yes"}).status_code == 422
    with _client(trig) as c:  # a new launch on the same database
        assert c.get("/").status_code == 200
        assert c.get("/api/settings").json()["tone_hold"]["enabled"] is True
        assert c.put("/api/settings/tone-hold", json={"enabled": False}).json()["tone_hold"]["direct_note"] is None


def test_held_renders_carry_the_upload_look_and_record_it(trig: ToneRig) -> None:
    with _client(trig) as c:
        assert c.get("/").status_code == 200
        c.put("/api/settings/tone-hold", json={"enabled": True})
        opening = trig.wait_published(_seed(c, image=_jpeg(color=(30, 60, 90)), prompt=SEED).json()["revision"])
        second = _direct(trig, c, "pour the wine")
    first, cont = trig.renderer.requests[-2:]
    upload = _recorded(tone.measure_image(Path(first.conditioning[0].path)))
    assert first.tone_hold == ToneHold(upload) and cont.tone_hold == ToneHold(upload)
    for record in (opening, second):
        rec = record.recipe["tone_hold"]
        assert rec["enabled"] is True and rec["action"] == "hold" and rec["anchor"] == upload.to_json()
        assert rec["anchor_source"] == {"kind": "upload"}
    assert "applied" not in opening.recipe["tone_hold"]  # the fake renderer reports nothing


def test_hold_off_sends_no_key_and_records_the_tracked_look(trig: ToneRig) -> None:
    with _client(trig) as c:
        assert c.get("/").status_code == 200
        c.put("/api/settings/tone-hold", json={"enabled": False})
        opening = trig.wait_published(_seed(c, prompt=SEED).json()["revision"])
        _direct(trig, c, "pour the wine")
    assert all(r.tone_hold is None and "tone_hold" not in json.loads(encode(r)) for r in trig.renderer.requests)
    assert opening.recipe["tone_hold"]["action"] == "off" and opening.recipe["tone_hold"]["enabled"] is False


def test_a_requested_lighting_change_is_not_held_and_becomes_the_anchor_look(trig: ToneRig) -> None:
    with _client(trig) as c:
        assert c.get("/").status_code == 200
        c.put("/api/settings/tone-hold", json={"enabled": True})
        trig.wait_published(_seed(c, prompt=SEED).json()["revision"])
        _direct(trig, c, "she nods")
        relit = _direct(trig, c, "the lights dim to a warm evening glow")
        after = _direct(trig, c, "she smiles")
        typed = _direct(trig, c, "the room goes dark", direct=True)  # director off: held as typed
    requests = trig.renderer.requests
    assert requests[2].tone_hold is None and relit.recipe["tone_hold"]["action"] == "reanchor"
    assert requests[1].tone_hold == requests[0].tone_hold  # still the upload look before the change
    new_look = _recorded(tone.measure_image(Path(requests[3].conditioning[0].path)))  # the relit segment's last frame
    assert requests[3].tone_hold == ToneHold(new_look) and new_look != requests[0].tone_hold.anchor
    assert after.recipe["tone_hold"]["anchor_source"] == {"kind": "relit", "revision": relit.revision}
    assert requests[4].tone_hold == ToneHold(new_look) and typed.recipe["tone_hold"]["action"] == "hold"


def test_the_anchor_look_survives_a_restart(trig: ToneRig) -> None:
    with _client(trig) as c:
        assert c.get("/").status_code == 200
        c.put("/api/settings/tone-hold", json={"enabled": True})
        trig.wait_published(_seed(c, prompt=SEED).json()["revision"])
        relit = _direct(trig, c, "sunset")
    with _client(trig) as c:  # restart: the plan reads the stored records and the committed anchor
        assert c.get("/").status_code == 200
        after = _direct(trig, c, "she smiles")
        later = _direct(trig, c, "she nods")
    assert after.recipe["tone_hold"]["anchor_source"] == {"kind": "relit", "revision": relit.revision}
    assert later.recipe["tone_hold"]["anchor"] == after.recipe["tone_hold"]["anchor"]
    assert trig.renderer.requests[-1].tone_hold == trig.renderer.requests[-2].tone_hold is not None
