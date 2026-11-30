"""Browser contract of redo a segment (post-S13 R1): the built page in headless Microsoft Edge against the real app and
the real :class:`SceneRuntime`, with the synthetic clips and fake services of ``test_browser_player.py``.

The history of the current scene shows a Redo control on each segment's playing take: an earlier segment's form says its
start and end stay (experimental) and has no hold; the latest segment's is a free new take. A published redo takes the
old take's place in the timeline (the player swaps it in place) and the take list lets the user switch back.

Skips like ``test_browser_player.py``. ``IATDN_SHOTS_DIR=<folder>`` saves full-page screenshots of each state.
"""

import hashlib
import importlib.util
import os
import shutil
from pathlib import Path

from i_am_the_director_now.application.runtime import StagedAnchor
from i_am_the_director_now.media.bundle import stage_file_record, write_part_manifest

_spec = importlib.util.spec_from_file_location("browser_player", Path(__file__).with_name("test_browser_player.py"))
player = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(player)

pytestmark = player.pytestmark
edge = player.edge
clips = player.clips
expect = player.expect
TIMEOUT, UI_MS = player.TIMEOUT, player.UI_MS


class TailClipMedia(player.ClipMedia):
    """A pinned-tail render ends on the old take's anchor, as the worker's splice makes it."""

    def package(self, request, result, direction):
        if request.tail is None:
            return super().package(request, result, direction)
        staging = self.staging_root / request.job_id
        action = staging / "action.mp4"
        Path(result.media_path).rename(action)
        anchor = staging / "anchor.png"
        shutil.copyfile(Path(request.tail.path).parent / "anchor.png", anchor)
        files = (stage_file_record(action, "action_video"), stage_file_record(anchor, "next_anchor"))
        sha = hashlib.sha256(anchor.read_bytes()).hexdigest()
        frame0 = {"frame_idx": 0, "sha256": hashlib.sha256(Path(request.conditioning[0].path).read_bytes()).hexdigest()}
        body = {"job_id": request.job_id, "provenance": {"conditioning": [frame0]},
                "media": {"action": {"video": {"frames": player.CLIP_FRAMES, "frame_rate": "24/1"}}}}  # fmt: skip
        write_part_manifest(staging, "action", files=files, anchor={"file": "anchor.png", "sha256": sha}, body=body)
        return StagedAnchor(anchor, sha)


def _shot(page, name: str) -> None:
    folder = os.environ.get("IATDN_SHOTS_DIR")
    if folder:
        page.wait_for_function("() => document.getAnimations().every((a) => a.playState !== 'running' || "
                               "a.effect?.getTiming().iterations === Infinity)", timeout=UI_MS)  # fmt: skip
        page.screenshot(path=str(Path(folder) / f"r1-{name}.png"), full_page=True)


def _segments(page) -> list[str]:
    return [s["bundle_id"] for s in page.evaluate("() => fetch('/api/state').then((r) => r.json()).then((s) => s.segments)")]


def _item(page, revision: int):
    return page.get_by_test_id("history").locator(f".history-item[data-revision='{revision}']")


def test_redo_an_earlier_and_the_latest_segment_and_switch_takes(edge, clips, tmp_path) -> None:
    app = player.App(tmp_path, clips)
    app.media = TailClipMedia(tmp_path / "media")  # the same tree, packaging pinned tails (before the runtime starts)
    with app:
        page = edge.new_page()
        page.goto(app.base + "/")
        player._upload(page, "The opening.")
        bundles = [app.published(app.record(lambda r: r.kind == "seeded_opening").revision)]
        for i in (1, 2):
            player._direct(page, f"direction {i}")
            expect(page.get_by_test_id("direction")).to_have_value("")
            bundles.append(app.published(app.record(lambda r, i=i: r.instruction == f"direction {i}").revision))
        records = {r.result.bundle_id: r for r in app.runtime.snapshot().records if r.result.bundle_id}
        first, second, third = (records[b] for b in bundles)
        player._wait_playing(page, bundles[0])
        page.get_by_test_id("history").locator("summary").first.click()

        # An earlier segment: the form keeps its start and end (experimental) and has no hold.
        item = _item(page, second.revision)
        expect(item.get_by_test_id("redo-open")).to_have_text("Redo segment 2")
        item.get_by_test_id("redo-open").click()
        form = item.get_by_test_id("redo-form")
        expect(form).to_have_attribute("data-mode", "body")
        expect(form.get_by_test_id("redo-text")).to_have_value("direction 1")
        expect(form.get_by_test_id("redo-note")).to_contain_text("stay exactly as they are")
        expect(form.get_by_test_id("redo-hold")).to_have_count(0)
        _shot(page, "redo-earlier-form")
        form.get_by_test_id("redo-text").fill("direction 1, slower")
        form.get_by_test_id("redo-submit").click()
        expect(form).to_have_count(0)
        body = app.record(lambda r: r.slot == second.revision)
        new_bundle = app.published(body.revision)
        assert _segments(page) == [bundles[0], new_bundle, bundles[2]]  # in place, not appended

        # Its take list: take 2 plays, take 1 can be chosen again.
        new_item = _item(page, body.revision)
        expect(new_item.get_by_test_id("take-list").get_by_test_id("take")).to_have_count(2)
        expect(new_item.locator(".history-kind")).to_have_text("Redo of segment 2 (start and end kept)")
        expect(_item(page, second.revision).get_by_test_id("history-take")).to_contain_text("not playing")
        expect(_item(page, second.revision).get_by_test_id("history-play-from")).to_have_count(0)
        _shot(page, "redo-earlier-takes")
        new_item.get_by_test_id("take-use").click()
        expect(_item(page, second.revision).get_by_test_id("take-list")).to_be_visible()
        # W53: the focus is on the way back: the take that played until now.
        back = _item(page, second.revision).locator(f'[data-testid=take][data-revision="{body.revision}"] [data-testid=take-use]')
        expect(back).to_be_focused()
        page.wait_for_function("(b) => fetch('/api/state').then((r) => r.json()).then((s) => s.segments[1].bundle_id === b)",
                               arg=bundles[1], timeout=UI_MS)  # fmt: skip
        assert _segments(page) == bundles

        # The latest segment: a free new take; its anchor becomes the head.
        latest_item = _item(page, third.revision)
        latest_item.get_by_test_id("redo-open").click()
        form = latest_item.get_by_test_id("redo-form")
        expect(form).to_have_attribute("data-mode", "latest")
        expect(form.get_by_test_id("redo-note")).to_contain_text("latest segment")
        form.get_by_test_id("redo-submit").click()
        latest = app.record(lambda r: r.slot == third.revision)
        latest_bundle = app.published(latest.revision)
        assert _segments(page) == [bundles[0], bundles[1], latest_bundle]
        assert app.runtime.snapshot().head_bundle_id == latest_bundle
        expect(_item(page, latest.revision).get_by_test_id("take-list").get_by_test_id("take")).to_have_count(2)
        page.evaluate("() => window.scrollTo(0, document.body.scrollHeight)")
        _shot(page, "redo-latest-takes")

        # The player plays the new takes in their places.
        player._wait_playing(page, latest_bundle)
        player._quiet_log(page)
        page.close()
