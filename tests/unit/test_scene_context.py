"""Scene context stays bounded and keeps requested apart from observed."""

from i_am_the_director_now.steering.scene_context import (
    MAX_ITEM_CHARS,
    MAX_RECENT_BEATS,
    MAX_SUMMARY_CHARS,
    ObservedFact,
    SceneBeat,
    SceneContext,
)


def test_budget_keeps_most_recent_items() -> None:
    beats = tuple(SceneBeat(i, f"direction {i}", "committed") for i in range(10))
    ctx = SceneContext(summary="s" * 10_000, recent_beats=beats, user_constraints=tuple(f"c{i}" for i in range(20)))
    assert [b.revision for b in ctx.recent_beats] == list(range(10 - MAX_RECENT_BEATS, 10))
    assert len(ctx.summary) <= MAX_SUMMARY_CHARS
    assert ctx.user_constraints[-1] == "c19"
    long = SceneContext(observed=(ObservedFact("x" * 1000),))
    assert len(long.observed[0].fact) <= MAX_ITEM_CHARS


def test_render_labels_requested_and_observed_separately() -> None:
    ctx = SceneContext(
        epoch=2,
        anchor_revision=5,
        user_constraints=("same person and room",),
        observed=(ObservedFact("table surface appears empty", "visual"),),
        recent_beats=(SceneBeat(4, "set the table", "committed"),),
    )
    text = ctx.render()
    assert "epoch 2, anchor revision 5" in text
    assert "not visually verified" in text and "- same person and room" in text
    assert "- table surface appears empty [visual]" in text
    assert 'requested "set the table"; outcome committed; observed: not visually checked' in text


def test_new_scene_renders_empty_sections() -> None:
    text = SceneContext.new_scene(epoch=1).render()
    # Post-S13 W1e: an empty section is left out of the director's input.
    assert text == "Scene context (epoch 1, anchor revision 0):" and "none" not in text
