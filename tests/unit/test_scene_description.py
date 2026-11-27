"""Post-S13 W1: the scene description's typed parts, its count, people-free scenes, and migration 20."""

import dataclasses
import sqlite3
from pathlib import Path

import pytest

from i_am_the_director_now.domain.coordinator import anchor_id_for
from i_am_the_director_now.domain.types import AnchorInfo, EpochStatus, Phase, RevisionKind, RevisionResult, Step
from i_am_the_director_now.persistence.migrations import MIGRATIONS, SCHEMA_VERSION
from i_am_the_director_now.persistence.store import SqliteSceneStore
from i_am_the_director_now.steering.director import (
    APPEARANCE_TASK,
    DESCRIBE_SCENE_TEXT,
    NOBODY_NOTE,
    AnchorRef,
    Director,
    DirectorReference,
    GuardRejected,
    MemoryDescriptionCache,
    SceneDescription,
    compose_reference_appearance,
    continuation_task_text,
    direction_notes,
    guard_description,
    nobody_scene,
    opening_task_text,
    parse_scene_description,
)
from i_am_the_director_now.steering.llama_server import solid_png
from i_am_the_director_now.steering.scene_context import SceneContext

from .test_director import BUNDLE, FakeTransport, prompts  # noqa: F401  (the prompts fixture)
from .test_persistence import _epoch, _record, roots  # noqa: F401  (the roots fixture)

ROOM = "A quiet room with a wooden table and a window on the right wall."
MAN = "The man has short dark hair and wears a green sweater."
WOMAN = "The woman has blonde hair and wears a red shirt."
MOVE = "Dust drifts slowly through the light from the window, and the curtains stir a little."


@pytest.fixture
def png(tmp_path: Path) -> Path:
    path = tmp_path / "frame.png"
    path.write_bytes(solid_png(8, 8, (90, 80, 70)))
    return path


# --- the parser ----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("reply", "people", "persons", "place"),
    [
        # the multi-line form, as the request asks
        (f"People: 2\n{MAN}\n{WOMAN}\nPlace: {ROOM}", 2, (MAN, WOMAN), ROOM),
        # the one-line form: no label may reach the LTX text
        (f"People: 2. {MAN} {WOMAN} Place: {ROOM}", 2, (MAN, WOMAN), ROOM),
        # no Place label: the sentences after the first N are the place
        (f"People: 1\n{MAN} {ROOM}", 1, (MAN,), ROOM),
        # People 0: everything is the place, also a sentence written before the label
        (f"People: 0\nPlace: {ROOM}", 0, (), ROOM),
        (f"People: 0\nNobody is visible.\nPlace: {ROOM}", 0, (), f"Nobody is visible. {ROOM}"),
        # emphasis, "Person 1:" labels, a missing full stop, a lower-case start and a number word
        (f"**People:** one\nPerson 1: the man has short dark hair and wears a green sweater\n**Place:** {ROOM}", 1,
         (MAN,), ROOM),
        # lines without a full stop are still separate sentences
        (f"People: 1\n{MAN[:-1]}\n{ROOM[:-1]}", 1, (MAN,), ROOM),
    ],
)
def test_the_reply_parts_are_parsed_and_the_ltx_text_has_no_labels(reply, people, persons, place) -> None:
    parsed = parse_scene_description(reply)
    assert parsed == SceneDescription(people, persons, place)
    assert parsed.text == " ".join((*persons, place))
    for label in ("People", "Place", "Person 1", ":"):
        assert label not in parsed.text
    assert parse_scene_description(parsed.canonical()) == parsed  # what the cache keeps parses the same


def test_a_reply_without_the_people_line_is_free_prose() -> None:
    assert parse_scene_description(f"{MAN} {ROOM}") is None
    assert parse_scene_description("The people: 2 of them sit.") is None
    text, people, stored = guard_description(f"The image shows {MAN} {ROOM}")
    assert (text, people, stored) == (f"{MAN} {ROOM}", None, f"{MAN} {ROOM}")  # as before W1


def test_the_guard_checks_the_parsed_text() -> None:
    text, people, stored = guard_description(f"People: 0\nPlace: {ROOM}")
    assert (text, people) == (ROOM, 0) and stored == f"People: 0\nPlace: {ROOM}"
    with pytest.raises(GuardRejected, match="empty"):
        guard_description("People: 0")  # the place is required
    with pytest.raises(GuardRejected, match="not_a_description"):
        guard_description(f"People: 0\nPlace: {ROOM} A lingering shot holds on the room.")


def test_the_request_holds_the_rules_and_the_system_prompt_none(tmp_path) -> None:
    system = (Path(__file__).resolve().parents[2] / "config" / "director.system.default.md").read_text("utf-8")
    assert "## Appearance description mode" not in system and "Silently count" not in system
    assert "People:" in APPEARANCE_TASK and "Place:" in APPEARANCE_TASK and "digit" in APPEARANCE_TASK
    assert DESCRIBE_SCENE_TEXT == "Write the People line, the people's sentences and the Place line."
    assert system.index("When nobody is visible in the image") < system.index("Write about exactly the people")


# --- the count through the director --------------------------------------------------------------------------------


def test_the_opening_records_the_count_and_the_ltx_text(prompts, png) -> None:
    transport = FakeTransport(f"People: 1\n{MAN}\nPlace: {ROOM}", "He waves slowly at the window with his right hand.")
    result = Director(transport, prompts, BUNDLE).resolve_opening(png, "he waves", prompts.current().sha256)
    assert (result.appearance, result.appearance_people, result.appearance_origin) == (f"{MAN} {ROOM}", 1, "observed")
    assert result.prompt.startswith(f"{MAN} {ROOM} He waves")
    described = transport.calls[0][0]["messages"]
    assert described[1]["content"][1]["text"] == f"{APPEARANCE_TASK}\n\nTask: {DESCRIBE_SCENE_TEXT}"


def test_a_free_prose_description_keeps_the_count_unknown(prompts, png) -> None:
    transport = FakeTransport(f"{MAN} {ROOM}", "He waves slowly at the window with his right hand.")
    result = Director(transport, prompts, BUNDLE).resolve_opening(png, "he waves", prompts.current().sha256)
    assert (result.appearance, result.appearance_people) == (f"{MAN} {ROOM}", None)
    assert NOBODY_NOTE not in transport.calls[1][0]["messages"][1]["content"][1]["text"]


def test_a_continuation_keeps_the_contexts_count(prompts, png) -> None:
    context = SceneContext(appearance=ROOM, appearance_origin="observed", appearance_revision=1, appearance_people=0)
    result = Director(FakeTransport(MOVE), prompts, BUNDLE).resolve_direction(
        AnchorRef("a", png, 1), "dust drifts in the light", context, prompts.current().sha256)  # fmt: skip
    assert (result.appearance_origin, result.appearance_people, result.enhanced) == ("kept", 0, True)


# --- people-free scenes -------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("people", "words", "note"),
    [
        (0, "The light from the window slowly brightens.", True),
        (0, "The camera slowly pushes in toward the window.", True),
        (0, "A woman walks in and sits down.", False),  # the words bring a person in
        (0, "she opens the window", False),  # the words name a person
        (0, "Somebody knocks on the door.", False),
        (1, "The light from the window slowly brightens.", False),
        (None, "The light from the window slowly brightens.", False),  # unknown: as before W1
    ],
)
def test_the_nobody_note_is_chosen_by_the_count_and_the_users_words(people, words, note) -> None:
    assert nobody_scene(people, words) is note
    assert (NOBODY_NOTE in opening_task_text(ROOM, seed_prompt=words, people=people)) is note
    context = SceneContext(appearance=ROOM, appearance_origin="observed", appearance_people=people)
    assert (NOBODY_NOTE in continuation_task_text(context, None, words)) is note
    assert (NOBODY_NOTE in direction_notes(words, people)) is note


def test_an_invented_person_in_a_people_free_scene_falls_back_to_the_users_words(prompts, png) -> None:
    sha = prompts.current().sha256
    invented = "A woman walks to the window and opens the curtains, and the light brightens."
    transport = FakeTransport(f"People: 0\nPlace: {ROOM}", invented)
    result = Director(transport, prompts, BUNDLE).resolve_opening(png, "The light slowly brightens.", sha)
    assert not result.enhanced and result.failure_reason == "guard: person_in_empty_scene"
    assert result.action == "The light slowly brightens." and result.appearance == ROOM
    assert result.appearance_people == 0
    # The same reply is fine when the user's words bring the person in.
    transport = FakeTransport(f"People: 0\nPlace: {ROOM}", invented)
    asked = Director(transport, prompts, BUNDLE).resolve_opening(png, "A woman walks to the window.", sha)
    assert asked.enhanced and asked.failure_reason is None


# --- references: parts by role -----------------------------------------------------------------------------------


def test_reference_descriptions_are_taken_by_their_parts() -> None:
    subject = f"People: 1\n{WOMAN}\nPlace: A photo studio with a grey backdrop."
    background = f"People: 1\n{MAN}\nPlace: {ROOM}"
    composed = compose_reference_appearance([("subject", "Anna", subject), ("background", "Kitchen", background)])
    assert composed == f"Anna: {WOMAN[:-1]}. Setting (Kitchen): {ROOM}"
    assert "People" not in composed and "studio" not in composed and "man" not in composed.replace("woman", "")
    # A free-prose reply (an edited request without the form) keeps the old surroundings filter.
    prose = compose_reference_appearance([("subject", "Anna", f"{WOMAN} The setting is a studio.")])
    assert prose == f"Anna: {WOMAN[:-1]}."


def test_reference_scenes_count_their_subjects_and_the_cache_keeps_the_form(prompts, tmp_path) -> None:
    images = []
    for i in range(3):
        path = tmp_path / f"ref{i}.png"
        path.write_bytes(solid_png(8, 8, (10 * i, 20, 30)))
        images.append(path)
    import hashlib

    refs = [DirectorReference(i + 1, role, label, p, hashlib.sha256(p.read_bytes()).hexdigest())
            for i, (role, label, p) in enumerate((("subject", "Anna", images[0]), ("subject", "Ben", images[1]),
                                                  ("background", "Kitchen", images[2])))]  # fmt: skip
    cache = MemoryDescriptionCache()
    transport = FakeTransport(f"People: 1\n{WOMAN}\nPlace: A studio.", f"People: 1\n{MAN}\nPlace: A studio.",
                              f"People: 0\nPlace: {ROOM}", "Anna waves at Ben, and Ben nods back at her slowly.")
    result = Director(transport, prompts, BUNDLE).resolve_opening(images[0], "they greet", prompts.current().sha256,
                                                                  references=refs, descriptions=cache)  # fmt: skip
    assert result.appearance_people == 2 and "Setting (Kitchen)" in result.appearance
    kept = list(cache._items.values())
    assert kept[0] == f"People: 1\n{WOMAN}\nPlace: A studio." and kept[2] == f"People: 0\nPlace: {ROOM}"


# --- persistence and migration 20 ---------------------------------------------------------------------------------


def _publish_continuation(store: SqliteSceneStore, roots, people: int | None) -> SceneContext:  # noqa: F811
    start = _epoch(roots, 1, 1, None, 1)
    a0 = AnchorInfo(anchor_id_for(1), start.upload.sha256, str(roots.published / "e0001-r000001-a0idle" / "a.png"),
                    1, "upload")  # fmt: skip
    store.save_step(Step((), (), (_record(1, 1, RevisionKind.LITERAL_ANCHOR, Phase.PUBLISHED, None),),
                         commit=(a0, "e0001-r000001-a0idle", start.context), epoch_start=start,
                         epoch_status=(1, EpochStatus.READY)))  # fmt: skip
    live = start.context.with_committed_beat(context_revision=2, revision=2, requested="dust drifts",
                                             appearance=ROOM, appearance_origin="observed", appearance_people=people)
    bundle = "e0001-r000002-action"
    anchor = AnchorInfo(anchor_id_for(2), "0" * 64, str(roots.published / bundle / "anchor.png"), 2,
                        "render_last_frame")  # fmt: skip
    rec = dataclasses.replace(
        _record(2, 1, RevisionKind.CONTINUATION, Phase.PUBLISHED, "dust drifts", job_id=bundle,
                result=RevisionResult(bundle_id=bundle)),
        appearance=ROOM, appearance_origin="observed", appearance_people=people,
    )  # fmt: skip
    store.save_step(Step((), (), (rec,), commit=(anchor, bundle, live)))
    return live


def test_the_count_survives_a_restart_per_context_and_revision(tmp_path, roots) -> None:  # noqa: F811
    db = tmp_path / "state.sqlite3"
    store = SqliteSceneStore.open(db, roots)
    try:
        live = _publish_continuation(store, roots, 0)
    finally:
        store.close()
    store = SqliteSceneStore.open(db, roots)
    try:
        assert store.scene_context(1) == live and store.scene_context(1).appearance_people == 0
        assert store.load_record(2).appearance_people == 0
    finally:
        store.close()


def test_migration_20_only_adds_null_columns_and_keeps_every_existing_value(tmp_path, roots) -> None:  # noqa: F811
    from .schema_undo import UNDO_V23, UNDO_V22, UNDO_V21, UNDO_V20

    db = tmp_path / "state.sqlite3"
    store = SqliteSceneStore.open(db, roots)
    try:
        _publish_continuation(store, roots, None)
    finally:
        store.close()
    conn = sqlite3.connect(db)
    for statement in (*UNDO_V23, *UNDO_V22, *UNDO_V21, *UNDO_V20):
        conn.execute(statement)
    conn.commit()
    conn.row_factory = sqlite3.Row
    before = {t: [dict(r) for r in conn.execute(f"SELECT * FROM {t} ORDER BY rowid")] for t in ("contexts", "scenes")}
    conn.close()
    assert before["contexts"] and before["scenes"] and "appearance_people" not in before["scenes"][0]
    store = SqliteSceneStore.open(db, roots)
    try:
        assert store.schema_version() == SCHEMA_VERSION == 23 == MIGRATIONS[-1].version
        assert store.migration.applied == (20, 21, 22, 23) and Path(store.migration.backup).is_file()
        assert store.scene_context(1).appearance_people is None and store.load_record(2).appearance_people is None
    finally:
        store.close()
    conn = sqlite3.connect(db)
    conn.row_factory = sqlite3.Row
    for table, rows in before.items():
        after = [dict(r) for r in conn.execute(f"SELECT * FROM {table} ORDER BY rowid")]
        assert [{k: v for k, v in r.items() if k not in ("appearance_people", "queue_json", "reference_set_json")} for r in after] == rows
        assert all(r["appearance_people"] is None for r in after)
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("UPDATE contexts SET appearance_people = -1")
    conn.close()
