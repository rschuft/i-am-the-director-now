"""SQL that turns a current database back into an older build's (tests of the numbered migrations)."""

from i_am_the_director_now.persistence.migrations import _V12

# Migration 26 (post-S13 W42: storyboards) undone; run it before undoing older ones.
UNDO_V26 = (
    "DROP TABLE storyboards",
    "DELETE FROM schema_version WHERE version >= 26",
    "PRAGMA user_version = 25",
)

# Migration 25 (post-S13 W41: keyframe directions) undone; run it before undoing older ones.
UNDO_V25 = (
    "ALTER TABLE scenes DROP COLUMN keyframe_json",
    "DELETE FROM schema_version WHERE version >= 25",
    "PRAGMA user_version = 24",
)

# Migration 24 (post-S13 W37: the reference sheet maker and Ingredients removed) undone: the actors' sheet tables back,
# empty (the preferences it dropped are not put back); run it before undoing older ones.
UNDO_V24 = (
    *_V12,
    "DELETE FROM schema_version WHERE version >= 24",
    "PRAGMA user_version = 23",
)

# Migration 23 (the person a reference picture is for, and Face only) undone; run it before undoing older ones.
UNDO_V23 = (
    "ALTER TABLE scene_references DROP COLUMN person_json",
    "DELETE FROM schema_version WHERE version >= 23",
    "PRAGMA user_version = 22",
)

# Migration 22 (post-S13 W3: each direction's reference set) undone; run it before undoing older ones.
UNDO_V22 = (
    "ALTER TABLE scenes DROP COLUMN reference_set_json",
    "DELETE FROM schema_version WHERE version >= 22",
    "PRAGMA user_version = 21",
)

# Migration 21 (post-S13 W2: the direction queue) undone; run it before undoing older ones.
UNDO_V21 = (
    "ALTER TABLE sessions DROP COLUMN queue_json",
    "ALTER TABLE scenes DROP COLUMN queue_json",
    "DELETE FROM schema_version WHERE version >= 21",
    "PRAGMA user_version = 20",
)

# Migration 20 (post-S13 W1: the appearance anchor's typed count of people) undone; run it before undoing older ones.
UNDO_V20 = (
    "ALTER TABLE contexts DROP COLUMN appearance_people",
    "ALTER TABLE scenes DROP COLUMN appearance_people",
    "DELETE FROM schema_version WHERE version >= 20",
    "PRAGMA user_version = 19",
)

# Migration 19 (post-S13 P1: an actor's portrait made by their LoRA) undone; run it before undoing older migrations.
UNDO_V19 = (
    "ALTER TABLE actor_photos DROP COLUMN portrait_json",
    "DELETE FROM schema_version WHERE version >= 19",
    "PRAGMA user_version = 18",
)

# Migration 18 (post-S13 U4: where the starting image was cut) undone; run it before undoing older migrations.
UNDO_V18 = (
    "ALTER TABLE sessions DROP COLUMN framing_json",
    "DELETE FROM schema_version WHERE version >= 18",
    "PRAGMA user_version = 17",
)

# Migration 17 (post-S13 X1: user deletes) undone; run it before undoing older migrations.
UNDO_V17 = (
    "DROP TABLE deletions",
    "DELETE FROM schema_version WHERE version >= 17",
    "PRAGMA user_version = 16",
)

# Migration 16 (post-S13 D6: parts of a direction) undone; run it before undoing older migrations.
UNDO_V16 = (
    "ALTER TABLE scenes DROP COLUMN part_json",
    "DELETE FROM schema_version WHERE version >= 16",
    "PRAGMA user_version = 15",
)

# Migration 15 (post-S13 I8: the GPU bundle each scene renders on) undone; run it before undoing older migrations.
UNDO_V15 = (
    "ALTER TABLE sessions DROP COLUMN model_json",
    "DELETE FROM schema_version WHERE version >= 15",
    "PRAGMA user_version = 14",
)

# Migration 14 (post-S13 R1: takes of a segment) undone; run it before undoing older migrations.
UNDO_V14 = (
    "DROP INDEX scenes_slot",
    "DROP TABLE takes",
    "ALTER TABLE scenes DROP COLUMN slot",
    "ALTER TABLE scenes DROP COLUMN redo_json",
    "DELETE FROM schema_version WHERE version >= 14",
    "PRAGMA user_version = 13",
)

# Migration 13 (post-S13 H1: the end-frame hold switches) undone; run it before undoing older migrations.
UNDO_V13 = (
    "ALTER TABLE sessions DROP COLUMN hold",
    "ALTER TABLE scenes DROP COLUMN hold_requested",
    "DELETE FROM schema_version WHERE version >= 13",
    "PRAGMA user_version = 12",
)

# Migration 12 (post-S13 L1c: reference sheets) undone; run it (after UNDO_V13) before undoing older migrations.
UNDO_V12 = (
    "DROP TABLE actor_sheet_views",
    "DROP TABLE actor_sheets",
    "DELETE FROM schema_version WHERE version >= 12",
    "PRAGMA user_version = 11",
)

# Migration 11 (post-S13 L1b: training jobs) undone; run it (after UNDO_V12) before undoing older migrations.
UNDO_V11 = (
    "DROP TABLE training_jobs",
    "DELETE FROM schema_version WHERE version >= 11",
    "PRAGMA user_version = 10",
)

# Migration 10 (post-S13 L1a: the cast) undone; run it (after UNDO_V11) before undoing older migrations.
UNDO_V10 = (
    "DROP TABLE actor_photos",
    "DROP TABLE actors",
    "DROP TABLE crop_captions",
    "DROP TABLE lora_detections",
    "ALTER TABLE scene_references DROP COLUMN actor_id",
    "ALTER TABLE scene_references DROP COLUMN views_json",
    "DELETE FROM schema_version WHERE version >= 10",
    "PRAGMA user_version = 9",
)
