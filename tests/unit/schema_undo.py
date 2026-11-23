"""SQL that turns a current database back into an older build's (tests of the numbered migrations)."""

# Migration 10 (post-S13 L1a: the cast) undone; run it before undoing older migrations.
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
