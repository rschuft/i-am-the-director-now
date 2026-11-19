"""Fixtures that reproduce bundles written by builds before the idle loop was removed (post-S13 E)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from i_am_the_director_now.media.bundle import (
    BUNDLE_SCHEMA,
    PART_SCHEMA,
    READY_MANIFEST,
    _sealed,
    part_manifest_name,
    write_json_atomic,
)


def _file_record(path: Path, role: str) -> dict:
    data = path.read_bytes()
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(), "role": role}


def legacy_action_bundle(
    published_root: Path,
    bundle_id: str,
    *,
    action_bytes: bytes = b"old action frames",
    anchor_bytes: bytes = b"\x89PNG\r\n\x1a\n old anchor",
    frames: int = 217,
    fps: str = "24/1",
    conditioning_sha256: str = "c" * 64,
    idle_source: str = "ltx",
) -> Path:
    """An ``action+idle`` bundle exactly as a pre-E build published it (two parts, one ready manifest)."""
    directory = Path(published_root) / bundle_id
    directory.mkdir(parents=True)
    (directory / "action.mp4").write_bytes(action_bytes)
    (directory / "idle.mp4").write_bytes(b"old idle loop")
    (directory / "anchor.png").write_bytes(anchor_bytes)
    anchor = {"file": "anchor.png", "sha256": hashlib.sha256(anchor_bytes).hexdigest()}
    action_files = {"action.mp4": _file_record(directory / "action.mp4", "action_video"),
                    "anchor.png": _file_record(directory / "anchor.png", "next_anchor")}  # fmt: skip
    action_part = _sealed({
        "schema": PART_SCHEMA, "part": "action", "status": "packaged", "publishable": False, "requires": ["idle"],
        "files": action_files, "anchor": anchor, "notice": "old notice", "job_id": bundle_id,
        "media": {"action": {"video": {"frames": frames, "frame_rate": fps}}},
        "provenance": {"conditioning": [{"path": "x.png", "frame_idx": 0, "binding": "replace", "strength": 1.0,
                                         "sha256": conditioning_sha256}]},
    })  # fmt: skip
    idle_files = {"idle.mp4": _file_record(directory / "idle.mp4", "idle_video")}
    idle_part = _sealed({
        "schema": PART_SCHEMA, "part": "idle", "status": "packaged", "publishable": False, "requires": [],
        "files": idle_files, "anchor": anchor, "notice": "old notice", "job_id": bundle_id, "idle_source": idle_source,
        "loop": {"frames": 48}, "conditioning_anchor": anchor,
    })  # fmt: skip
    write_json_atomic(directory / part_manifest_name("action"), action_part)
    write_json_atomic(directory / part_manifest_name("idle"), idle_part)
    files = {name: {**record, "part": "action"} for name, record in action_files.items()}
    files.update({name: {**record, "part": "idle"} for name, record in idle_files.items()})
    manifest = _sealed({
        "schema": BUNDLE_SCHEMA, "bundle_id": bundle_id, "ready": True, "kind": "action+idle",
        "parts": {"action": {"manifest": part_manifest_name("action"), "manifest_sha256": action_part["manifest_sha256"]},
                  "idle": {"manifest": part_manifest_name("idle"), "manifest_sha256": idle_part["manifest_sha256"]}},
        "files": files, "anchor": anchor, "notice": "old notice",
    })  # fmt: skip
    write_json_atomic(directory / READY_MANIFEST, manifest)
    return directory


def legacy_initial_idle_bundle(published_root: Path, bundle_id: str, *,
                               anchor_bytes: bytes = b"\x89PNG\r\n\x1a\n old upload") -> Path:  # fmt: skip
    """An image-only scene's ``initial-idle`` bundle as a pre-E build published it."""
    directory = Path(published_root) / bundle_id
    directory.mkdir(parents=True)
    (directory / "idle.mp4").write_bytes(b"old idle loop")
    (directory / "anchor.png").write_bytes(anchor_bytes)
    anchor = {"file": "anchor.png", "sha256": hashlib.sha256(anchor_bytes).hexdigest()}
    files_idle = {"idle.mp4": _file_record(directory / "idle.mp4", "idle_video"),
                  "anchor.png": _file_record(directory / "anchor.png", "canonical_anchor")}  # fmt: skip
    idle_part = _sealed({
        "schema": PART_SCHEMA, "part": "idle", "status": "packaged", "publishable": False, "requires": [],
        "files": files_idle, "anchor": anchor, "notice": "old notice", "job_id": bundle_id, "idle_source": "ltx",
        "loop": {"frames": 48}, "conditioning_anchor": anchor,
    })  # fmt: skip
    write_json_atomic(directory / part_manifest_name("idle"), idle_part)
    manifest = _sealed({
        "schema": BUNDLE_SCHEMA, "bundle_id": bundle_id, "ready": True, "kind": "initial-idle",
        "parts": {"idle": {"manifest": part_manifest_name("idle"), "manifest_sha256": idle_part["manifest_sha256"]}},
        "files": {name: {**record, "part": "idle"} for name, record in files_idle.items()},
        "anchor": anchor, "notice": "old notice",
    })  # fmt: skip
    write_json_atomic(directory / READY_MANIFEST, manifest)
    json.loads((directory / READY_MANIFEST).read_text(encoding="ascii"))  # written sealed and readable
    return directory
