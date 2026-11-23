"""Where the end-frame hold keeps each segment's end still and end-state sentence (post-S13 H1).

``<media root>\\holds\\<job id>\\`` holds, for one held render:

* ``end-still.png`` - the image model's edit normalized like an upload to the scene's size (``media/anchors.py``
  ``normalize_upload``: metadata-free, cover-cropped, Lanczos): the file the render's end guide names;
* ``end-state.json`` - the director's sentence, the edit's prompt, seed, model and timings, the reference it was
  edited from (by SHA-256) and the still's SHA-256, so a later redo of the segment can reuse it.

The still is never an anchor, never published (it is not part of the bundle) and never served. It lives exactly as
long as its segment's media (the S12 lease/GC rules decide those): :meth:`HoldStills.prune` removes a folder whose
job has neither a published bundle nor staging any more, and never one of a job in flight, so a leased or held
bundle always keeps its still. The image model's raw output and the job files are working files, removed when the
still is stored.
"""

from __future__ import annotations

import json
import os
import re
import shutil
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from i_am_the_director_now.media.anchors import normalize_upload

HOLDS_DIR = "holds"
STILL_FILE = "end-still.png"
RECORD_FILE = "end-state.json"
WORK_DIR = "work"
_JOB_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class HoldStills:
    def __init__(self, media_root: Path) -> None:
        self.media_root = Path(media_root)
        self.root = self.media_root / HOLDS_DIR

    @classmethod
    def for_media(cls, media: Any) -> HoldStills:
        return cls(Path(media.uploads_root).parent)

    def folder(self, job_id: str) -> Path:
        if not _JOB_RE.match(job_id):
            raise ValueError(f"not a job id: {job_id!r}")
        return self.root / job_id

    def work_dir(self, job_id: str) -> Path:
        """An empty working folder for the image model's job (removed when the still is stored)."""
        work = self.folder(job_id) / WORK_DIR
        shutil.rmtree(work, ignore_errors=True)
        return work

    def store(self, job_id: str, edit: Path, width: int, height: int, record: Mapping[str, Any]) -> tuple[Path, str]:
        """Normalize ``edit`` into the job's ``end-still.png``, write its record; return (path, SHA-256)."""
        folder = self.folder(job_id)
        folder.mkdir(parents=True, exist_ok=True)
        still = folder / STILL_FILE
        if still.exists():  # a retried job (same id): the still is made again
            still.unlink()
        image = normalize_upload(edit, still, width=width, height=height)
        data = {**record, "still": {"file": STILL_FILE, "sha256": image.sha256, "width": width, "height": height}}
        tmp = folder / (RECORD_FILE + ".tmp")
        tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, folder / RECORD_FILE)
        shutil.rmtree(folder / WORK_DIR, ignore_errors=True)
        return Path(os.path.realpath(still)), image.sha256

    def discard_work(self, job_id: str) -> None:
        folder = self.folder(job_id)
        shutil.rmtree(folder / WORK_DIR, ignore_errors=True)
        try:
            folder.rmdir()  # only when nothing else is in it
        except OSError:
            pass

    def prune(self, live: Iterable[str]) -> list[str]:
        """Remove the folders of jobs whose media is gone (``live``: job ids to keep); return what was removed."""
        keep = set(live)
        removed: list[str] = []
        try:
            entries = list(os.scandir(self.root))
        except FileNotFoundError:
            return removed
        for entry in entries:
            if entry.name in keep or entry.is_symlink() or getattr(entry, "is_junction", lambda: False)():
                continue
            if not entry.is_dir() or not _JOB_RE.match(entry.name):
                continue
            if (self.media_root / "published" / entry.name).is_dir() or (self.media_root / "staging" / entry.name).is_dir():
                continue
            shutil.rmtree(entry.path, ignore_errors=True)
            if not os.path.exists(entry.path):
                removed.append(entry.name)
        return removed
