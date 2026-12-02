"""Where keyframe directions keep their end keyframes, the pictures made for them and the video-model previews.

``<media root>\\keyframes\\`` (post-S13 W41) holds:

* ``drafts\\<k_id>\\keyframe.png`` + ``keyframe.json`` - a keyframe the user set (by an image-model edit, Generate,
  an upload, a frame of a segment or of a preview), normalized like an upload to the scene's size
  (``media/anchors.py`` ``normalize_upload``: metadata-free, cover-cropped, Lanczos), with how it was made. W86 (ADR
  0033): a draft is kept while a storyboard row holds it (a scene's or the next new scene's: its starting picture, a
  beat's pictures, the end-picture place) or a direction record that was not made into a segment names it (in any
  scene); otherwise the media collector removes it.
* ``<job id>\\keyframe.png`` + ``keyframe.json`` - the keyframe a render was guided by, copied there when the render
  starts (its record names the request's source and hashes). It lives exactly as long as its segment's media (the S12
  lease and GC rules decide those): :meth:`KeyframeFiles.prune_jobs` removes a
  folder whose job has neither a published bundle nor staging any more, and never one of a job in flight.
* ``previews\\<p_id>\\preview.mp4`` - an unheld render of a typed action from the real start, never published; kept
  until the direction is submitted or discarded (and never past a scene change or the app's stop).
* ``work\\<id>\\`` - the image model's job files of one edit or load (removed when it ends). An in-flight work folder
  is registered (:meth:`work_dir`) and never removed by a prune (W40 found an earlier prune deleting an in-flight
  klein folder that was not a live job's).

None of these files is ever an anchor, a reference or part of a published bundle.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import threading
import time
import uuid
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from i_am_the_director_now.domain.user_error import UserError
from i_am_the_director_now.media.anchors import normalize_upload, sha256_file
from i_am_the_director_now.media.trees import remove_tree
from i_am_the_director_now.safe_paths import inside

KEYFRAMES_DIR = "keyframes"
DRAFTS, PREVIEWS, WORK = "drafts", "previews", "work"
FILE = "keyframe.png"
RECORD = "keyframe.json"
PREVIEW_FILE = "preview.mp4"
# The four ways to set a keyframe, and a frame picked from a video-model preview; W42: a storyboard's starting picture
# (the next new scene's first frame, cut as its opening will be) is kept as a draft too.
EDIT, GENERATE, UPLOAD, FRAME, PREVIEW_FRAME = "edit", "generate", "upload", "frame", "preview-frame"
START = "start"
SOURCES = (EDIT, GENERATE, UPLOAD, FRAME, PREVIEW_FRAME, START)
SOURCE_LABELS = {EDIT: "edited with the image model", GENERATE: "generated with the image model", UPLOAD: "uploaded",
                 FRAME: "a frame of a segment", PREVIEW_FRAME: "a frame of a video-model preview",
                 START: "the starting picture"}  # fmt: skip
_DRAFT_RE = re.compile(r"k_[0-9a-f]{12}")
_PREVIEW_RE = re.compile(r"p_[0-9a-f]{12}")
_WORK_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")
_JOB_RE = re.compile(r"e\d{4,}-r\d{6,}-[A-Za-z0-9_-]{1,40}", re.ASCII)


GONE = "that end picture is gone: set it again"


class KeyframeMissing(UserError):
    """A keyframe file is gone or no longer matches its SHA-256."""


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def is_draft_id(value: Any) -> bool:
    return isinstance(value, str) and bool(_DRAFT_RE.fullmatch(value))


def is_preview_id(value: Any) -> bool:
    return isinstance(value, str) and bool(_PREVIEW_RE.fullmatch(value))


def is_job_id(value: Any) -> bool:
    return isinstance(value, str) and bool(_JOB_RE.fullmatch(value))


class KeyframeFiles:
    def __init__(self, media_root: Path) -> None:
        self.media_root = Path(media_root)
        self.root = self.media_root / KEYFRAMES_DIR
        self._lock = threading.Lock()
        self._busy: set[str] = set()  # work folders in flight (never pruned)
        # W46b: drafts stored but not yet taken up by the runtime or a storyboard (never pruned until :meth:`adopted`):
        # the collector runs after the reclaimer's removals, beside a draft being made.
        self._fresh: set[str] = set()

    @classmethod
    def for_media(cls, media: Any) -> KeyframeFiles:
        return cls(Path(media.uploads_root).parent)

    # -- paths ---------------------------------------------------------------------------------------

    def rel(self, path: Path) -> str:
        """``path`` relative to the media root, with forward slashes (what records keep)."""
        return Path(os.path.relpath(path, self.media_root)).as_posix()

    def path(self, rel: str) -> Path:
        """A record's file under the keyframes folder (refused: anything else)."""
        top, _, names = rel.partition("/") if isinstance(rel, str) else ("", "", "")
        path = inside(self.root, *names.split("/")) if top == KEYFRAMES_DIR else None
        if path is None:
            raise KeyframeMissing(GONE)
        return path

    def draft_dir(self, draft_id: str) -> Path:
        if not is_draft_id(draft_id):
            raise KeyframeMissing(GONE)
        return self.root / DRAFTS / draft_id

    def job_dir(self, job_id: str) -> Path:
        if not is_job_id(job_id):
            raise ValueError(f"not a job id: {job_id!r}")
        return self.root / job_id

    def preview_dir(self, preview_id: str) -> Path:
        if not is_preview_id(preview_id):
            raise KeyframeMissing("that preview is gone: preview again")
        return self.root / PREVIEWS / preview_id

    # -- work folders ---------------------------------------------------------------------------------

    def work_dir(self, work_id: str) -> Path:
        """An empty working folder for one image-model job, registered in flight until :meth:`discard_work`."""
        if not _WORK_RE.fullmatch(work_id):
            raise ValueError(f"not a work id: {work_id!r}")
        with self._lock:
            self._busy.add(work_id)
        work = self.root / WORK / work_id
        remove_tree(work, root=self.root)
        return work

    def discard_work(self, work_id: str) -> None:
        remove_tree(self.root / WORK / work_id, root=self.root)
        with self._lock:
            self._busy.discard(work_id)

    def busy(self) -> set[str]:
        with self._lock:
            return set(self._busy)

    # -- drafts ---------------------------------------------------------------------------------------

    def store_draft(self, picture: Path, width: int, height: int, made: Mapping[str, Any], *,
                    source: str) -> dict[str, Any]:  # fmt: skip
        """Normalize ``picture`` to ``width`` x ``height`` as a new draft; return its record (:meth:`draft`)."""
        if source not in SOURCES:
            raise ValueError(f"a keyframe source is one of {', '.join(SOURCES)}")
        draft_id = new_id("k")
        folder = self.draft_dir(draft_id)
        with self._lock:
            self._fresh.add(draft_id)  # the caller calls adopted() once it holds the draft
        folder.mkdir(parents=True, exist_ok=False)
        try:
            image = normalize_upload(picture, folder / FILE, width=width, height=height)
            record = {"id": draft_id, "source": source, "file": self.rel(folder / FILE), "sha256": image.sha256,
                      "width": width, "height": height, "made": dict(made), "at": time.time()}  # fmt: skip
            _write_json(folder / RECORD, record)
        except BaseException:
            remove_tree(folder, root=self.root)
            self.adopted(draft_id)
            raise
        return record

    def adopted(self, draft_id: str) -> None:
        """The caller holds the draft :meth:`store_draft` made (its own keep rules apply to it from now on)."""
        with self._lock:
            self._fresh.discard(draft_id)

    def fresh(self) -> set[str]:
        """The drafts stored and not yet adopted (W86: the collector reads them before what holds the others)."""
        with self._lock:
            return set(self._fresh)

    def draft(self, draft_id: str) -> dict[str, Any]:
        """A draft's record, its file verified (raises :class:`KeyframeMissing`)."""
        folder = self.draft_dir(draft_id)
        try:
            record = json.loads((folder / RECORD).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raise KeyframeMissing(GONE) from None
        self.verify(record)
        return record

    def verify(self, request: Mapping[str, Any]) -> Path:
        """The file a keyframe request names, checked against its SHA-256."""
        path = self.path(str(request.get("file")))
        try:
            ok = sha256_file(path) == request.get("sha256")
        except OSError:
            raise KeyframeMissing("the end picture's file is missing") from None
        if not ok:
            raise KeyframeMissing("the end picture's file changed")
        return path

    def discard_draft(self, draft_id: str) -> bool:
        folder = self.draft_dir(draft_id)
        if not folder.is_dir():
            return False
        remove_tree(folder, root=self.root)
        return not folder.exists()

    def drafts(self) -> list[str]:
        return _children(self.root / DRAFTS, is_draft_id)

    def prune_drafts(self, keep: Iterable[str]) -> list[str]:
        """Remove every draft not in ``keep``; return what was removed."""
        with self._lock:
            kept = set(keep) | self._fresh
        return [d for d in self.drafts() if d not in kept and self.discard_draft(d)]

    # -- a render's keyframe ----------------------------------------------------------------------------

    def bind(self, job_id: str, request: Mapping[str, Any]) -> tuple[Path, str]:
        """Copy the request's verified picture into the job's folder with its record; return (path, SHA-256)."""
        source = self.verify(request)
        folder = self.job_dir(job_id)
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / FILE
        if source.resolve() != target.resolve():
            tmp = folder / (FILE + ".partial")
            shutil.copyfile(source, tmp)
            os.replace(tmp, target)
        sha = sha256_file(target)
        if sha != request.get("sha256"):
            raise KeyframeMissing("the end picture's file changed while it was copied")
        _write_json(folder / RECORD, {**{k: v for k, v in request.items() if k != "file"}, "job_id": job_id,
                                      "file": self.rel(target), "from_file": request.get("file")})  # fmt: skip
        return Path(os.path.realpath(target)), sha

    def job_file(self, job_id: str) -> Path | None:
        path = self.job_dir(job_id) / FILE
        return path if path.is_file() else None

    def prune_jobs(self, live: Iterable[str]) -> list[str]:
        """Remove the folders of jobs whose media is gone (``live``: job ids to keep); return what was removed."""
        keep = set(live)
        removed: list[str] = []
        for name in _children(self.root, is_job_id):
            if name in keep:
                continue
            if (self.media_root / "published" / name).is_dir() or (self.media_root / "staging" / name).is_dir():
                continue
            remove_tree(self.root / name, root=self.root)
            if not (self.root / name).exists():
                removed.append(name)
        return removed

    # -- previews ---------------------------------------------------------------------------------------

    def previews(self) -> list[str]:
        return _children(self.root / PREVIEWS, is_preview_id)

    def discard_preview(self, preview_id: str) -> bool:
        folder = self.preview_dir(preview_id)
        remove_tree(folder, root=self.root)
        return not folder.exists()

    def prune_previews(self, keep: Iterable[str]) -> list[str]:
        kept = set(keep)
        return [p for p in self.previews() if p not in kept and self.discard_preview(p)]

    def prune_work(self) -> list[str]:
        """Leftover work folders (a crash mid-job); never one in flight."""
        busy = self.busy()
        removed = []
        for name in _children(self.root / WORK, lambda n: bool(_WORK_RE.fullmatch(n))):
            if name in busy:
                continue
            remove_tree(self.root / WORK / name, root=self.root)
            removed.append(name)
        return removed


def _children(folder: Path, accept: Any) -> list[str]:
    """Real sub-folders of ``folder`` whose name ``accept`` takes (never a link or junction)."""
    try:
        entries = list(os.scandir(folder))
    except OSError:
        return []
    out = []
    for entry in entries:
        if entry.is_symlink() or getattr(entry, "is_junction", lambda: False)():
            continue
        if entry.is_dir(follow_symlinks=False) and accept(entry.name):
            out.append(entry.name)
    return sorted(out)


def _write_json(path: Path, data: Mapping[str, Any]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)
