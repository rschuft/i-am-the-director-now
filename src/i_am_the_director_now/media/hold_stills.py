"""Where an earlier build's end-frame hold kept each segment's end still (post-S13 H1; superseded by W41).

``<media root>\\holds\\<job id>\\`` holds, for one render an earlier build held, ``end-still.png`` (the image model's
edit normalized to the scene's size) and ``end-state.json`` (the director's sentence, the edit's prompt, seed, model and
timings). W41's keyframe directions write nothing here (their keyframes live under ``<media root>\\keyframes``,
``media/keyframes.py``); an earlier build's stills live exactly as long as their segment's media (the S12 lease/GC
rules decide those): :meth:`HoldStills.prune` removes a folder whose job has neither a published bundle nor staging any
more, and never one of a job in flight. A folder that is not a job's (a klein load's working folder an earlier build
left there) is removed too: nothing works under ``holds`` now (W40 found the runtime's collector deleting such a
folder mid-load, ``FileNotFoundError`` on its ``events.jsonl``; the load's folder lives under ``keyframes\\work`` now).
The stills are never anchors, never published and never served.
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from i_am_the_director_now.media.trees import remove_tree

HOLDS_DIR = "holds"
STILL_FILE = "end-still.png"
RECORD_FILE = "end-state.json"


class HoldStills:
    def __init__(self, media_root: Path) -> None:
        self.media_root = Path(media_root)
        self.root = self.media_root / HOLDS_DIR

    @classmethod
    def for_media(cls, media: Any) -> HoldStills:
        return cls(Path(media.uploads_root).parent)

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
            if not entry.is_dir(follow_symlinks=False):
                continue
            if (self.media_root / "published" / entry.name).is_dir() or (self.media_root / "staging" / entry.name).is_dir():
                continue
            remove_tree(entry.path, root=self.root)
            if not os.path.exists(entry.path):
                removed.append(entry.name)
        return removed
