"""The revision phases the page names are the server's (W46b, architecture review "Smaller observations").

The page keeps its phase lists as module constants (its status line, the queue count, the delete links, the progress
line, the parts strip and the history read them synchronously), so they are not served; this test pins every one of
them to ``domain.types.Phase``: a phase added, renamed or made terminal on one side fails here until the other follows.
"""

from __future__ import annotations

import re
from pathlib import Path

from i_am_the_director_now.domain.types import TERMINAL_PHASES, Phase

WEB = Path(__file__).resolve().parents[2] / "web" / "src"
ALL = {str(p) for p in Phase}
OPEN = {str(p) for p in Phase if p not in TERMINAL_PHASES}


def _source(name: str) -> str:
    return (WEB / name).read_text(encoding="utf-8")


def _set(text: str, name: str) -> set[str]:
    """The string literals of ``<name> = new Set([...])``."""
    match = re.search(rf"\b{name}\s*=\s*new Set\(\[([^\]]*)\]\)", text)
    assert match, name
    return set(re.findall(r'"([^"]+)"', match.group(1)))


def _record_keys(text: str, name: str) -> set[str]:
    """The keys of ``const <name>: Record<string, ...> = { key: ..., ... };``."""
    match = re.search(rf"\b{name}\s*:\s*Record<string,[^>]*>\s*=\s*\{{(.*?)\n\}};", text, re.S)
    assert match, name
    return set(re.findall(r"^\s*([a-z_]+)\s*:", match.group(1), re.M))


def test_the_open_phase_lists_of_the_page_are_the_non_terminal_phases() -> None:
    assert _set(_source("model.ts"), "OPEN_STATUSES") == OPEN
    assert _set(_source("deleteRules.ts"), "OPEN") == OPEN
    assert _set(_source("progress.ts"), "OPEN") == OPEN
    assert _set(_source("Scenes.tsx"), "DIRECTING") <= OPEN


def test_the_page_maps_every_phase_and_no_other() -> None:
    assert _record_keys(_source("partRules.ts"), "OPEN") == ALL  # a part's state per revision phase
    assert _record_keys(_source("Scenes.tsx"), "STATUS_TEXT") == ALL  # the history's word per phase

