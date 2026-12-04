"""W85 (ADR 0011, the Owner on 2026-12-02: "When you are at the cap, stop creating new segments, do not remove the
beginning of the movie."): the scenes are kept until the user deletes them, so no page text, server text or user
document may say that they are kept under a size ceiling or that something was removed to save space."""

from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PHRASES = ("media cap", "media ceiling", "size cap", "to save space", "2 GiB ceiling", "kept under 2 GiB",
           "kept under a 2 GiB", "under pressure", "over_ceiling")  # fmt: skip


def _said_where() -> list[Path]:
    web = [p for p in (REPO / "web" / "src").rglob("*.ts*") if ".test." not in p.name]
    server = list((REPO / "src" / "i_am_the_director_now").rglob("*.py"))
    docs = [REPO / name for name in ("README.md", "USAGE.md", "FEATURES.md")]
    return [*web, *server, *docs]


def test_nothing_says_that_scenes_are_kept_under_a_ceiling() -> None:
    files = _said_where()
    assert len(files) > 100 and all(p.is_file() for p in files)
    hits = []
    for path in files:
        # Whitespace joined, so that a phrase wrapped onto the next line (a document's paragraph) is found too.
        text = " ".join(path.read_text(encoding="utf-8").split())
        hits += [f"{path.relative_to(REPO)}: {phrase}" for phrase in PHRASES if phrase in text]
    assert hits == []
