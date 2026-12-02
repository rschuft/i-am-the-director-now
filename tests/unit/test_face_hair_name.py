"""One name for a subject's switch on every user-facing place: "Face & hair" (the Owner: "I can specify Subject for
reference images, but not Face & Hair.").

The switch was "Face only" on the reference cards and in help texts, while training calls the same idea "Face and hair
only". Every string literal of the app's code (docstrings aside: they record history), every line of the page's sources
(comments aside) and the user docs (README, USAGE, FEATURES) are scanned for "Face only". The director's own instructions (``steering/``: the
system prompt's request text the model reads) keep their words: changing them changes what the director is asked,
which this rename does not. Neither do the migrations' descriptions, which each database keeps in its migration
history as written. The field, the API keys and the record keys stay ``face_only``.
"""

from __future__ import annotations

import ast

from .test_plain_words import REPO, _docstrings, _without_comments

OLD = "Face only"
MODEL_FACING = ("steering",)  # the director's request texts: what the model reads, not the page
RECORDS = ("persistence/migrations.py",)  # each database's migration history keeps these descriptions as written
USER_DOCS = ("README.md", "USAGE.md", "FEATURES.md")


def test_no_string_of_the_app_says_face_only() -> None:
    hits = []
    src = REPO / "src" / "i_am_the_director_now"
    for path in sorted(src.rglob("*.py")):
        if path.relative_to(src).parts[0] in MODEL_FACING or path.relative_to(src).as_posix() in RECORDS:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        skip = _docstrings(tree)
        hits += [f"{path.relative_to(REPO)}:{node.lineno}" for node in ast.walk(tree)
                 if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in skip
                 and OLD.casefold() in node.value.casefold()]  # fmt: skip
    assert hits == []


def test_no_line_of_the_page_or_the_user_docs_says_face_only() -> None:
    hits = []
    for path in sorted((REPO / "web" / "src").rglob("*.ts*")):
        if ".test." in path.name:
            continue
        for n, line in enumerate(_without_comments(path.read_text(encoding="utf-8")), 1):
            if OLD.casefold() in line.casefold():
                hits.append(f"{path.relative_to(REPO)}:{n}")
    for name in USER_DOCS:
        lines = (REPO / name).read_text(encoding="utf-8").splitlines()
        hits += [f"{name}:{n}" for n, line in enumerate(lines, 1) if OLD.casefold() in line.casefold()]
    assert hits == []


def test_the_page_and_the_server_use_the_same_name() -> None:
    import i_am_the_director_now.domain.references as refs

    rules = (REPO / "web" / "src" / "personRules.ts").read_text(encoding="utf-8")
    assert refs.FACE_HAIR == "Face & hair" and f'export const FACE_HAIR = "{refs.FACE_HAIR}";' in rules
