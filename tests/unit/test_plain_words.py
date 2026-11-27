"""W4: what reaches the page speaks plain words, never the build's internal slice and test codes.

The review at de5dbc5 found "in the I5 tests", "in the T1 test", "(post-S13 I8)" and bundle ids in the page's text.
Every string literal of the app's code (docstrings aside: they record history) and every line of the page's sources
(comments aside) is scanned for a slice or test code (``S00``-``S15``, ``post-S13``, ``I5``, ``T1``, ``D6``, ``X5``,
``W1``...). Tensor dtypes (``F32``, ``I8``...), the tone statistics' keys (``L05``/``L50``/``L95``) and the adapter's
product name (Licon MSR ``V2``) are words of their own, allowed by name.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CODE = re.compile(r"(?<![A-Za-z0-9_\-./@#])(?:post-S13\b|[A-Z]\d{1,2}[a-z]?)(?![A-Za-z0-9_])")
WORDS = {"F8", "F16", "F32", "F64", "BF16", "I8", "I16", "I32", "I64", "U8", "U16", "U32", "U64", "L05", "L50", "L95",
         "V2"}  # fmt: skip


def _docstrings(tree: ast.AST) -> set[int]:
    out = set()
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and body:
            first = body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                out.add(id(first.value))
    return out


def _codes(text: str) -> list[str]:
    return [m.group(0) for m in CODE.finditer(text) if m.group(0) not in WORDS]


def _without_comments(source: str) -> list[str]:
    """The page source's lines with ``/* */`` and ``//`` comments blanked (strings kept)."""
    source = re.sub(r"/\*.*?\*/", lambda m: re.sub(r"[^\n]", " ", m.group(0)), source, flags=re.S)
    lines = []
    for line in source.splitlines():
        out, quote, i = [], None, 0
        while i < len(line):
            ch = line[i]
            if quote:
                out.append(ch)
                if ch == "\\" and i + 1 < len(line):
                    out.append(line[i + 1])
                    i += 2
                    continue
                if ch == quote:
                    quote = None
            elif ch in "\"'`":
                quote = ch
                out.append(ch)
            elif line.startswith("//", i):
                break
            else:
                out.append(ch)
            i += 1
        lines.append("".join(out))
    return lines


def test_the_scan_finds_the_codes_the_review_found() -> None:
    assert _codes("Experimental: in the I5 tests it kept") == ["I5"]
    assert _codes("renders on the official LTX transformer (post-S13 I8)") == ["post-S13"]  # I8 is also a dtype
    assert _codes("applies it itself (post-S13 F3); the D6 head; W1") == ["post-S13", "F3", "D6", "W1"]
    assert _codes("not passed its measurement (I7).") == ["I7"]
    assert _codes("an int8 weight is I8 [out, in]; Licon MSR V2; the X5 arm") == ["X5"]
    assert _without_comments('const a = "x"; // post-S13 I5: a note') == ['const a = "x"; ']


def test_no_string_of_the_app_names_an_internal_slice_or_test_code() -> None:
    hits = []
    for path in sorted((REPO / "src" / "i_am_the_director_now").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        skip = _docstrings(tree)
        hits += [f"{path.relative_to(REPO)}:{node.lineno}: {code}" for node in ast.walk(tree)
                 if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in skip
                 for code in _codes(node.value)]  # fmt: skip
    assert hits == []


def test_no_line_of_the_page_names_an_internal_slice_or_test_code() -> None:
    hits = []
    for path in sorted((REPO / "web" / "src").rglob("*.ts*")):
        if ".test." in path.name:
            continue
        for n, line in enumerate(_without_comments(path.read_text(encoding="utf-8")), 1):
            hits += [f"{path.relative_to(REPO)}:{n}: {code}" for code in _codes(line)]
    assert hits == []
