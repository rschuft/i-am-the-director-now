"""The release pull request keeps every version place in agreement (``release-please-config.json``).

release-please itself (Node, run on GitHub by ``.github/workflows/release-please.yml``) is not run here: nothing is
downloaded. Instead these tests apply to copies of the files the edits that release-please 17.6.0 (in
release-please-action v5.0.0) makes from this repository's config, and then read the three version places as
``test_components_lock.py`` does:

* the ``python`` release type writes ``project.version`` in ``pyproject.toml`` and ``__version__`` in
  ``src/<project name, "-" as "_">/__init__.py`` (with :data:`PYTHON_VERSION`, release-please's own expression);
* each ``extra-files`` entry of type ``toml`` evaluates its JSONPath on the parsed file, where every value is tagged
  (``{value, start, end}``: a filter compares ``@.<key>.value``), and replaces only the matched value's text.

What this cannot show: GitHub's side (the token's rights, the repository setting that lets Actions open pull
requests). ``uv lock --check`` on such copies was run by hand: it passes when the ``uv.lock`` entry follows
``pyproject.toml``, and fails (it must resolve again) when only ``pyproject.toml`` moves.
"""

from __future__ import annotations

import json
import re
import subprocess
import tomllib
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
CONFIG = json.loads((REPO / "release-please-config.json").read_text(encoding="utf-8"))
MANIFEST = json.loads((REPO / ".release-please-manifest.json").read_text(encoding="utf-8"))
WORKFLOW = REPO / ".github" / "workflows" / "release-please.yml"
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
# release-please 17.6.0 src/updaters/python/python-file-with-version.ts
PYTHON_VERSION = re.compile(r"""(__version__ ?= ?["'])[0-9]+\.[0-9]+\.[0-9]+(?:-\w+)?(["'])""")
# The only JSONPath shape these tests can evaluate: $.<table>[?(@.<key>(.value)==<'text'>)].<key>
FILTERED = re.compile(r"^\$\.(\w+)\[\?\(@\.([\w.]+)\s*===?\s*'([^']*)'\)\]\.(\w+)$")


def _toml_value_line(text: str, header: str, nth: int, key: str, new: str) -> str:
    """``text`` with the string value of ``key`` replaced in the ``nth`` table headed ``header`` (only that text)."""
    starts = [m.start() for m in re.finditer(rf"(?m)^{re.escape(header)}\s*$", text)]
    start = starts[nth]
    following = re.search(r"(?m)^\[", text[start + len(header):])
    end = start + len(header) + following.start() if following else len(text)
    block = text[start:end]
    found = re.search(rf'(?m)^({re.escape(key)} = )"[^"\n]*"', block)
    assert found is not None, f"{key} not in {header} #{nth}"
    block = block[:found.start()] + found.group(1) + json.dumps(new) + block[found.end():]
    return text[:start] + block + text[end:]


def _toml_extra(text: str, jsonpath: str, new: str) -> tuple[str, int]:
    """Apply one ``toml`` extra-file entry; the number of values it changed."""
    shape = FILTERED.fullmatch(jsonpath)
    if shape is None:
        pytest.fail(f"this test cannot evaluate {jsonpath!r}: extend it with release-please's meaning of that path")
    table, key_path, wanted, target = shape.groups()
    data = tomllib.loads(text)
    keys = key_path.split(".")
    if keys[-1] != "value":  # an untagged comparison never matches: release-please compares {value, start, end}
        return text, 0
    hits = [i for i, row in enumerate(data[table]) if _get(row, keys[:-1]) == wanted]
    for i in hits:
        text = _toml_value_line(text, f"[[{table}]]", i, target, new)
    return text, len(hits)


def _get(row: dict, keys: list[str]) -> object:
    for key in keys:
        if not isinstance(row, dict) or key not in row:
            return None
        row = row[key]
    return row


def _released(root: Path, new: str) -> dict[str, str]:
    """What the release pull request makes of the version places, from the config (files copied into ``root``)."""
    package = CONFIG["packages"]["."]
    assert (package.get("release-type") or CONFIG["release-type"]) == "python"
    name = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"]["name"]
    init = Path("src", name.replace("-", "_"), "__init__.py")
    before: dict[str, str] = {}
    for rel in (Path("pyproject.toml"), init, *(Path(e["path"]) for e in package.get("extra-files", ()))):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        before[str(rel)] = (REPO / rel).read_text(encoding="utf-8").replace("\r\n", "\n")
        (root / rel).write_text(before[str(rel)], encoding="utf-8", newline="\n")
    pyproject = root / "pyproject.toml"
    pyproject.write_text(_toml_value_line(pyproject.read_text(encoding="utf-8"), "[project]", 0, "version", new),
                         encoding="utf-8", newline="\n")  # fmt: skip
    text = (root / init).read_text(encoding="utf-8")
    (root / init).write_text(PYTHON_VERSION.sub(rf"\g<1>{new}\g<2>", text, count=1), encoding="utf-8", newline="\n")
    for extra in package.get("extra-files", ()):
        assert isinstance(extra, dict) and extra["type"] == "toml", extra
        path = root / extra["path"]
        changed, count = _toml_extra(path.read_text(encoding="utf-8"), extra["jsonpath"], new)
        assert count == 1, f"{extra['jsonpath']} matches {count} values in {extra['path']}"
        path.write_text(changed, encoding="utf-8", newline="\n")
    return before


def _versions(root: Path) -> tuple[str, str, str]:
    """The three version places, read as ``test_components_lock.py`` reads them."""
    pyproject = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    name = pyproject["project"]["name"]
    init = (root / "src" / name.replace("-", "_") / "__init__.py").read_text(encoding="utf-8")
    (dunder,) = re.findall(r'^__version__ = "([^"]+)"$', init, re.MULTILINE)
    (locked,) = [p for p in tomllib.loads((root / "uv.lock").read_text(encoding="utf-8"))["package"] if p["name"] == name]
    return pyproject["project"]["version"], dunder, locked["version"]


def test_the_release_pull_request_moves_every_version_place_together(tmp_path) -> None:
    current = MANIFEST["."]
    assert _versions(REPO) == (current, current, current)
    major, minor, _ = (int(x) for x in current.split("."))
    new = f"{major}.{minor + 1}.0"
    before = _released(tmp_path, new)
    assert _versions(tmp_path) == (new, new, new)
    for rel, old in before.items():  # one line each, everything else as it was
        lines = (tmp_path / rel).read_text(encoding="utf-8").splitlines()
        changed = [(a, b) for a, b in zip(old.splitlines(), lines, strict=True) if a != b]
        assert len(changed) == 1 and current in changed[0][0] and new in changed[0][1], (rel, changed)


def test_versions_come_from_the_commits_and_start_at_the_current_version() -> None:
    pyproject = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    package = CONFIG["packages"]["."]
    assert MANIFEST == {".": pyproject["version"]}
    assert package["package-name"] == pyproject["name"]
    assert CONFIG["bump-minor-pre-major"] is True and not CONFIG.get("bump-patch-for-minor-pre-major")
    sections = {s["type"]: bool(s.get("hidden")) for s in CONFIG["changelog-sections"]}
    assert sections == {"feat": False, "fix": False, "docs": True, "test": True, "refactor": True, "chore": True}


def test_the_history_starts_at_the_release_setup_commit() -> None:
    """With no release tag yet, release-please reads the commits after ``bootstrap-sha`` (not that one, nor any before
    it), so the first release lists only what came after its own setup."""
    start = CONFIG.get("bootstrap-sha", "")
    assert re.fullmatch(r"[0-9a-f]{40}", start)

    def git(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, check=False,
                              creationflags=NO_WINDOW)  # fmt: skip

    if git("rev-parse", "--is-shallow-repository").stdout.strip() != "false":
        pytest.skip("a shallow clone may not hold the history")
    assert git("cat-file", "-e", f"{start}^{{commit}}").returncode == 0, f"{start} is no commit of this repository"
    setup = git("log", "--diff-filter=A", "--format=%H", "HEAD", "--", "release-please-config.json").stdout.split()
    assert setup, "release-please-config.json has no commit that added it"
    assert git("merge-base", "--is-ancestor", setup[-1], start).returncode == 0  # not before the setup
    assert git("merge-base", "--is-ancestor", start, "HEAD").returncode == 0  # on this history


def test_the_workflow_runs_a_pinned_action_with_the_least_rights() -> None:
    text = WORKFLOW.read_text(encoding="utf-8")
    flow = yaml.safe_load(text)
    assert flow[True] == {"push": {"branches": ["main"]}}  # YAML 1.1 reads the key "on" as True
    assert flow["permissions"] == {}
    (job,) = flow["jobs"].values()
    assert job["permissions"] == {"contents": "write", "pull-requests": "write"}
    uses = [step["uses"] for step in job["steps"] if "uses" in step]
    assert len(uses) == 1 and re.fullmatch(r"googleapis/release-please-action@[0-9a-f]{40}", uses[0])
    assert "secrets." not in text
