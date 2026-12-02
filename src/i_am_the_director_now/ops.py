"""Install-time helpers for the PowerShell scripts (stdlib only; never imported by the app).

``python -I -m i_am_the_director_now.ops web-stamp check|write [--node <version>] [--repo <clone>]``
    The browser build stamp. ``web\\dist`` is current when ``index.html`` exists and the stamp
    in ``.local\\cache\\web-build.json`` records the same source digest (every build input:
    path + SHA-256) and, when ``--node`` is given, the same Node version (``v24.19.0`` and
    ``24.19.0`` are the same version). ``check`` exits 0 when current, 1 otherwise; ``write``
    (``--node`` required) records the stamp after a successful build (bootstrap.ps1). Without
    ``--node``, ``check`` asks only whether the page must be built (bootstrap.ps1's prerequisites:
    Node.js is needed then). ``--repo`` names the clone (default: the one holding this code).

``python -I -m i_am_the_director_now.ops changes <old> <new>``
    What an update changed between two commits, in plain lines (update.ps1).

Keeping this logic here, not in PowerShell, gives one implementation the scripts and
``doctor`` share and the unit tests cover.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

WEB_INPUT_FILES = ("package.json", "package-lock.json", "index.html", "vite.config.ts", "tsconfig.json")
WEB_STAMP_SCHEMA = "i-am-the-director-now.web-build.v1"
CREATE_NO_WINDOW = 0x08000000


def repo_root() -> Path:
    from i_am_the_director_now.settings import find_repo_root

    return find_repo_root()


def web_stamp_file(root: Path) -> Path:
    return root / ".local" / "cache" / "web-build.json"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def web_inputs(web: Path) -> list[Path]:
    """Every build input of ``web``: the top-level config files and all of ``src``."""
    files = [web / name for name in WEB_INPUT_FILES if (web / name).is_file()]
    src = web / "src"
    if src.is_dir():
        files += [p for p in src.rglob("*") if p.is_file()]
    return sorted(files, key=lambda p: p.relative_to(web).as_posix())


def web_sources_digest(web: Path) -> str:
    """SHA-256 over ``<sha256>  <relative/posix/path>`` lines of every build input (ordinal order)."""
    lines = [f"{_sha256_file(p)}  {p.relative_to(web).as_posix()}" for p in web_inputs(web)]
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def read_web_stamp(root: Path) -> dict[str, str] | None:
    try:
        data = json.loads(web_stamp_file(root).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("schema") != WEB_STAMP_SCHEMA:
        return None
    return {k: str(data.get(k, "")) for k in ("sources", "node")}


def node_version(text: str | None) -> str | None:
    """One form for a Node.js version: ``node --version`` prints ``v24.19.0``, people write ``24.19.0``."""
    return None if text is None else text.strip().removeprefix("v")


def write_web_stamp(root: Path, node: str) -> dict[str, str]:
    stamp = {"schema": WEB_STAMP_SCHEMA, "sources": web_sources_digest(root / "web"), "node": node_version(node)}
    path = web_stamp_file(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(stamp, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return stamp


@dataclass(frozen=True)
class WebBuildState:
    built: bool  # web/dist/index.html exists
    sources_current: bool  # the stamp's source digest equals the current sources
    built_with_node: str | None  # the Node version recorded at the last build

    def current_for(self, node: str | None) -> bool:
        """Current for bootstrap: built, same sources, and (when known) the same Node version."""
        return self.built and self.sources_current and (node is None or node_version(node) ==
                                                        node_version(self.built_with_node))  # fmt: skip


def web_build_state(root: Path) -> WebBuildState:
    built = (root / "web" / "dist" / "index.html").is_file()
    stamp = read_web_stamp(root)
    current = stamp is not None and stamp["sources"] == web_sources_digest(root / "web")
    return WebBuildState(built, current, stamp["node"] if stamp else None)


# --- update summary ---------------------------------------------------------------------------

# (path prefix or exact path, label); the first match wins, so the specific entries come first.
_CHANGE_RULES: tuple[tuple[str, str], ...] = (
    ("uv.lock", "Python packages (uv.lock): .venv is re-synced from the new lock"),
    ("pyproject.toml", "Python project settings (pyproject.toml)"),
    ("components.lock.toml", "Pinned tools (components.lock.toml: uv, llama.cpp, LTX source, FFmpeg)"),
    ("models.lock.json", "Model pins (models.lock.json): bootstrap -Models fetches the changed files"),
    ("web/", "Browser UI sources (web): web\\dist is rebuilt"),
    ("src/i_am_the_director_now/persistence/migrations.py",
     "Database schema code: a migration runs at the next start, after a backup next to state.sqlite3 "
     "(deleted once the changed database passed its checks: roll back before that start)"),
    ("config/director.system.default.md",
     "Default director prompt (your edited .local\\config\\director.system.md is kept)"),
    ("scripts/", "Scripts (bootstrap/start/update/doctor)"),
    ("src/", "Application code"),
    ("tests/", "Tests"),
    ("docs/", "Documentation"),
    ("README.md", "Documentation"),
)  # fmt: skip


def classify_changes(paths: Iterable[str]) -> list[tuple[str, list[str]]]:
    """Group changed repository paths (POSIX, as ``git diff --name-only`` prints them) by area."""
    groups: dict[str, list[str]] = {}
    for path in paths:
        path = path.strip()
        if not path:
            continue
        label = next(
            (lbl for rule, lbl in _CHANGE_RULES if path == rule or (rule.endswith("/") and path.startswith(rule))),
            "Other files",
        )
        groups.setdefault(label, []).append(path)
    order = {lbl: i for i, (_, lbl) in enumerate(_CHANGE_RULES)}
    return sorted(groups.items(), key=lambda item: order.get(item[0], len(order)))


def change_summary(paths: Sequence[str]) -> list[str]:
    groups = classify_changes(paths)
    if not groups:
        return ["No file changes."]
    return [f"{label}: {len(files)} file(s)" for label, files in groups]


def _git(root: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-C", str(root), *args], capture_output=True, text=True, encoding="utf-8", errors="replace",
        creationflags=CREATE_NO_WINDOW if sys.platform == "win32" else 0, check=True,
    )  # fmt: skip
    return done.stdout


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m i_am_the_director_now.ops")
    commands = parser.add_subparsers(dest="command", required=True)
    stamp = commands.add_parser("web-stamp", help="check or record the web\\dist build stamp")
    stamp.add_argument("action", choices=("check", "write"))
    stamp.add_argument("--node", default=None, help="the Node.js version that builds (node --version); write needs it")
    stamp.add_argument("--repo", type=Path, default=None, help="the clone (default: the one holding this code)")
    changes = commands.add_parser("changes", help="summarize what changed between two commits")
    changes.add_argument("old")
    changes.add_argument("new")
    args = parser.parse_args(argv)

    if args.command == "web-stamp":
        root = args.repo if args.repo is not None else repo_root()
        if args.action == "write":
            if not args.node:
                parser.error("web-stamp write needs --node <version>")
            write_web_stamp(root, args.node)
            return 0
        return 0 if web_build_state(root).current_for(args.node) else 1
    root = repo_root()
    paths = _git(root, "diff", "--name-only", args.old, args.new).splitlines()
    for line in change_summary(paths):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
