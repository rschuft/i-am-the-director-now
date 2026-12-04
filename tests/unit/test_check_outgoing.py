"""The check before a push (``scripts/check_outgoing.py``), run on small real Git repositories.

``origin/main`` is a local ref in each repository: no remote is ever named. The words the check looks for are put
together here, as in the script, so a push that changes this file passes the check too.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "check_outgoing.py"
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
PREFIX = "".join(("h", "f", "_"))
BACKSLASHES = "".join(("c:", chr(92), "users"))
SLASHES = "".join(("c:", "/", "users"))
DATA = "".join(("app", "data"))
TOKEN = PREFIX + "Ab1" * 7  # 21 letters and digits
REVIEWED = (PREFIX + "record", PREFIX.upper() + "CACHE", PREFIX.upper() + "ASSET_TENSOR_PREFIX",
            PREFIX.upper() + "LOGIN", PREFIX + "logged_in", "_" + PREFIX + "logged_in", PREFIX.upper() + "HOME",
            PREFIX.upper() + "HUB_CACHE", PREFIX.upper() + "XET_CACHE", PREFIX.upper() + "XET_CHUNK_CACHE_SIZE_BYTES",
            PREFIX.upper() + "HUB_DISABLE_TELEMETRY")  # fmt: skip
ASSET = PREFIX + "asset__"  # ltx-core's packed asset prefix, followed by a file name where it is used
PATTERNS = {"backslashes": BACKSLASHES, "slashes": SLASHES, "data folder": DATA, "prefix": PREFIX + "x",
            "token": TOKEN}  # fmt: skip


def _git(repo: Path, *args: str) -> None:
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=Test", "-c", "user.email=test@example.invalid", *args],
                   env=env, check=True, capture_output=True, creationflags=NO_WINDOW)  # fmt: skip


def _repo(root: Path, pushed: str, outgoing: str) -> Path:
    """A repository whose ``origin/main`` has ``notes.txt`` with ``pushed`` and whose HEAD has it with ``outgoing``."""
    root.mkdir()
    _git(root, "init", "-q")
    for text in (pushed, outgoing):
        (root / "notes.txt").write_bytes(text.encode("utf-8"))
        _git(root, "add", "notes.txt")
        _git(root, "commit", "-q", "--allow-empty", "-m", "one")
        if text is pushed:
            _git(root, "update-ref", "refs/remotes/origin/main", "HEAD")
    return root


def _check(*args: str) -> tuple[int, str]:
    done = subprocess.run([sys.executable, "-I", str(SCRIPT), *args], capture_output=True, check=False,
                          creationflags=NO_WINDOW)  # fmt: skip
    return done.returncode, (done.stdout + done.stderr).decode("utf-8", errors="replace")


def _diff(root: Path, line: str, kind: str) -> Path:
    """A repository whose outgoing diff has ``line`` as a ``kind`` line (added, context or deleted)."""
    with_it, without = f"first\n{line}\nlast\n", "first\nlast\n"
    pushed, outgoing = {"added": (without, with_it), "deleted": (with_it, without),
                        "context": (with_it, with_it.replace("last", "changed"))}[kind]  # fmt: skip
    return _repo(root, pushed, outgoing)


@pytest.mark.parametrize("kind", ["added", "context", "deleted"])
@pytest.mark.parametrize("name", sorted(PATTERNS))
def test_each_pattern_is_found_on_each_kind_of_line_and_its_text_is_never_shown(tmp_path, name, kind) -> None:
    code, said = _check(str(_diff(tmp_path / "repo", f"before {PATTERNS[name]} after", kind)))
    assert code == 1
    assert f"{kind} line of notes.txt" in said
    assert PATTERNS[name].lower() not in said.lower()


@pytest.mark.parametrize("name", ["backslashes", "slashes", "data folder", "prefix"])
def test_upper_case_is_found_too(tmp_path, name) -> None:
    assert _check(str(_diff(tmp_path / "repo", PATTERNS[name].upper(), "added")))[0] == 1


def test_a_token_is_named_as_one_and_shorter_or_split_text_only_as_the_prefix(tmp_path) -> None:
    for name, text, token in (("token", TOKEN, True), ("short", PREFIX + "A" * 19, False),
                              ("split", PREFIX + "A" * 19 + "-" + "A" * 19, False)):  # fmt: skip
        code, said = _check(str(_diff(tmp_path / name, text, "added")))
        assert (code, "shaped like a Hugging Face token" in said) == (1, token), name


@pytest.mark.parametrize("name", REVIEWED)
def test_only_the_reviewed_names_are_allowed_and_only_as_they_are_written(tmp_path, name) -> None:
    code, said = _check(str(_diff(tmp_path / "plain", f"value = {name}(x) + {name}", "added")))
    assert code == 0 and "1 line(s) with only reviewed names" in said
    for case, text in (("beside another", f"{name} = {PREFIX}other"), ("longer", f"{name}s"),
                       ("other case", name.swapcase()), ("inside another", f"my_{name}"),
                       ("beside a token", f"{name} {TOKEN}"), ("a token joined on", f"{name}{TOKEN[len(PREFIX):]}"),
                       ("upper case", name.upper() + "x"), ("lower case", name.lower() + "x")):  # fmt: skip
        code, said = _check(str(_diff(tmp_path / case, text, "added")))
        assert code == 1 and "FOUND" in said, case


def test_the_reviewed_names_as_the_code_writes_them_pass(tmp_path) -> None:
    """#141: the lines beside which ordinary code could not change, each as the code has it (made-up values)."""
    login, logged, hub = PREFIX.upper() + "LOGIN", PREFIX + "logged_in", PREFIX.upper() + "HUB_"
    lines = (f'{login} = r".venv\\Scripts\\hf.exe auth login"', f"    _{logged}: bool | None = None",
             f"        if self._{logged} is None:", f"    if ctx.{logged}():", f"f\"then run {{{login}}}\"",
             f'    env["{hub}DISABLE_TELEMETRY"] = "1"', f'    os.environ["{hub}CACHE"] = str(root / "hub")',
             f'    os.environ["{PREFIX.upper()}XET_CHUNK_CACHE_SIZE_BYTES"] = "0"',
             f"never changes ``{PREFIX.upper()}HOME`` (the token location)")  # fmt: skip
    code, said = _check(str(_diff(tmp_path / "code", "\n".join(lines), "added")))
    assert code == 0 and f"{len(lines)} line(s) with only reviewed names" in said, said
    code, said = _check(str(_diff(tmp_path / "token", f'{login} = "{TOKEN}"  # {logged}', "added")))
    assert code == 1 and "shaped like a Hugging Face token" in said and TOKEN.lower() not in said.lower()


def test_the_asset_prefix_is_allowed_before_a_file_name_and_nothing_else_beside_it(tmp_path) -> None:
    for case, text in (("value", f'PREFIX = "{ASSET}"'), ("file", f"its ``{ASSET}processor_config.json`` tensor"),
                       ("both names", f"{ASSET}x == {REVIEWED[2]}")):  # fmt: skip
        code, said = _check(str(_diff(tmp_path / case, text, "added")))
        assert code == 0 and "1 line(s)" in said, case
    for case, text in (("other case", ASSET.upper()), ("inside another", f"my_{ASSET}"),
                       ("one underscore", PREFIX + "asset_x"), ("beside the prefix", f"{ASSET} {PREFIX}x"),
                       ("after it", f"{ASSET}{PREFIX}x"), ("beside a token", f"{ASSET}x {TOKEN}"),
                       ("a token after it", f"{ASSET}{TOKEN}"),
                       ("beside the constant", f"{REVIEWED[2]} = {PREFIX}other")):  # fmt: skip
        code, said = _check(str(_diff(tmp_path / f"bad {case}", text, "added")))
        assert code == 1 and "FOUND" in said, case
    code, said = _check(str(_diff(tmp_path / "token", f"{ASSET}x {TOKEN}", "added")))
    assert "shaped like a Hugging Face token" in said and TOKEN.lower() not in said.lower()


def test_a_file_name_in_the_diff_is_checked_and_hidden(tmp_path) -> None:
    root = _repo(tmp_path / "repo", "one\n", "two\n")
    name = f"{DATA}-notes.txt"
    (root / name).write_text("plain\n", encoding="utf-8")
    _git(root, "add", name)
    _git(root, "commit", "-q", "-m", "two")
    code, said = _check(str(root))
    assert code == 1 and "a header line of ***-notes.txt" in said and DATA not in said.lower()


def test_a_clean_diff_passes(tmp_path) -> None:
    code, said = _check(str(_repo(tmp_path / "repo", "one\n", "half_open = the Users folder, the app's data\n")))
    assert code == 0 and "0 line(s)" in said


def test_an_empty_diff_fails(tmp_path) -> None:
    code, said = _check(str(_repo(tmp_path / "repo", "same\n", "same\n")))
    assert code == 1 and "empty" in said


def test_it_fails_when_git_fails_or_no_clone_is_named(tmp_path) -> None:
    root = tmp_path / "no-origin"
    root.mkdir()
    _git(root, "init", "-q")
    assert _check(str(root))[0] == 1  # a repository without origin/main or a commit
    assert _check(str(tmp_path / "missing"))[0] == 1
    assert _check()[0] == 1


@pytest.fixture
def script():
    spec = importlib.util.spec_from_file_location("check_outgoing_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_git_that_stops_halfway_fails_the_check_whatever_it_printed(script, monkeypatch, capsys) -> None:
    """Part of a diff can look clean: only Git's own exit code says that it is all there."""
    for code, expected in ((0, 0), (128, 1)):
        done = subprocess.CompletedProcess([], code, b"diff --git a/x b/x\n+clean\n", b"fatal: " + DATA.encode())
        monkeypatch.setattr(script.subprocess, "run", lambda *args, done=done, **options: done)
        assert script.main(["some clone"]) == expected
    assert DATA not in capsys.readouterr().out


def test_git_runs_without_a_window_and_a_git_that_does_not_start_fails_the_check(script, monkeypatch, capsys) -> None:
    started: list[dict] = []

    def run(args, **options):  # noqa: ANN001, ANN003, ANN202
        started.append(options)
        raise FileNotFoundError("no git")

    monkeypatch.setattr(script.subprocess, "run", run)
    assert script.main(["some clone"]) == 1 and "git did not start" in capsys.readouterr().out
    assert [options["creationflags"] for options in started] == [subprocess.CREATE_NO_WINDOW]
