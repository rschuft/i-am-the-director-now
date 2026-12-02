"""Install helpers shared by bootstrap/update/doctor: the web build stamp and the update summary."""

import json

import pytest

from i_am_the_director_now import ops


def _web(root, files: dict[str, str]):
    for rel, text in files.items():
        path = root / "web" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root / "web"


def test_web_inputs_are_the_config_files_and_all_of_src_in_ordinal_path_order(tmp_path) -> None:
    web = _web(tmp_path, {"package.json": "{}", "index.html": "<p>", "src/b.ts": "b", "src/App.tsx": "A",
                          "src/api.ts": "a", "src/sub/x.css": "x", "README.md": "not an input",
                          "dist/index.html": "build output"})  # fmt: skip
    names = [p.relative_to(web).as_posix() for p in ops.web_inputs(web)]
    # Ordinal (not culture) order: upper case before lower case, so PowerShell and Python agree.
    assert names == ["index.html", "package.json", "src/App.tsx", "src/api.ts", "src/b.ts", "src/sub/x.css"]


def test_sources_digest_changes_with_content_and_paths_only(tmp_path) -> None:
    web = _web(tmp_path, {"package.json": "{}", "src/main.tsx": "one"})
    first = ops.web_sources_digest(web)
    assert ops.web_sources_digest(web) == first
    (web / "dist").mkdir()
    (web / "dist" / "index.html").write_text("x", encoding="utf-8")
    assert ops.web_sources_digest(web) == first  # build output is not an input
    (web / "src" / "main.tsx").write_text("two", encoding="utf-8")
    assert ops.web_sources_digest(web) != first


def test_stamp_states_missing_current_stale_and_node_change(tmp_path) -> None:
    web = _web(tmp_path, {"package.json": "{}", "src/main.tsx": "one"})
    state = ops.web_build_state(tmp_path)
    assert not state.built and not state.sources_current and state.built_with_node is None
    (web / "dist").mkdir()
    (web / "dist" / "index.html").write_text("x", encoding="utf-8")
    assert not ops.web_build_state(tmp_path).current_for("v24.19.0")  # built, but never stamped
    ops.write_web_stamp(tmp_path, "v24.19.0")
    state = ops.web_build_state(tmp_path)
    assert state.current_for("v24.19.0") and state.current_for(None)
    assert not state.current_for("v24.20.0")  # bootstrap rebuilds after a Node change
    (web / "src" / "main.tsx").write_text("two", encoding="utf-8")
    state = ops.web_build_state(tmp_path)
    assert state.built and not state.sources_current and not state.current_for(None)


def test_a_foreign_or_corrupt_stamp_counts_as_no_stamp(tmp_path) -> None:
    _web(tmp_path, {"package.json": "{}"})
    stamp = ops.web_stamp_file(tmp_path)
    stamp.parent.mkdir(parents=True)
    stamp.write_text("not json", encoding="utf-8")
    assert ops.read_web_stamp(tmp_path) is None
    stamp.write_text(json.dumps({"schema": "other", "sources": "x", "node": "v1"}), encoding="utf-8")
    assert ops.read_web_stamp(tmp_path) is None


def test_web_stamp_cli_check_and_write(tmp_path, monkeypatch) -> None:
    web = _web(tmp_path, {"package.json": "{}", "src/main.tsx": "one", "dist/index.html": "x"})
    monkeypatch.setattr(ops, "repo_root", lambda: tmp_path)
    assert ops.main(["web-stamp", "check", "--node", "v24"]) == 1
    assert ops.main(["web-stamp", "write", "--node", "v24"]) == 0
    assert ops.main(["web-stamp", "check", "--node", "v24"]) == 0
    (web / "dist" / "index.html").unlink()
    assert ops.main(["web-stamp", "check", "--node", "v24"]) == 1


def test_one_node_version_form_and_a_check_without_node_asks_only_whether_to_build(tmp_path) -> None:
    web = _web(tmp_path, {"package.json": "{}", "src/main.tsx": "one", "dist/index.html": "x"})
    stamp = ops.write_web_stamp(tmp_path, "v24.19.0")  # as node --version prints it
    assert stamp["node"] == "24.19.0"
    state = ops.web_build_state(tmp_path)
    assert state.current_for("v24.19.0") and state.current_for("24.19.0") and not state.current_for("24.20.0")
    # --repo names the clone; check without --node: built from the current sources, whatever Node built it.
    assert ops.main(["web-stamp", "check", "--repo", str(tmp_path)]) == 0
    assert ops.main(["web-stamp", "check", "--repo", str(tmp_path), "--node", "v24.20.0"]) == 1
    (web / "src" / "main.tsx").write_text("two", encoding="utf-8")
    assert ops.main(["web-stamp", "check", "--repo", str(tmp_path)]) == 1  # the page must be built: Node is needed
    with pytest.raises(SystemExit):
        ops.main(["web-stamp", "write", "--repo", str(tmp_path)])  # write names the Node that built


def test_change_summary_groups_paths_by_area() -> None:
    paths = ["uv.lock", "models.lock.json", "web/src/App.tsx", "web/package-lock.json",
             "src/i_am_the_director_now/persistence/migrations.py", "src/i_am_the_director_now/server/api.py",
             "scripts/start.ps1", "docs/architecture.html", "README.md", "tests/unit/test_api.py",
             "config/director.system.default.md", "THIRD_PARTY.md", ""]  # fmt: skip
    groups = dict(ops.classify_changes(paths))
    assert groups["Python packages (uv.lock): .venv is re-synced from the new lock"] == ["uv.lock"]
    assert groups["Browser UI sources (web): web\\dist is rebuilt"] == ["web/src/App.tsx", "web/package-lock.json"]
    assert any(k.startswith("Database schema code") for k in groups)
    assert groups["Application code"] == ["src/i_am_the_director_now/server/api.py"]
    assert groups["Documentation"] == ["docs/architecture.html", "README.md"]
    assert groups["Other files"] == ["THIRD_PARTY.md"]
    lines = ops.change_summary(paths)
    assert lines[0].startswith("Python packages") and lines[-1] == "Other files: 1 file(s)"
    assert ops.change_summary([]) == ["No file changes."]
