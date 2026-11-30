"""W46b: one recursive delete with one link policy (``media/trees.py``): inside its root, never through a link."""

from __future__ import annotations

import _winapi
import ast
import os
from pathlib import Path

import pytest

import i_am_the_director_now
from i_am_the_director_now.media.trees import UnsafePath, remove_tree

PACKAGE = Path(i_am_the_director_now.__file__).parent


def _tree(root: Path) -> Path:
    top = root / "job"
    (top / "a" / "b").mkdir(parents=True)
    (top / "a" / "b" / "frame.png").write_bytes(b"png")
    (top / "record.json").write_text("{}", encoding="utf-8")
    return top


def test_a_tree_inside_its_root_is_removed_and_a_missing_one_is_no_error(tmp_path) -> None:
    root = tmp_path / "media"
    top = _tree(root)
    assert remove_tree(top, root=root) == [] and not top.exists() and root.is_dir()
    assert remove_tree(top, root=root) == []  # already gone
    (root / "one.png").write_bytes(b"x")
    assert remove_tree(root / "one.png", root=root) == [] and not (root / "one.png").exists()


def test_a_link_inside_is_removed_as_a_link_and_its_target_is_never_visited(tmp_path) -> None:
    root, outside = tmp_path / "media", tmp_path / "elsewhere"
    top = _tree(root)
    outside.mkdir()
    (outside / "keep.txt").write_text("not ours", encoding="utf-8")
    _winapi.CreateJunction(str(outside), str(top / "a" / "junction"))
    assert remove_tree(top, root=root) == []
    assert not top.exists() and (outside / "keep.txt").read_text(encoding="utf-8") == "not ours"


def test_a_link_at_the_top_is_refused_and_nothing_outside_the_root_is_touched(tmp_path) -> None:
    root, outside = tmp_path / "media", tmp_path / "elsewhere"
    root.mkdir()
    outside.mkdir()
    (outside / "keep.txt").write_text("not ours", encoding="utf-8")
    _winapi.CreateJunction(str(outside), str(root / "link"))
    errors = remove_tree(root / "link", root=root)
    assert errors and "link" in errors[0] and (root / "link").exists() and (outside / "keep.txt").is_file()
    with pytest.raises(UnsafePath):
        remove_tree(outside, root=root)
    with pytest.raises(UnsafePath):
        remove_tree(root, root=root)  # the root itself is never a tree under it
    with pytest.raises(UnsafePath):
        remove_tree(root / ".." / "elsewhere", root=root)
    assert (outside / "keep.txt").is_file() and root.is_dir()


def test_an_open_file_is_reported_and_the_rest_is_removed(tmp_path) -> None:
    root = tmp_path / "media"
    top = _tree(root)
    with open(top / "record.json", "rb"):
        errors = remove_tree(top, root=root)
    assert errors and all("WinError" in e for e in errors)
    assert not (top / "a").exists() and (top / "record.json").is_file()  # what could go went


def test_the_media_and_storage_modules_delete_trees_only_through_the_helper() -> None:
    """The reclaimer's own removal, the keyframes and end-stills collectors, the starting images and the Storage
    clean-ups: no ``shutil.rmtree`` of their own (the helper is the one link policy)."""
    modules = ["media/gc.py", "media/keyframes.py", "media/hold_stills.py", "imagegen/start_jobs.py",
               "application/storage.py"]  # fmt: skip
    found = {}
    for rel in modules:
        tree = ast.parse((PACKAGE / rel).read_text(encoding="utf-8"))
        calls = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Attribute) and n.attr == "rmtree"]
        if calls:
            found[rel] = calls
    assert found == {}
    assert os.path.isfile(PACKAGE / "media" / "trees.py")
