"""Removing a folder tree the app wrote: one helper, one link policy (W46b).

Every recursive delete under the media root, the starting images' folder and the Storage tab's clean-ups goes through
:func:`remove_tree`, the reclaimer's removal (S12) made the one implementation:

* it stays inside ``root``: the tree is a path strictly under ``root`` (compared after resolving both, so a ``..`` or a
  redirected parent cannot point it elsewhere); anything else is :class:`UnsafePath`, a defect of the caller, and
  nothing is touched;
* it never follows a link: a link (a symlink or a junction) at the top is refused and reported, nothing removed; a
  link inside the tree is removed as a link, its target never visited;
* it never stops on the first failure: what could not be removed (an open Windows handle, say) is returned as plain
  error text, and everything else is removed. A tree that is already gone is no error.
"""

from __future__ import annotations

import os
from pathlib import Path


class UnsafePath(RuntimeError):
    """A path the app must not remove (outside the root it names, or a link)."""


def _error(exc: OSError) -> str:
    return f"{type(exc).__name__} (WinError {getattr(exc, 'winerror', None)})"


def is_link(path: str | os.PathLike[str]) -> bool:
    """A symlink or a junction (``os.path.islink`` misses junctions)."""
    return os.path.islink(path) or Path(path).is_junction()


def remove_tree(path: str | os.PathLike[str], *, root: str | os.PathLike[str]) -> list[str]:
    """Remove ``path`` (a folder tree or one file) under ``root``; returns what could not be removed (empty: all of it,
    or nothing was there). Raises :class:`UnsafePath` when ``path`` is not strictly inside ``root``."""
    top = Path(path)
    base = Path(os.path.realpath(root))
    if top.name in ("", ".", ".."):
        raise UnsafePath(f"{top} names no entry under {base}")
    if is_link(top):
        return [f"{top.name} is a link: never followed or removed here"]
    real = Path(os.path.realpath(top))
    if real == base or not real.is_relative_to(base):
        raise UnsafePath(f"{top} is not inside {base}")
    errors: list[str] = []
    if not os.path.lexists(top):
        return errors
    if not os.path.isdir(top):
        try:
            top.unlink()
        except FileNotFoundError:
            pass
        except OSError as exc:
            errors.append(_error(exc))
        return errors

    def remove_dir(directory: str) -> None:
        try:
            with os.scandir(directory) as entries:
                children = list(entries)
        except FileNotFoundError:
            return
        except OSError as exc:
            errors.append(_error(exc))
            return
        for entry in children:
            try:
                if entry.is_junction() or (entry.is_symlink() and entry.is_dir()):
                    os.rmdir(entry.path)  # removes the link itself
                elif entry.is_symlink():
                    os.unlink(entry.path)
                elif entry.is_dir(follow_symlinks=False):
                    remove_dir(entry.path)
                else:
                    os.unlink(entry.path)
            except FileNotFoundError:
                continue
            except OSError as exc:
                errors.append(_error(exc))
        try:
            os.rmdir(directory)
        except FileNotFoundError:
            pass
        except OSError as exc:
            errors.append(_error(exc))

    remove_dir(str(top))
    return errors
