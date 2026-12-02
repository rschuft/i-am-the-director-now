"""The links a GPU smoke's clone may have to the main checkout's models, checked before anything else runs.

A smoke runs in a clone inside the main checkout and uses the main checkout's downloaded models. The main checkout's
``.local\\models`` also holds ``overrides\\{video,image}\\<model>\\trained`` (LoRAs trained from the user's cast), so a
clone never links a folder that holds one. The layout :func:`check` accepts:

* ``.local`` and ``.local\\models`` are the clone's own ordinary folders;
* ``.local\\models\\downloaded`` is a junction to the main checkout's ``downloaded``;
* ``.local\\models\\bundles.json`` is an ordinary copy of the main checkout's (the app reads there which downloads are
  verified, and cannot use any model without it);
* each folder of ``.local`` the smoke says it needs (``tools``) is a junction to the main checkout's;
* a run about one override may also link that override's own files: each link deeper than
  ``overrides\\<kind>\\<model>``, to the same place in the main checkout. Nothing there is named ``trained``.

Any other link in ``.local``, in ``.local\\models`` or in the overrides is refused. Everything is decided from names
and each link's own target text: nothing a link points to is opened or listed.
"""

from __future__ import annotations

import os
import stat

import guard

_LINK = stat.FILE_ATTRIBUTE_REPARSE_POINT


def _kind(path: str) -> str:
    """What is at ``path`` itself: ``link``, ``folder``, ``file`` or ``missing``."""
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        return "missing"
    if info.st_file_attributes & _LINK:
        return "link"
    return "folder" if stat.S_ISDIR(info.st_mode) else "file"


def _entries(folder: str) -> list[tuple[str, str]]:
    """Each entry of the ordinary ``folder``: its name and what it is itself (``link``, ``folder`` or ``file``)."""
    found = []
    with os.scandir(folder) as entries:
        for entry in entries:
            info = entry.stat(follow_symlinks=False)  # the entry's own record in the listing
            folder_or_file = "folder" if stat.S_ISDIR(info.st_mode) else "file"
            found.append((entry.name, "link" if info.st_file_attributes & _LINK else folder_or_file))
    return sorted(found)


def _target(link: str) -> str:
    """Where ``link`` says it points, as text (empty when it is another kind of special file)."""
    try:
        text = os.readlink(link)
    except OSError:
        return ""
    return os.path.normcase(os.path.normpath(text.removeprefix("\\\\?\\")))


def _how(clone: str, main: str, needs: tuple[str, ...]) -> str:
    places = (os.path.join("models", "downloaded"), *needs)
    links = [f'  mklink /J "{os.path.join(clone, ".local", p)}" "{os.path.join(main, ".local", p)}"' for p in places]
    bundles = os.path.join(".local", "models", "bundles.json")
    return "\n".join((
        "How to set the links up, in a cmd window:",
        '  rmdir "<a wrong link>"   (only this: a recursive delete would delete what the link points to)',
        f'  mkdir "{os.path.join(clone, ".local", "models")}"   (an ordinary folder, unless it is there)',
        *links,
        f'  copy "{os.path.join(main, bundles)}" "{os.path.join(clone, bundles)}"',
        "Link nothing else. Only a run about one override may also link that override's own files: each link deeper "
        "than overrides\\<kind>\\<model>, to the same place in the main checkout, never anything named trained.",
    ))  # fmt: skip


def check(*needs: str, clone: str = guard.CLONE, main: str = guard.MAIN) -> dict[str, str]:
    """The clone's links (place below ``.local`` -> target text), or ``SystemExit`` saying what is wrong and what to do.

    ``needs``: the folders of ``.local``, besides the downloaded models, that this smoke cannot run without.
    """
    clone, main = guard.named(clone), guard.named(main)
    local, models = os.path.join(clone, ".local"), os.path.join(clone, ".local", "models")
    found: dict[str, str] = {}

    def refuse(problem: str) -> None:
        raise SystemExit(f"{problem}\n{_how(clone, main, needs)}")

    def same_place(*parts: str) -> None:
        """The link at ``.local\\<parts>`` must point to the same place in the main checkout."""
        link, wanted = os.path.join(local, *parts), os.path.join(main, ".local", *parts)
        target = _target(link)
        if target != os.path.normcase(wanted):
            refuse(f"{link} points to {target or 'something that is not a folder or a file'}, not to {wanted}.")
        found["\\".join(parts)] = target

    def junction(*parts: str) -> None:
        link = os.path.join(local, *parts)
        if not os.path.isjunction(link):
            refuse(f"{link} is not a junction, and this smoke needs it as one.")
        same_place(*parts)

    def overrides(*parts: str) -> None:
        """Check every link below the ordinary folder ``.local\\<parts>``."""
        for name, kind in _entries(os.path.join(local, *parts)):
            path = os.path.join(local, *parts, name)
            if name.lower() == "trained":
                refuse(f"{path} must not be in a clone, as a link or as a folder: LoRAs trained from the user's cast "
                       "are kept in folders with that name.")
            if kind == "folder":
                overrides(*parts, name)
            elif kind == "link":
                if len(parts) < 4:  # models\overrides\<kind>\<model> is the last place that can hold "trained"
                    refuse(f"{path} is a link. A whole folder of overrides can hold LoRAs trained from the user's "
                           "cast, so it must be an ordinary folder.")
                same_place(*parts, name)

    if clone == main:
        raise SystemExit(f"{clone} is not inside another checkout, so it has no main checkout whose models it can use. "
                         "Run the smoke in a clone inside the main checkout's .local folder.\n"
                         + _how("<clone>", "<main>", needs))  # fmt: skip
    for folder in (local, models):
        kind = _kind(folder)
        if kind != "folder":
            refuse(f"{folder} must be the clone's own ordinary folder, but it is "
                   f"{'missing' if kind == 'missing' else f'a {kind}'}.")
    for name, kind in _entries(local):
        if kind == "link" and name.lower() not in needs:
            refuse(f"{os.path.join(local, name)} is a link, and this smoke does not need it.")
    for name, kind in _entries(models):
        if kind == "link" and name.lower() != "downloaded":
            refuse(f"{os.path.join(models, name)} is a link. In {models} only downloaded may be one: other folders "
                   "can hold LoRAs trained from the user's cast.")
    for place in (("models", "downloaded"), *((name,) for name in needs)):
        junction(*place)
    if _kind(os.path.join(models, "bundles.json")) != "file":
        refuse(f"{os.path.join(models, 'bundles.json')} is missing: without it the app finds no verified models.")
    if _kind(os.path.join(models, "overrides")) == "folder":
        overrides("models", "overrides")
    return found
