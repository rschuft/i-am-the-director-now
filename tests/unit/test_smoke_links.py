"""Which links a GPU smoke's clone may have (``tests/windows_gpu/smoke_links.py``).

Every checkout here is a temporary folder, and every junction points into the same temporary folder. No smoke is run:
the last test loads each smoke in a child process where the app cannot be imported and the check is a stand-in that
ends the process.
"""

from __future__ import annotations

import _winapi
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1] / "windows_gpu"
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
SMOKES = ("close_inflight_smoke", "continue_smoke", "gpu_owner_smoke", "keyframe_smoke", "storyboard_pictures_smoke", "storyboard_smoke",
          "supersede_smoke")  # fmt: skip
VIDEO = ("models", "overrides", "video")
MODEL = (*VIDEO, "ltx-2.5")


def _load(name: str, file: Path, place: Path) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__file__ = str(place / "tests" / "windows_gpu" / file.name)
    exec(compile(file.read_bytes(), str(file), "exec"), module.__dict__)  # noqa: S102 - this checkout's own file
    return module


@pytest.fixture
def smoke_links(monkeypatch):
    """The check, as it is in a clone at a made-up place (the tests name their own folders)."""
    place = Path(r"X:\made-up\app\.local\work\slice\clone")
    monkeypatch.setitem(sys.modules, "guard", _load("guard", HERE / "guard.py", place))
    return _load("smoke_links_under_test", HERE / "smoke_links.py", place)


class Site:
    """A main checkout and a clone inside it, in a temporary folder, with the layout the check accepts."""

    def __init__(self, root: Path) -> None:
        self.links: list[Path] = []
        self.main = root / "app"
        self.clone = self.main / ".local" / "work" / "slice" / "clone"
        for parts in (("models", "downloaded", "video"), (*MODEL, "transformer"), (*MODEL, "lora", "style"),
                      (*MODEL, "trained", "actor-1"), ("tools", "llama"), ("upstream",), ("data",), ("models", "lora")):
            self.in_main(*parts).mkdir(parents=True)
        self.in_main("models", "bundles.json").write_text("{}", encoding="utf-8")
        self.in_clone("models").mkdir(parents=True)
        self.in_clone("models", "bundles.json").write_text("{}", encoding="utf-8")
        self.link("models", "downloaded")
        self.link("tools")

    def in_main(self, *parts: str) -> Path:
        return self.main.joinpath(".local", *parts)

    def in_clone(self, *parts: str) -> Path:
        return self.clone.joinpath(".local", *parts)

    def link(self, *parts: str, to: Path | None = None) -> Path:
        """A junction in the clone's ``.local``, by default to the same place in the main checkout."""
        link = self.in_clone(*parts)
        link.parent.mkdir(parents=True, exist_ok=True)
        _winapi.CreateJunction(str(to or self.in_main(*parts)), str(link))
        self.links.append(link)
        return link

    def unlink(self, *parts: str) -> Path:
        link = self.in_clone(*parts)
        os.rmdir(link)  # the junction itself, never what it points to
        self.links.remove(link)
        return link

    def move_behind_a_link(self, folder: Path, name: str) -> Path:
        """Replace ``folder`` by a junction to the same content, kept elsewhere in the temporary folder."""
        kept = self.main.parent / name
        os.rename(folder, kept)
        self.links = [kept / link.relative_to(folder) if link.is_relative_to(folder) else link for link in self.links]
        _winapi.CreateJunction(str(kept), str(folder))
        self.links.append(folder)
        return folder


@pytest.fixture
def site(tmp_path):
    made = Site(tmp_path)
    yield made
    for link in reversed(made.links):
        assert os.path.isjunction(link)
        os.rmdir(link)


@pytest.fixture
def check(smoke_links, site, monkeypatch):
    """Run the check on the site, and fail if it looks at anything a link points to."""

    def run(*needs: str) -> dict[str, str]:
        links = [os.path.normcase(link) for link in site.links]
        seen: list[str] = []

        def watched(real):  # noqa: ANN001, ANN202
            def call(path, *args, **options):  # noqa: ANN001, ANN002, ANN003, ANN202
                seen.append(os.path.normcase(os.fspath(path)) + ("\\" if real is scandir else ""))
                return real(path, *args, **options)

            return call

        scandir = os.scandir
        with monkeypatch.context() as patch:
            for name in ("scandir", "listdir", "stat", "lstat", "readlink", "open"):
                patch.setattr(os, name, watched(getattr(os, name)))
            try:
                return smoke_links.check(*needs, clone=str(site.clone), main=str(site.main))
            finally:
                patch.undo()
                assert seen and not [p for p in seen if any(p.startswith(link + "\\") for link in links)]

    return run


def _refused(check, *needs: str) -> tuple[str, str]:  # noqa: ANN001
    """What the check says: its first line (what is wrong, the place first) and the rest (what to do)."""
    with pytest.raises(SystemExit) as stopped:
        check(*needs)
    problem, _, how = str(stopped.value).partition("\n")
    return problem, how


def _names(problem: str, place: Path) -> bool:
    return problem.lower().startswith(str(place).lower() + " ")


def test_the_safe_layout_is_accepted(site, check) -> None:
    assert check("tools") == {"models\\downloaded": str(site.in_main("models", "downloaded")).lower(),
                              "tools": str(site.in_main("tools")).lower()}  # fmt: skip


def test_only_names_decide_so_links_whose_targets_are_gone_are_accepted_too(site, check) -> None:
    (site.in_main("models", "downloaded", "video")).rmdir()
    (site.in_main("models", "downloaded")).rmdir()
    (site.in_main("tools", "llama")).rmdir()
    (site.in_main("tools")).rmdir()
    assert set(check("tools")) == {"models\\downloaded", "tools"}


def test_one_overrides_own_files_may_be_linked(site, check) -> None:
    site.link(*MODEL, "transformer")
    site.link(*MODEL, "lora", "style")
    (site.in_clone(*MODEL, "text_encoder")).mkdir()
    assert set(check("tools")) == {"models\\downloaded", "tools", "models\\overrides\\video\\ltx-2.5\\transformer",
                                   "models\\overrides\\video\\ltx-2.5\\lora\\style"}  # fmt: skip


@pytest.mark.parametrize("parts", [("models", "overrides"), VIDEO, MODEL], ids=lambda parts: parts[-1])
def test_a_link_to_a_folder_of_overrides_that_holds_trained_loras_is_refused(site, check, parts) -> None:
    link = site.link(*parts)
    problem, how = _refused(check, "tools")
    assert _names(problem, link) and "trained" in problem
    assert str(site.in_main("models", "downloaded")).lower() in how.lower()


def test_a_link_for_the_whole_models_folder_is_refused(site, check) -> None:
    site.unlink("models", "downloaded")
    site.in_clone("models", "bundles.json").unlink()
    site.in_clone("models").rmdir()
    link = site.link("models")  # what the smokes once asked for
    problem, how = _refused(check, "tools")
    assert _names(problem, link)
    for place in (("models", "downloaded"), ("tools",)):
        command = f'mklink /j "{site.in_clone(*place)}" "{site.in_main(*place)}"'
        assert command.lower() in how.lower()


@pytest.mark.parametrize("parts", [(), ("models",)], ids=["local", "models"])
def test_the_clones_own_folders_are_never_links_wherever_they_point(site, check, parts) -> None:
    link = site.move_behind_a_link(site.in_clone(*parts), "kept")  # everything behind the link is as it should be
    problem, _ = _refused(check, "tools")
    assert _names(problem, link) and "a link" in problem


@pytest.mark.parametrize("linked", [True, False], ids=["a link", "an ordinary folder that holds a link"])
@pytest.mark.parametrize("name", ["trained", "Trained"])
def test_a_trained_folder_is_never_in_a_clone(site, check, name, linked) -> None:
    place = site.in_clone(*MODEL, name)
    site.link(*MODEL, name) if linked else site.link(*MODEL, name, "actor-1")
    problem, _ = _refused(check, "tools")
    assert _names(problem, place)


IMAGE_MODEL = ("models", "overrides", "image", "flux2-klein-4b")


@pytest.mark.parametrize("parts", [(*IMAGE_MODEL, "trained"), (*IMAGE_MODEL, "trained", "actor-1"), IMAGE_MODEL,
                                   IMAGE_MODEL[:-1]], ids="-".join)  # fmt: skip
def test_an_image_models_trained_folder_is_never_in_a_clone_nor_behind_a_link(site, check, parts) -> None:
    """W87: the actors' picture LoRAs, as their video LoRAs."""
    site.in_main(*IMAGE_MODEL, "trained", "actor-1").mkdir(parents=True)
    link = site.link(*parts)
    problem, _ = _refused(check, "tools")
    assert _names(problem, link if parts[-1] != "actor-1" else site.in_clone(*IMAGE_MODEL, "trained"))


@pytest.mark.parametrize("target", [(*MODEL, "trained"), (*MODEL, "trained", "actor-1"), MODEL, VIDEO,
                                    ("models", "overrides"), ("models",), ("data",)], ids="-".join)  # fmt: skip
def test_a_link_to_an_overrides_files_must_point_to_the_same_place(site, check, target) -> None:
    link = site.link(*MODEL, "transformer", to=site.in_main(*target))
    problem, _ = _refused(check, "tools")
    assert _names(problem, link) and str(site.in_main(*target)).lower() in problem.lower()


@pytest.mark.parametrize("parts", [("upstream",), ("data",), ("models", "lora")], ids="-".join)
def test_a_link_the_smoke_does_not_need_is_refused(site, check, parts) -> None:
    link = site.link(*parts)
    assert _names(_refused(check, "tools")[0], link)


def test_a_folder_of_local_may_be_linked_only_when_the_smoke_needs_it(site, check) -> None:
    assert _names(_refused(check)[0], site.in_clone("tools"))
    site.unlink("tools")
    assert set(check()) == {"models\\downloaded"}
    site.link("upstream")
    assert set(check("upstream")) == {"models\\downloaded", "upstream"}


@pytest.mark.parametrize("parts", [("models", "downloaded"), ("tools",)], ids="-".join)
def test_each_link_the_smoke_needs_must_be_a_junction_to_the_main_checkouts(site, check, parts) -> None:
    place = site.unlink(*parts)
    assert _names(_refused(check, "tools")[0], place)  # missing
    place.mkdir()
    assert _names(_refused(check, "tools")[0], place)  # an ordinary folder
    place.rmdir()
    site.link(*parts, to=site.in_main("upstream"))
    problem, _ = _refused(check, "tools")
    assert _names(problem, place) and str(site.in_main("upstream")).lower() in problem.lower()


@pytest.mark.parametrize("parts", [("tools",), ("data",), ("models", "overrides"), (*MODEL, "trained")],
                         ids=lambda parts: parts[-1])  # fmt: skip
def test_a_symbolic_link_is_no_junction_and_is_refused_as_a_link(site, check, parts) -> None:
    link = site.unlink(*parts) if parts == ("tools",) else site.in_clone(*parts)
    link.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.symlink(site.in_main(*parts), link, target_is_directory=True)
    except OSError:
        pytest.skip("this Windows account may not make symbolic links")
    try:
        assert _names(_refused(check, "tools")[0], link)
    finally:
        os.rmdir(link)  # the symbolic link itself


def test_missing_folders_and_a_missing_list_of_verified_models_are_refused(site, check) -> None:
    site.in_clone("models", "bundles.json").unlink()
    problem, how = _refused(check, "tools")
    assert _names(problem, site.in_clone("models", "bundles.json")) and "bundles.json" in how
    site.unlink("models", "downloaded")
    site.in_clone("models").rmdir()
    assert _names(_refused(check, "tools")[0], site.in_clone("models"))
    site.unlink("tools")
    site.in_clone().rmdir()
    assert _names(_refused(check, "tools")[0], site.in_clone())


def test_a_checkout_that_is_not_inside_another_is_refused(smoke_links, site) -> None:
    with pytest.raises(SystemExit, match="not inside another checkout"):
        smoke_links.check("tools", clone=str(site.main), main=str(site.main))


def test_the_check_takes_the_clone_and_the_main_checkout_from_the_guard(smoke_links) -> None:
    with pytest.raises(SystemExit) as stopped:
        smoke_links.check("tools")
    said = str(stopped.value)
    assert r'mklink /J "x:\made-up\app\.local\work\slice\clone\.local\tools" "x:\made-up\app\.local\tools"' in said


CHILD = r"""
import importlib, sys
sys.path.insert(0, sys.argv[1])
sys.modules["i_am_the_director_now"] = None  # an import of the app fails: nothing of it can start
import guard
installed = []
guard.install = lambda: installed.append(True)
import smoke_links
def stand_in(*needs, **options):
    print("checked", needs, options, installed)
    sys.exit(7)
smoke_links.check = stand_in
smoke = importlib.import_module(sys.argv[2])
import storyboard_smoke
for module in (smoke, storyboard_smoke):
    module.port_listeners = lambda port: []
sys.argv = [sys.argv[2], "--root", sys.argv[3], "--out", sys.argv[3], "--image", sys.argv[3], *sys.argv[4:]]
smoke.main()
"""


@pytest.mark.parametrize("smoke", SMOKES)
def test_each_smoke_asks_for_the_tools_link_only_and_before_it_imports_the_app(smoke, tmp_path) -> None:
    unused = tmp_path / "unused"
    more = {"storyboard_smoke": ["--phase", "board"],
            "supersede_smoke": ["--mode", "cancel", "--replacement", str(unused)]}.get(smoke, [])  # fmt: skip
    done = subprocess.run([sys.executable, "-I", "-c", CHILD, str(HERE), smoke, str(unused), *more],
                          capture_output=True, text=True, timeout=60, check=False, creationflags=NO_WINDOW)  # fmt: skip
    assert done.returncode == 7, done.stderr
    assert done.stdout.splitlines()[-1].startswith("checked ('tools',) {} [True")
    assert not unused.exists()  # the check comes before anything the smoke writes
