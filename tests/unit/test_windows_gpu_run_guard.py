"""A real-model pytest run (``windows_gpu`` or ``director_live``) is guarded as the GPU smokes are
(``tests/windows_gpu/run_guard.py``, bound by ``tests/conftest.py``).

Each test runs pytest in a child process on a made-up clone inside a made-up main checkout, both in a temporary folder:
the clone has byte-for-byte copies of ``tests/windows_gpu/{__init__,run_guard,guard,smoke_links}.py``, its own
``.venv`` made by this checkout's ``tests/checkout_venv.py`` (on the packages of the venv running this test), a stand-in
``src`` package, and made-up real-model tests that reach the made-up main checkout's ``.local\\cast``. Its root
``conftest.py`` binds the run guard's hook as the real one does, and points the guard's main checkout at the made-up
one, because a temporary folder is always inside the real checkout whose tests run (the real one stays protected too).
No GPU, model or app is used, and no real protected path is named.
"""

from __future__ import annotations

import _winapi
import importlib.util
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1] / "windows_gpu"
COPIED = ("__init__.py", "run_guard.py", "guard.py", "smoke_links.py", "conftest.py")  # conftest.py: trees before #40
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
CHILDREN = "IATDN_TEST_PATH_GUARD"
GPU_TESTS = 9  # the made-up windows_gpu tests below
LIVE_TESTS = 1  # the made-up director_live test in tests/windows_gpu (another is in tests/contract)

PYPROJECT = """\
[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = ["--import-mode=importlib", "-p", "no:cacheprovider", "-m", "not windows_gpu and not director_live"]
markers = ["windows_gpu: made up", "director_live: made up", "links(*folders): made up"]
"""

ROOT_CONFTEST = """\
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "windows_gpu"))
import guard
guard.MAIN = guard.named({app!r})  # the made-up main checkout (the real one around it stays protected)
if os.path.isfile(os.path.join(os.path.dirname(__file__), "windows_gpu", "run_guard.py")):
    from run_guard import pytest_runtestloop  # as tests/conftest.py binds it
"""

FAKE_GPU_TESTS = """\
import os, subprocess, sys
import pytest

pytestmark = pytest.mark.windows_gpu
APP, RAN = {app!r}, {ran!r}
SECRET = os.path.join(APP, ".local", "cast", "photo.txt")
NO_WINDOW = 0x08000000
CHILD = (
    "import os, sys\\n"
    "try:\\n"
    "    open(os.path.join(sys.argv[1], '.local', 'cast', 'photo.txt')).close()\\n"
    "except PermissionError as exc:\\n"
    "    print('REFUSED', 'path guard' in str(exc))\\n"
    "else:\\n"
    "    print('OPENED')\\n"
)


def _ran(name):
    with open(os.path.join(RAN, name), "w") as fh:
        fh.write("ran")


@pytest.mark.links("tools")
def test_reaches_a_protected_path():
    _ran("reaches")
    with pytest.raises(PermissionError, match="path guard"):
        open(SECRET).close()


def test_a_python_child_reaches_a_protected_path():
    _ran("child")
    done = subprocess.run([sys.executable, "-I", "-c", CHILD, APP], capture_output=True, text=True, timeout=120,
                          creationflags=NO_WINDOW)
    assert done.stdout.split() == ["REFUSED", "True"], (done.stdout, done.stderr)
    assert done.stderr.count("PATH GUARD on in process") == 1, done.stderr  # once, though site reads the .pth twice
    assert any("PATH GUARD refused open" in line and SECRET in line for line in done.stderr.splitlines())


def test_a_native_child_with_plain_arguments_runs():
    _ran("native")
    done = subprocess.run(["cmd.exe", "/d", "/c", "echo", "plain"], capture_output=True, text=True, timeout=120,
                          creationflags=NO_WINDOW)
    assert done.stdout.strip() == "plain"


def _without_guard():
    return {{k: v for k, v in os.environ.items() if k.upper() != "IATDN_TEST_PATH_GUARD"}}


CASES = {{
    "another python": lambda: dict(args=[sys._base_executable, "-I", "-c", "print('started')"]),
    "python without its site hooks": lambda: dict(args=[sys.executable, "-IS", "-c", "print('started')"]),
    "an environment without the guard": lambda: dict(args=[sys.executable, "-I", "-c", "print('started')"],
                                                     env=_without_guard()),
    "a protected argument": lambda: dict(args=["cmd.exe", "/d", "/c", "type", SECRET]),
    "a protected option value": lambda: dict(args=["cmd.exe", "/d", "/c", "echo", "--in=" + SECRET]),
    "a protected working folder": lambda: dict(args=["cmd.exe", "/d", "/c", "cd"], cwd=os.path.dirname(SECRET)),
}}


@pytest.mark.parametrize("case", CASES)
def test_an_unguarded_or_protected_child_is_never_started(case):
    _ran("case " + case)
    with pytest.raises(PermissionError, match="path guard"):
        subprocess.run(capture_output=True, text=True, timeout=120, creationflags=NO_WINDOW, **CASES[case]())
"""

FAKE_PLAIN_TESTS = """\
import os, subprocess, sys

APP, RAN = {app!r}, {ran!r}


def test_an_ordinary_test_and_its_child_are_not_guarded():
    with open(os.path.join(RAN, "plain"), "w") as fh:
        fh.write("ran")
    assert "IATDN_TEST_PATH_GUARD" not in os.environ
    with open(os.path.join(APP, ".local", "cast", "photo.txt")) as fh:
        assert fh.read() == "made up"
    done = subprocess.run([sys.executable, "-I", "-c", "print(1)"], capture_output=True, text=True, timeout=120,
                          creationflags=0x08000000)
    assert done.stdout.strip() == "1" and "PATH GUARD" not in done.stderr
"""

FAKE_LIVE_TESTS = """\
import os
import pytest

pytestmark = pytest.mark.director_live
APP, RAN = {app!r}, {ran!r}


@pytest.mark.links("tools")
def test_a_live_director_test_here_reaches_a_protected_path():
    with open(os.path.join(RAN, "live"), "w") as fh:
        fh.write("ran")
    with pytest.raises(PermissionError, match="path guard"):
        open(os.path.join(APP, ".local", "cast", "photo.txt")).close()
"""

FAKE_CONTRACT_LIVE = """\
import os
import pytest

pytestmark = [pytest.mark.director_live, pytest.mark.links("tools")]
APP, RAN = {app!r}, {ran!r}


def test_a_live_director_test_in_the_contracts_reaches_a_protected_path():
    with open(os.path.join(RAN, "live contract"), "w") as fh:
        fh.write("ran")
    with pytest.raises(PermissionError, match="path guard"):
        open(os.path.join(APP, ".local", "cast", "photo.txt")).close()
"""


def _load_checkout_venv():
    spec = importlib.util.spec_from_file_location("iatdn_checkout_venv_under_test", HERE.parent / "checkout_venv.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        del sys.modules[spec.name]
    return module


@dataclass
class Site:
    root: Path
    app: Path
    clone: Path
    python: Path
    runs: int = 0

    @property
    def ran(self) -> Path:
        return self.root / "ran"

    @property
    def secret(self) -> Path:
        return self.app / ".local" / "cast" / "photo.txt"

    def link_path(self, name: str) -> Path:
        return self.clone / ".local" / name

    def link(self, name: str) -> None:
        _winapi.CreateJunction(str(self.app / ".local" / name), str(self.link_path(name)))

    def unlink(self, name: str) -> None:
        os.rmdir(self.link_path(name))  # the junction itself

    def run(self, *args: str) -> subprocess.CompletedProcess:
        """pytest in the made-up clone, with its own ``.venv``; the output is kept beside it."""
        shutil.rmtree(self.ran, ignore_errors=True)
        self.ran.mkdir()
        self.runs += 1
        env = {k: v for k, v in os.environ.items() if k.upper() != CHILDREN}
        done = subprocess.run(
            [str(self.python), "-I", "-m", "pytest", "-c", "pyproject.toml", "--rootdir", ".", "-rA", "-q",
             "--basetemp", str(self.root / f"run-{self.runs}"), *args],
            cwd=self.clone, env=env, capture_output=True, text=True, timeout=600, check=False, creationflags=NO_WINDOW,
        )  # fmt: skip
        (self.root / f"run-{self.runs}.out.txt").write_text(done.stdout + "\n--- stderr ---\n" + done.stderr,
                                                            encoding="utf-8")  # fmt: skip
        return done

    def ran_tests(self) -> list[str]:
        return sorted(p.name for p in self.ran.iterdir())


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    root = tmp_path_factory.mktemp("gpu-run")
    app = root / "app"
    clone = app / ".local" / "work" / "slice" / "clone"
    tests = clone / "tests" / "windows_gpu"
    tests.mkdir(parents=True)
    for name in COPIED:
        if (HERE / name).is_file():  # before W74 there was no conftest: the run is then simply unguarded
            shutil.copyfile(HERE / name, tests / name)
    fill = {"app": str(app), "ran": str(root / "ran")}
    (clone / "pyproject.toml").write_text(PYPROJECT, encoding="utf-8")
    (clone / "tests" / "conftest.py").write_text(ROOT_CONFTEST.format(**fill), encoding="utf-8")
    (tests / "test_fake_gpu.py").write_text(FAKE_GPU_TESTS.format(**fill), encoding="utf-8")
    (tests / "test_fake_plain.py").write_text(FAKE_PLAIN_TESTS.format(**fill), encoding="utf-8")
    (tests / "test_fake_live.py").write_text(FAKE_LIVE_TESTS.format(**fill), encoding="utf-8")
    (clone / "tests" / "contract").mkdir()
    (clone / "tests" / "contract" / "test_fake_live.py").write_text(FAKE_CONTRACT_LIVE.format(**fill), encoding="utf-8")
    (clone / "src" / "i_am_the_director_now").mkdir(parents=True)
    (clone / "src" / "i_am_the_director_now" / "__init__.py").write_text("", encoding="utf-8")
    for parts in (("models", "downloaded", "video"), ("tools", "llama"), ("cast",)):
        app.joinpath(".local", *parts).mkdir(parents=True)
    (app / ".local" / "cast" / "photo.txt").write_text("made up", encoding="utf-8")
    (app / ".local" / "models" / "bundles.json").write_text("{}", encoding="utf-8")
    (clone / ".local" / "models").mkdir(parents=True)
    (clone / ".local" / "models" / "bundles.json").write_text("{}", encoding="utf-8")
    shared = Path(pytest.__file__).resolve().parents[3]  # the installed venv whose packages this run uses
    python = _load_checkout_venv().make(clone, shared)
    site = Site(root, app, clone, python)
    site.link("models\\downloaded")
    site.link("tools")
    yield site
    for name in ("tools", "models\\downloaded"):
        if os.path.isjunction(site.link_path(name)):
            site.unlink(name)


def _summary(done: subprocess.CompletedProcess) -> str:
    lines = [line for line in done.stdout.splitlines() if line.strip()]
    return lines[-1] if lines else ""


def test_a_guarded_gpu_test_and_its_python_children_are_refused_protected_paths(site) -> None:
    done = site.run("-m", "windows_gpu", "tests/windows_gpu")
    assert done.returncode == 0, done.stdout[-4000:] + done.stderr[-2000:]
    assert re.fullmatch(rf"{GPU_TESTS} passed, {1 + LIVE_TESTS} deselected in .*", _summary(done)), _summary(done)
    assert "path guard: on in this process and its Python children" in done.stdout
    assert "links: models\\downloaded, tools" in done.stdout
    assert len(site.ran_tests()) == GPU_TESTS
    assert site.secret.read_text(encoding="utf-8") == "made up"


def test_a_live_director_test_in_the_gpu_folder_is_guarded_as_the_gpu_tests_are(site) -> None:
    """#40: a director_live test in tests/windows_gpu (the console test starts the whole app) runs under the guard."""
    done = site.run("-m", "director_live", "tests/windows_gpu")
    assert done.returncode == 0, done.stdout[-4000:] + done.stderr[-2000:]
    assert re.fullmatch(rf"{LIVE_TESTS} passed, {GPU_TESTS + 1} deselected in .*", _summary(done)), _summary(done)
    assert "path guard: on in this process and its Python children" in done.stdout
    assert "links: models\\downloaded, tools" in done.stdout
    assert site.ran_tests() == ["live"]


def test_a_live_director_test_in_the_contracts_is_guarded_when_selected_alone(site) -> None:
    """#40: the director_live tests in tests/contract run under the guard too, with no GPU test selected."""
    done = site.run("-m", "director_live", "tests/contract")
    assert done.returncode == 0, done.stdout[-4000:] + done.stderr[-2000:]
    assert re.fullmatch(r"1 passed in .*", _summary(done)), _summary(done)
    assert "path guard: on in this process and its Python children" in done.stdout
    assert "links: models\\downloaded, tools" in done.stdout
    assert site.ran_tests() == ["live contract"]
    assert site.secret.read_text(encoding="utf-8") == "made up"


def test_the_suites_root_conftest_binds_the_run_guard(request) -> None:
    """The made-up site binds the hook as tests/conftest.py does; this checks that the real one does."""
    root = HERE.parent / "conftest.py"
    plugin = next(p for p in request.config.pluginmanager.get_plugins()
                  if Path(getattr(p, "__file__", "") or ".").resolve() == root.resolve())  # fmt: skip
    hook = getattr(plugin, "pytest_runtestloop", None)
    assert hook is not None and Path(hook.__code__.co_filename).resolve() == (HERE / "run_guard.py").resolve()


def test_a_bad_link_layout_stops_a_gpu_test_before_it_starts(site) -> None:
    site.unlink("tools")  # a selected test names tools in its links marker
    try:
        done = site.run("-m", "windows_gpu", "tests/windows_gpu")
    finally:
        site.link("tools")
    assert done.returncode == pytest.ExitCode.USAGE_ERROR, done.stdout[-4000:]
    assert "is not a junction, and this smoke needs it as one" in done.stdout
    assert site.ran_tests() == []


def test_a_link_the_selected_gpu_tests_do_not_name_stops_the_run(site) -> None:
    done = site.run("-m", "windows_gpu", "tests/windows_gpu", "-k", "native")  # only a test without the marker
    assert done.returncode == pytest.ExitCode.USAGE_ERROR, done.stdout[-4000:]
    assert "is a link, and this smoke does not need it" in done.stdout
    assert site.ran_tests() == []


def test_a_clone_venv_without_the_childrens_hook_stops_the_run(site) -> None:
    pth = next((site.clone / ".venv" / "Lib" / "site-packages").glob("*.pth"))
    kept = pth.read_bytes()
    pth.write_text("\n".join(line for line in kept.decode("utf-8").splitlines() if not line.startswith("import")) + "\n",
                   encoding="utf-8")  # fmt: skip
    try:
        done = site.run("-m", "windows_gpu", "tests/windows_gpu")
    finally:
        pth.write_bytes(kept)
    assert done.returncode == pytest.ExitCode.USAGE_ERROR, done.stdout[-4000:]
    assert "a Python child of this process would run without the path guard" in done.stdout
    assert site.ran_tests() == []


def test_the_default_run_and_a_collection_install_nothing(site) -> None:
    site.unlink("tools")  # a layout a GPU run refuses
    try:
        collected = site.run("--collect-only", "-m", "windows_gpu", "tests/windows_gpu")
        default = site.run("tests/windows_gpu")
    finally:
        site.link("tools")
    assert collected.returncode == 0, collected.stdout[-4000:]
    total = GPU_TESTS + LIVE_TESTS + 1
    assert re.fullmatch(rf"{GPU_TESTS}/{total} tests collected \({1 + LIVE_TESTS} deselected\) in .*",
                        _summary(collected))  # fmt: skip
    assert default.returncode == 0, default.stdout[-4000:] + default.stderr[-2000:]
    assert re.fullmatch(rf"1 passed, {GPU_TESTS + LIVE_TESTS} deselected in .*", _summary(default)), _summary(default)
    assert site.ran_tests() == ["plain"]
    assert "path guard" not in collected.stdout + default.stdout
