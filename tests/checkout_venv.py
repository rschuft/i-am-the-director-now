"""Give a second clone its own ``.venv`` that runs that clone's code on another checkout's installed packages.

    <checkout with a bootstrapped .venv>\\.venv\\Scripts\\python.exe -I tests\\checkout_venv.py

Run it with the Python of an installed ``.venv`` (``scripts\\bootstrap.ps1 -Dev``), from the clone it is for (or
name the clone with ``--checkout``). It makes ``<clone>\\.venv`` with ``python -m venv --without-pip`` and one
``.pth`` file whose first two lines put ``<clone>\\src`` first and that installed ``.venv``'s ``site-packages`` second,
so the tests and every ``python -I -m i_am_the_director_now...`` child (the GPU worker, the image and training
drivers) import the clone's code, never the one the installed ``.venv``'s editable install points at. Its third line
loads the GPU tests' path guard in a process whose environment names it (``IATDN_TEST_PATH_GUARD``, set by a guarded
GPU test or smoke: ``tests\\windows_gpu\\guard.py``) and does nothing otherwise. Nothing is downloaded and the
installed ``.venv`` is only read.

A ``.venv`` this script made is replaced on the next run; any other ``.venv`` is left alone (the command fails).
Setup (``scripts\\bootstrap.ps1``, also when ``scripts\\start.ps1`` runs it) never touches a ``.venv`` this script made (its
:data:`MARKER` file): a clone that should own its packages deletes that ``.venv`` and runs ``scripts\\bootstrap.ps1 -Dev``.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

MARKER = "iatdn-checkout-venv.json"
PTH = "iatdn_checkout.pth"
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
PROBE = "import i_am_the_director_now, sys; sys.stdout.write(i_am_the_director_now.__file__)"
# The GPU tests' path guard in every Python child of a guarded test or smoke (tests\windows_gpu\guard.py): only in a
# process whose environment names a guard file, and once (site runs this line twice at a venv's start on Windows); a
# guard that cannot be installed stops that process.
GUARD_HOOK = """\
guard = os.environ.get("IATDN_TEST_PATH_GUARD")
if guard and "iatdn_path_guard" not in sys.modules:
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location("iatdn_path_guard", guard)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        module.install_here()
    except BaseException as exc:
        sys.stderr.write(f"PATH GUARD could not be installed from {guard} ({exc!r}); this process stops\\n")
        sys.stderr.flush()
        os._exit(70)
"""
GUARD_LINE = f"import os, sys; exec({GUARD_HOOK!r}, {{'os': os, 'sys': sys}})"


def _site_packages(venv: Path) -> Path:
    return venv / "Lib" / "site-packages"


def missing_dev_packages(checkout: Path, shared: Path) -> list[str]:
    """The clone's ``dev`` dependency group entries with no installed distribution in ``shared``."""
    groups = tomllib.loads((checkout / "pyproject.toml").read_text(encoding="utf-8")).get("dependency-groups", {})
    installed = {p.name.split("-")[0].lower() for p in _site_packages(shared).glob("*.dist-info")}
    names = [re.split(r"[<>=!~ ;\[]", spec, maxsplit=1)[0] for spec in groups.get("dev", [])]
    return [name for name in names if name.replace("-", "_").lower() not in installed]


def make(checkout: Path, shared: Path) -> Path:
    """Make (or remake) ``<checkout>/.venv`` over the packages of the venv ``shared``; returns its python."""
    checkout, shared = checkout.resolve(), shared.resolve()
    venv = checkout / ".venv"
    if not (checkout / "pyproject.toml").is_file() or not (checkout / "src" / "i_am_the_director_now").is_dir():
        raise SystemExit(f"{checkout} is not a clone of this repository")
    if shared == venv:
        raise SystemExit(f"{shared} is this clone's own .venv: run this with another checkout's installed Python")
    if not (_site_packages(shared) / "pytest").is_dir():
        raise SystemExit(f"{shared} has no test packages: run scripts\\bootstrap.ps1 -Dev in its checkout first")
    if venv.exists():
        if not (venv / MARKER).is_file():
            raise SystemExit(f"{venv} exists and was not made by this script; it is left alone")
        shutil.rmtree(venv)
    base = Path(getattr(sys, "_base_executable", sys.executable))
    subprocess.run([str(base), "-I", "-m", "venv", "--without-pip", str(venv)], check=True, creationflags=NO_WINDOW)
    lines = [str(checkout / "src"), str(_site_packages(shared)), GUARD_LINE]
    (_site_packages(venv) / PTH).write_text("\n".join(lines) + "\n", encoding="utf-8")
    (venv / MARKER).write_text(json.dumps({"checkout": str(checkout), "packages_from": str(shared)}, indent=1),
                               encoding="utf-8")  # fmt: skip
    python = venv / "Scripts" / "python.exe"
    done = subprocess.run([str(python), "-I", "-c", PROBE], capture_output=True, text=True, check=False,
                          creationflags=NO_WINDOW)  # fmt: skip
    imported = Path(done.stdout.strip()).resolve().parent if done.returncode == 0 else None
    if imported != checkout / "src" / "i_am_the_director_now":
        raise SystemExit(f"{python} imports {imported or done.stderr.strip()[-400:]}, not this clone's src")
    return python


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkout", type=Path, default=Path(__file__).resolve().parents[1],
                        help="the clone to make the .venv for (default: the one holding this script)")  # fmt: skip
    parser.add_argument("--packages-from", type=Path, default=Path(sys.prefix),
                        help="the installed venv whose packages are used (default: the one running this script)")
    args = parser.parse_args(argv)
    python = make(args.checkout, args.packages_from)
    print(f"{python} runs {args.checkout.resolve() / 'src'} on the packages of {args.packages_from.resolve()}")
    missing = missing_dev_packages(args.checkout.resolve(), args.packages_from.resolve())
    if missing:
        print(f"note: {args.packages_from} lacks the dev packages {', '.join(missing)}; rerun "
              "scripts\\bootstrap.ps1 -Dev in its checkout to install them")
    print(f"run the tests from {args.checkout.resolve()} with: .venv\\Scripts\\python.exe -I -m pytest -q")
    return 0


if __name__ == "__main__":
    sys.exit(main())
