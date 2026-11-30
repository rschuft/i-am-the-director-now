"""Post-S13 R1b: the user-facing texts name the L7 model layout, never the retired LoRA places as where to put something.

Since L6/L7 (the Owner's decisions of 2026-11-25) the system downloads live in ``.local\\models\\downloaded\\<kind>\\
<model>\\`` (since W49 the app fetches no video LoRA) and the Owner's own items in ``.local\\models\\overrides\\<kind>\\<model>\\``. The I3 ``overrides\\lora\\`` and U5
``lora\\ltx-2.5\\`` / ``lora\\<image base>\\`` folders are only read as old layouts, flagged "move to". A missing system
item is a system download the app fetches, never a file the Owner places.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

from i_am_the_director_now.imagegen import detect, jobs, start_jobs, still
from i_am_the_director_now.models import layout
from i_am_the_director_now.models.manifest import FLUX2_KLEIN, downloaded_place

from . import imagegen_fakes as fakes

REPO = Path(__file__).resolve().parents[2]
# The retired places, in any spelling a text could use: U5's top-level lora\ (lora\ltx-2.5\, lora\<image base>\,
# .local\models\lora\) and I3's overrides\lora\.
RETIRED = re.compile(r"(?i)(lora[\\/]+ltx-2\.5|overrides[\\/]+lora[\\/]|models[\\/]+lora[\\/]|lora[\\/]+<base>)")
# Historical records that keep the words of their time (a migration never changes; W37's retired files are at the
# places the app or I7 put them, the old LoRA slot included).
HISTORICAL = {Path("src/i_am_the_director_now/persistence/migrations.py"), Path("src/i_am_the_director_now/models/retired.py")}


def _docstring_ids(tree: ast.AST) -> set[int]:
    out = set()
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and body and \
                isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):  # fmt: skip
            out.add(id(body[0].value))
    return out


COMMANDS = ("python", "bootstrap", "--bundle", "hf auth", ".venv", "restart the app", "models fetch")


def test_the_missing_image_models_say_the_app_downloads_them() -> None:
    for text in (start_jobs.NO_IMAGE_MODEL, start_jobs.NO_T2I, still.NO_KLEIN, still.ONLY_QWEN):
        assert not RETIRED.search(text), text
        assert "download" in text and not any(c in text for c in COMMANDS), text
    for text in (start_jobs.NO_IMAGE_MODEL,):  # the Owner's own image model has a place too
        assert r".local\models\overrides\image\<name>" + "\\" in text
    assert downloaded_place(FLUX2_KLEIN) == r".local\models\downloaded\image\flux2-klein-4b" + "\\"


def test_the_detection_messages_name_the_new_places(tmp_path) -> None:
    assert detect.LTX_LORA_PLACE == r".local\models\overrides\video\ltx-2.5\lora" + "\\"
    assert detect.IMAGE_LORA_PLACE == r".local\models\overrides\image\<model>\lora\<name>" + "\\"
    models = tmp_path / "models"
    fakes.image_slot(models, lora=False)
    (models / "lora").mkdir(parents=True)
    (models / "lora" / "stray.safetensors").write_bytes(b"x")  # a file in U5's lora\, outside any base folder
    found = detect.scan_installed(models)
    reasons = {r.id: r.reason for r in found.rejected}
    assert not RETIRED.search(reasons["stray.safetensors"]) and detect.LTX_LORA_PLACE in reasons["stray.safetensors"]


def test_no_string_in_the_app_or_the_page_names_a_retired_lora_place() -> None:
    """Every string literal of the app's code (docstrings aside: they record history) and every line of the page's
    sources: the old places are only reached through the layout's functions (the "move to" logic)."""
    hits = []
    for path in sorted((REPO / "src" / "i_am_the_director_now").rglob("*.py")):
        if path.relative_to(REPO) in HISTORICAL:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        skip = _docstring_ids(tree)
        hits += [f"{path.name}:{node.lineno}" for node in ast.walk(tree)
                 if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in skip
                 and RETIRED.search(node.value)]  # fmt: skip
    for path in sorted((REPO / "web" / "src").rglob("*.ts*")):
        if ".test." not in path.name:
            hits += [f"{path.name}:{i}" for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
                     if RETIRED.search(line)]  # fmt: skip
    assert hits == []


def test_the_readme_and_the_architecture_name_the_retired_places_only_as_old_ones() -> None:
    """A paragraph that names a retired place says it is an old one (read and flagged "move to")."""
    for path in (REPO / "README.md", REPO / "docs" / "architecture.html"):
        text = path.read_text(encoding="utf-8")
        for paragraph in re.split(r"\n\s*\n|</?p>|</?li>", text):
            if RETIRED.search(paragraph):
                assert re.search(r"(?i)\bold\b|before|U5's|I3's|at I3", paragraph), (path.name, paragraph[:300])
