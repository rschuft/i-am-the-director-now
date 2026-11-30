"""Fetch and verify the yardstick's two OpenCV Zoo face models into .local/cache/eval-models/.

Usage: .venv\\Scripts\\python.exe -I tests\\windows_gpu\\identity_eval\\fetch_models.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from identity_eval.eval_models import MODELS, fetch  # noqa: E402


def main() -> int:
    for model in MODELS:
        path = fetch(model)
        print(f"{model.name}: {model.sha256} ({model.size} bytes, {model.license}) -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
