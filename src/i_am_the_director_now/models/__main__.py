"""Model asset CLI: ``python -m i_am_the_director_now.models fetch [--bundle NAME ...]``.

Downloads only the named files of each bundle into ``.local/models/downloaded/<bundle>/``,
verifies bytes and SHA-256, updates ``models.lock.json`` and writes the read-only
``.local/models/bundles.json``. Bundles are processed independently. ``face-detector``
is the Cast screen's pinned YuNet model (``models/face_detector.py``), fetched
from the OpenCV Zoo into ``.local/models/downloaded/face-detector/``. ``duration-head`` is the
official LTX-2.5 duration head (``models/duration_head.py``, gated like LTX-2.5), into
``.local/models/downloaded/duration-head/model_patches/``; it is optional: its failure is a warning only. ``birefnet``
is BiRefNet's weights (``models/birefnet.py``, MIT, ungated) for the LoRA training's background step,
into ``.local/models/downloaded/birefnet/``; optional as well. The system image-edit models and their
LoRAs (``flux2-klein-4b``, ``qwen-image-edit-2511``, ``qwen-image-edit-2511-multiple-angles``,
``qwen-image-edit-2511-lightning``) go into ``.local/models/downloaded/image/<model>/`` (a LoRA in its ``lora/<name>/``)
and are fetched only when named with ``--bundle``. The video model goes into
``.local/models/downloaded/video/ltx-2.5/<part>/`` (one folder per loader slot), the director into
``.local/models/downloaded/language/gemma-4-E2B/``; files verified in the old folders (``ltx/``, ``director/``) are kept
where they are; the video model's system LoRAs (``ic-lora-ingredients``, ``licon-msr-v2``) are fetched only when named, as is the
42 GB dev transformer actor LoRA training needs (``ltx-dev-transformer``, gated, into
``.local/models/downloaded/video/ltx-2.5/training/``).
Exit codes: 0 all verified, 3 a gated bundle needs license acceptance/login, 1 any other failure.
"""

from __future__ import annotations

import argparse
import sys

from i_am_the_director_now.models import face_detector
from i_am_the_director_now.models.manifest import BUNDLE_SPECS
from i_am_the_director_now.settings import load_settings


def fetch_face_detector(directory, log, error) -> int:
    model = face_detector.YUNET
    try:
        path, downloaded = face_detector.fetch(directory)
    except (face_detector.DetectorUnavailable, OSError) as exc:
        error(f"{face_detector.BUNDLE}: {exc}")
        return 1
    how = "downloaded and verified" if downloaded else "already verified"
    log(f"{face_detector.BUNDLE}: {model.name} {how} ({model.size} bytes, sha256 {model.sha256}, {model.license}) "
        f"-> {path}")  # fmt: skip
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m i_am_the_director_now.models")
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("fetch", help="download (if needed) and verify model bundles")
    fetch.add_argument(
        "--bundle",
        action="append",
        choices=[*BUNDLE_SPECS, face_detector.BUNDLE],
        help="bundle to fetch (repeatable; default: all but the image-edit models, the video LoRAs and the training "
        "transformer, fetched only when named)",
    )
    args = parser.parse_args(argv)

    settings = load_settings()
    log = lambda line: print(line, flush=True)  # noqa: E731
    error = lambda line: print(line, file=sys.stderr, flush=True)  # noqa: E731
    names = args.bundle or [*(n for n, s in BUNDLE_SPECS.items() if not s.on_request), face_detector.BUNDLE]
    codes = []
    if face_detector.BUNDLE in names:  # small and ungated: first
        codes.append(fetch_face_detector(settings.face_detector_dir, log, error))
    specs = [BUNDLE_SPECS[name] for name in BUNDLE_SPECS if name in names]
    if specs:
        from i_am_the_director_now.models.downloader import HfHubClient, configure_hub_environment, run_fetch

        configure_hub_environment(settings.cache_dir / "huggingface")
        codes.append(run_fetch(
            specs,
            lock_path=settings.models_lock_file,
            downloaded_root=settings.models_downloaded_dir,
            manifest_path=settings.bundle_manifest_file,
            hub=HfHubClient(settings.repo_root),
            log=log,
            error=error,
        ))  # fmt: skip
    if 1 in codes:
        return 1
    return max(codes, default=0)


if __name__ == "__main__":
    sys.exit(main())
