"""Model asset CLI: ``python -m i_am_the_director_now.models fetch [--bundle NAME ...]``.

Downloads only the named files of each bundle into ``.local/models/downloaded/<bundle>/``,
verifies bytes and SHA-256, updates ``models.lock.json`` and writes the read-only
``.local/models/bundles.json``. Bundles are processed independently. Exit codes: 0 all
bundles verified, 3 a gated bundle needs license acceptance/login, 1 any other failure.
"""

from __future__ import annotations

import argparse
import sys

from i_am_the_director_now.models.manifest import BUNDLE_SPECS
from i_am_the_director_now.settings import load_settings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m i_am_the_director_now.models")
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("fetch", help="download (if needed) and verify model bundles")
    fetch.add_argument(
        "--bundle",
        action="append",
        choices=list(BUNDLE_SPECS),
        help="bundle to fetch (repeatable; default: all)",
    )
    args = parser.parse_args(argv)

    settings = load_settings()
    from i_am_the_director_now.models.downloader import HfHubClient, configure_hub_environment, run_fetch

    configure_hub_environment(settings.cache_dir / "huggingface")
    names = args.bundle or list(BUNDLE_SPECS)
    specs = [BUNDLE_SPECS[name] for name in BUNDLE_SPECS if name in names]
    return run_fetch(
        specs,
        lock_path=settings.models_lock_file,
        downloaded_root=settings.models_downloaded_dir,
        manifest_path=settings.bundle_manifest_file,
        hub=HfHubClient(settings.repo_root),
        log=lambda line: print(line, flush=True),
        error=lambda line: print(line, file=sys.stderr, flush=True),
    )


if __name__ == "__main__":
    sys.exit(main())
