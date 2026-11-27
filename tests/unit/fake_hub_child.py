"""The download child of the training-download tests: the app's own ``models/fetch_child.py`` (``main``), handed a hub
client that downloads from the tests' local fake HTTP server instead of Hugging Face (no token, no network).

``python -I fake_hub_child.py <base url> <disk quota bytes, 0: none> <request.json> <events.jsonl>``

The client writes like the Hub library does: the bytes into a uniquely named ``.incomplete`` file under the local
folder's ``.cache`` (left behind when the process is killed, removed when the transfer fails), then one rename to the
repository path. A disk quota makes a write past it fail as a full disk does (``ENOSPC``). No relative imports: run by
path in its own process.
"""

from __future__ import annotations

import errno
import sys
import uuid
from pathlib import Path

import httpx

from i_am_the_director_now.models import downloader, fetch_child

CHUNK = 64 * 1024


class HttpHub:
    def __init__(self, base: str, quota: int) -> None:
        self.base = base.rstrip("/")
        self.quota = quota
        self.written = 0

    def resolve(self, spec, revision):  # the tests' lock always pins the files
        raise downloader.ModelAssetError(f"{spec.repo_id}: the fixture lock should pin it")

    def check_access(self, spec) -> None:
        try:
            r = httpx.get(f"{self.base}/api/models/{spec.repo_id}/auth-check", timeout=10)
        except httpx.HTTPError as exc:
            raise downloader.ModelNetworkError(f"{spec.repo_id}: access check failed: {exc}") from None
        if r.status_code in (401, 403):
            raise downloader.ModelAccessError(downloader.access_message(spec.repo_id, r.status_code, Path(".")))

    def download(self, spec, revision, path, local_dir) -> None:
        local_dir = Path(local_dir)
        tmp = local_dir / ".cache" / "huggingface" / "download" / f"{path}.{uuid.uuid4().hex[:8]}.incomplete"
        tmp.parent.mkdir(parents=True, exist_ok=True)
        try:
            with httpx.stream("GET", f"{self.base}/{spec.repo_id}/resolve/{revision}/{path}", timeout=30) as r:
                if r.status_code in (401, 403):
                    raise downloader.ModelAccessError(downloader.access_message(spec.repo_id, r.status_code, Path(".")))
                r.raise_for_status()
                with open(tmp, "wb") as fh:
                    for chunk in r.iter_bytes(CHUNK):
                        if self.quota and self.written + len(chunk) > self.quota:
                            raise OSError(errno.ENOSPC, "There is not enough space on the disk")
                        fh.write(chunk)
                        fh.flush()
                        self.written += len(chunk)
            target = local_dir.joinpath(*path.split("/"))
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp.replace(target)
        except httpx.HTTPError as exc:
            tmp.unlink(missing_ok=True)
            raise ConnectionError(f"{type(exc).__name__}: {exc}") from None
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise


def fake_build(mode: str):
    """W17: the training environment's build as the child runs it, without uv or the network: ``ok`` writes the venv's
    marker (the fixture requirement then verifies), ``network`` / ``fail`` raise as a failed fetch / step does."""
    from i_am_the_director_now.training import environment

    def ensure(settings, log, *, build=False):  # noqa: ANN001, ANN202
        assert build, "the download child always builds"
        venv = Path(settings.training_venv_dir)
        for step in ("create the venv", "install the trainer's packages (hashed)", "install ltx-trainer (pinned commit)"):
            log(f"training environment: {step}")
        if mode == "network":
            raise environment.TrainingEnvironmentError("could not install the trainer's packages (exit 2): error: "
                                                       "Failed to fetch: https://files.example/pandas.whl")  # fmt: skip
        if mode == "fail":
            raise environment.TrainingEnvironmentError("the training environment does not import the trainer: boom")
        venv.mkdir(parents=True, exist_ok=True)
        (venv / "built.txt").write_text("built\n", encoding="utf-8")
        log("training environment: ready (ltx-trainer 1.6.2)")

    environment.ensure_environment = ensure


if __name__ == "__main__":
    import os

    if os.environ.get("IATDN_TEST_BUILD"):
        fake_build(os.environ["IATDN_TEST_BUILD"])
    base, quota, request, events = sys.argv[1:5]
    sys.exit(fetch_child.main([request, events], hub=HttpHub(base, int(quota)), every_s=0.05))
