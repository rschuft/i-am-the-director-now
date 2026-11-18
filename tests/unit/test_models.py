"""Model bundle retrieval with an in-memory Hub (no network, tiny fixtures)."""

from __future__ import annotations

import hashlib
import json
import os
import stat
from pathlib import Path
from types import SimpleNamespace

import pytest

from i_am_the_director_now.models import downloader as dl
from i_am_the_director_now.models.manifest import (
    BUNDLE_SPECS,
    COMMIT_RE,
    METADATA_ONLY,
    SHA256_RE,
    VERIFIED,
    BundleSpec,
    ModelLock,
    read_bundle_manifest,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
REV_A = "a" * 40
REV_G = "b" * 40

OPEN = BundleSpec("open", "open", "org/open", REV_A, ("w.gguf", "sub/p.gguf"))
GATED = BundleSpec("gated", "gated-x", "org/gated", None, ("m/one.safetensors",), gated=True)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class FakeHub:
    def __init__(self, contents: dict[str, dict[str, bytes]], revisions: dict[str, str], denied=()):
        self.contents = contents
        self.revisions = revisions
        self.denied = set(denied)
        self.calls: list[tuple[str, ...]] = []
        self.corrupt_next: set[str] = set()

    def resolve(self, spec, revision):
        self.calls.append(("resolve", spec.repo_id))
        rev = revision or self.revisions[spec.repo_id]
        files = {p: dl.RemoteFile(len(b), _sha(b)) for p, b in self.contents[spec.repo_id].items()}
        return dl.RemoteBundle(rev, files)

    def check_access(self, spec):
        self.calls.append(("check_access", spec.repo_id))
        if spec.repo_id in self.denied:
            raise dl.ModelAccessError(dl.access_message(spec.repo_id, 401, REPO_ROOT))

    def download(self, spec, revision, path, local_dir):
        self.calls.append(("download", spec.repo_id, path))
        if spec.repo_id in self.denied:
            raise dl.ModelAccessError(dl.access_message(spec.repo_id, 401, REPO_ROOT))
        data = self.contents[spec.repo_id][path]
        if path in self.corrupt_next:
            self.corrupt_next.discard(path)
            data = b"X" + data[1:]
        target = local_dir.joinpath(*path.split("/"))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)

    def downloads(self) -> list[str]:
        return [c[2] for c in self.calls if c[0] == "download"]


CONTENTS = {
    "org/open": {"w.gguf": b"weights-0123456789", "sub/p.gguf": b"projector-abc"},
    "org/gated": {"m/one.safetensors": b"gated-bytes"},
}


@pytest.fixture
def env(tmp_path: Path):
    hub = FakeHub(CONTENTS, {"org/open": REV_A, "org/gated": REV_G})
    out: list[str] = []
    err: list[str] = []
    paths = SimpleNamespace(
        lock=tmp_path / "models.lock.json",
        root=tmp_path / ".local" / "models" / "downloaded",
        manifest=tmp_path / ".local" / "models" / "bundles.json",
    )

    def run(specs=(OPEN,), free=10**15):
        out.clear()
        err.clear()
        return dl.run_fetch(
            list(specs),
            lock_path=paths.lock,
            downloaded_root=paths.root,
            manifest_path=paths.manifest,
            hub=hub,
            log=out.append,
            error=err.append,
            disk_free=lambda _p: free,
        )

    return SimpleNamespace(hub=hub, out=out, err=err, run=run, **vars(paths))


def _statuses(lock_path: Path, name: str) -> dict[str, str]:
    bundle = ModelLock.load(lock_path).bundles[name]
    return {f.path: f.verification for f in bundle.files}


def test_fresh_fetch_downloads_verifies_locks_and_writes_readonly_manifest(env) -> None:
    assert env.run() == dl.EXIT_OK
    assert env.hub.downloads() == ["w.gguf", "sub/p.gguf"]
    assert _statuses(env.lock, "open") == {"w.gguf": VERIFIED, "sub/p.gguf": VERIFIED}
    entry = read_bundle_manifest(env.manifest)["open"]
    assert entry["bundle_id"] == f"open@{REV_A[:12]}"
    assert [f["sha256"] for f in entry["files"]] == [_sha(b) for b in CONTENTS["org/open"].values()]
    assert not os.stat(env.manifest).st_mode & stat.S_IWRITE
    assert (env.root / "open" / "sub" / "p.gguf").read_bytes() == CONTENTS["org/open"]["sub/p.gguf"]


def test_rerun_skips_verified_files_without_network(env) -> None:
    env.run()
    env.hub.calls.clear()
    lock_before = env.lock.read_text(encoding="utf-8")
    assert env.run() == dl.EXIT_OK
    assert env.hub.calls == []  # complete lock + verified bytes: no Hub call at all
    assert env.lock.read_text(encoding="utf-8") == lock_before
    assert "downloaded 0 files (0 bytes)" in env.out[-1]


@pytest.mark.parametrize("damage", ["flip", "truncate", "delete"])
def test_rerun_refetches_only_corrupt_or_absent_file(env, damage: str) -> None:
    env.run()
    env.hub.calls.clear()
    target = env.root / "open" / "w.gguf"
    data = target.read_bytes()
    if damage == "flip":
        target.write_bytes(bytes([data[0] ^ 1]) + data[1:])  # same size, different hash
    elif damage == "truncate":
        target.write_bytes(data[:5])
    else:
        target.unlink()
    assert env.run() == dl.EXIT_OK
    assert env.hub.downloads() == ["w.gguf"]
    assert target.read_bytes() == data
    assert _statuses(env.lock, "open")["w.gguf"] == VERIFIED


def test_bad_download_is_removed_and_never_marked_verified(env) -> None:
    env.hub.corrupt_next.add("sub/p.gguf")
    assert env.run() == dl.EXIT_FAILED
    assert len(env.err) == 1 and "do not match Hub metadata" in env.err[0]
    assert not (env.root / "open" / "sub" / "p.gguf").exists()
    assert _statuses(env.lock, "open") == {"w.gguf": VERIFIED, "sub/p.gguf": METADATA_ONLY}
    assert "open" not in read_bundle_manifest(env.manifest)
    assert env.run() == dl.EXIT_OK  # rerun fetches only the removed file
    assert env.hub.downloads()[-1] == "sub/p.gguf"


def test_gated_refusal_reports_one_actionable_error_and_open_bundle_completes(env) -> None:
    env.hub.denied.add("org/gated")
    assert env.run(specs=(OPEN, GATED)) == dl.EXIT_ACCESS_REQUIRED
    assert len(env.err) == 1
    message = env.err[0]
    assert "https://huggingface.co/org/gated" in message
    assert "accept the license" in message
    assert f'"{REPO_ROOT / ".venv" / "Scripts" / "hf.exe"}" auth login' in message
    assert "-Models" in message
    assert "download" not in [c[0] for c in env.hub.calls if c[1] == "org/gated"]
    manifest = read_bundle_manifest(env.manifest)
    assert set(manifest) == {"open"}
    # Metadata is recorded for the gated bundle, but nothing claims verification.
    assert _statuses(env.lock, "gated") == {"m/one.safetensors": METADATA_ONLY}
    assert ModelLock.load(env.lock).bundles["gated"].revision == REV_G


def test_lock_never_claims_verified_without_bytes(env) -> None:
    env.hub.denied.add("org/gated")
    env.run(specs=(GATED,))
    raw = json.loads(env.lock.read_text(encoding="utf-8"))
    assert all(f["verification"] == METADATA_ONLY for f in raw["bundles"]["gated"]["files"])
    # Re-resolving metadata (e.g. after a spec change) downgrades nothing it cannot prove.
    env.hub.denied.clear()
    assert env.run(specs=(GATED,)) == dl.EXIT_OK
    assert _statuses(env.lock, "gated") == {"m/one.safetensors": VERIFIED}
    previous = ModelLock.load(env.lock).bundles["gated"]
    changed = dl.RemoteBundle(REV_G, {"m/one.safetensors": dl.RemoteFile(5, "c" * 64)})
    relocked = dl.lock_from_remote(GATED, changed, previous)
    assert relocked.files[0].verification == METADATA_ONLY


def test_disk_precheck_blocks_download(env) -> None:
    assert env.run(free=10) == dl.EXIT_FAILED
    assert env.hub.downloads() == []
    assert len(env.err) == 1 and "not enough free disk space" in env.err[0]


def test_pinned_revision_mismatch_fails() -> None:
    remote = dl.RemoteBundle(REV_G, {p: dl.RemoteFile(1, "e" * 64) for p in OPEN.files})
    with pytest.raises(dl.ModelAssetError, match="pinned"):
        dl.lock_from_remote(OPEN, remote, None)


def _http_error(cls, status: int):
    import httpx

    request = httpx.Request("GET", "https://huggingface.co/api/models/org/gated/auth-check")
    return cls("refused", response=httpx.Response(status, request=request))


def test_hf_client_translates_gated_error(monkeypatch) -> None:
    from huggingface_hub import HfApi
    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError

    client = dl.HfHubClient(REPO_ROOT)
    monkeypatch.setattr(HfApi, "auth_check", lambda *a, **k: (_ for _ in ()).throw(_http_error(GatedRepoError, 401)))
    with pytest.raises(dl.ModelAccessError) as info:
        client.check_access(GATED)
    assert "HTTP 401" in str(info.value) and "auth login" in str(info.value)
    monkeypatch.setattr(HfApi, "auth_check", lambda *a, **k: (_ for _ in ()).throw(_http_error(HfHubHTTPError, 403)))
    with pytest.raises(dl.ModelAccessError):
        client.check_access(GATED)
    monkeypatch.setattr(HfApi, "auth_check", lambda *a, **k: (_ for _ in ()).throw(_http_error(HfHubHTTPError, 500)))
    with pytest.raises(dl.ModelAssetError) as info:
        client.check_access(GATED)
    assert not isinstance(info.value, dl.ModelAccessError)


def test_hf_client_resolves_lfs_metadata(monkeypatch) -> None:
    from huggingface_hub import HfApi

    sha = "d" * 64
    info = SimpleNamespace(
        sha=REV_G,
        siblings=[SimpleNamespace(rfilename="m/one.safetensors", size=7, lfs=SimpleNamespace(size=7, sha256=sha))],
    )
    monkeypatch.setattr(HfApi, "model_info", lambda *a, **k: info)
    remote = dl.HfHubClient(REPO_ROOT).resolve(GATED, None)
    assert remote == dl.RemoteBundle(REV_G, {"m/one.safetensors": dl.RemoteFile(7, sha)})
    info.siblings[0].lfs = None
    with pytest.raises(dl.ModelAssetError, match="no LFS SHA-256"):
        dl.HfHubClient(REPO_ROOT).resolve(GATED, None)


def test_hub_environment_keeps_caches_in_clone_and_leaves_hf_home(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("HF_HOME", raising=False)
    for name in ("HF_HUB_CACHE", "HF_XET_CACHE", "HF_XET_CHUNK_CACHE_SIZE_BYTES", "HF_HUB_DISABLE_TELEMETRY"):
        monkeypatch.setenv(name, "unset-by-test")  # restored by monkeypatch afterwards
    dl.configure_hub_environment(tmp_path / "hf")
    assert os.environ["HF_HUB_CACHE"] == str(tmp_path / "hf" / "hub")
    assert os.environ["HF_XET_CACHE"] == str(tmp_path / "hf" / "xet")
    assert "HF_HOME" not in os.environ


def test_specs_match_dependency_pins() -> None:
    pins = json.loads((REPO_ROOT / "docs" / "dependency-pins.json").read_text(encoding="utf-8"))["weights"]
    for name, spec in BUNDLE_SPECS.items():
        assert pins[name]["repository"] == spec.repo_id
        assert tuple(pins[name]["files"]) == spec.files
        assert pins[name]["revision"] == spec.revision
        assert bool(pins[name].get("gated", False)) == spec.gated


def test_committed_lock_is_consistent() -> None:
    lock = ModelLock.load(REPO_ROOT / "models.lock.json")
    assert set(lock.bundles) == set(BUNDLE_SPECS)
    for name, spec in BUNDLE_SPECS.items():
        bundle = lock.bundles[name]
        assert bundle.covers(spec)
        assert COMMIT_RE.match(bundle.revision)
        assert all(SHA256_RE.match(f.sha256) and f.bytes > 0 for f in bundle.files)
    assert (REPO_ROOT / "models.lock.json").read_text(encoding="utf-8") == lock.render()


def test_unsafe_spec_paths_rejected() -> None:
    for bad in ("../x.gguf", "/abs.gguf", "a\\b.gguf", "a//b.gguf"):
        with pytest.raises(ValueError):
            BundleSpec("x", "x", "o/r", None, (bad,))


def test_resolver_reads_only_verified_manifest(tmp_path: Path) -> None:
    from i_am_the_director_now.models.manifest import DIRECTOR, LockedBundle, LockedFile, write_bundle_manifest
    from i_am_the_director_now.models.resolver import BundleUnavailableError, resolve_bundle
    from i_am_the_director_now.settings import Settings

    settings = Settings(repo_root=tmp_path)
    with pytest.raises(BundleUnavailableError, match="-Models"):
        resolve_bundle(settings, "director")
    root = settings.models_downloaded_dir / "director"
    root.mkdir(parents=True)
    files = []
    for path in DIRECTOR.files:
        (root / path).write_bytes(path.encode())
        files.append(LockedFile(path, len(path), _sha(path.encode()), VERIFIED))
    bundle = LockedBundle(DIRECTOR.label, DIRECTOR.repo_id, DIRECTOR.revision, False, tuple(files))
    from i_am_the_director_now.models.manifest import resolved_entry

    write_bundle_manifest(settings.bundle_manifest_file, {"director": resolved_entry("director", bundle, root, "t")})
    resolved = resolve_bundle(settings, "director")
    assert resolved.bundle_id == f"director@{DIRECTOR.revision[:12]}"
    assert resolved.files["mmproj-F16.gguf"] == root / "mmproj-F16.gguf"
    (root / "mmproj-F16.gguf").unlink()
    with pytest.raises(BundleUnavailableError, match="missing"):
        resolve_bundle(settings, "director")
