"""Live CPU director contract for scene reference images (post-S13 I4): the real pinned llama-server.

Each reference image gets one short description through the appearance request (one image per call,
once per reference), cached by its SHA-256 in the scene database, and the Cast every direction request gets
is formed from them with the user's labels ("Anna: ...; Ben: ...", the background as the setting; W22: the
director writes the scene description itself, with the Cast as context). Runs on scratch roots (tests/windows_gpu/scratch_roots.py): the prompts are the shipped
defaults and nothing of the Owner's configuration, data, media or logs is read or written.

Opt-in, like test_director_live.py:
    .venv\\Scripts\\python.exe -I -m pytest -m director_live tests/contract/test_references_live.py

Fixtures: the two generated adults of tests/fixtures/images and a background cut from the table photo at test
time (no person in it). ``IATDN_EVIDENCE_DIR=<folder>`` saves the descriptions and the composed text.
"""

import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest
from PIL import Image

from i_am_the_director_now.media import anchors
from i_am_the_director_now.persistence.store import MediaRoots, SqliteSceneStore
from i_am_the_director_now.steering.director import (
    DESCRIBE_SCENE_TEXT,
    DESCRIBE_TEXT,
    AnchorRef,
    DescriptionKey,
    Director,
    DirectorReference,
    references_sha256,
    start_director_service,
)
from i_am_the_director_now.steering.scene_context import MAX_DESCRIPTION_CHARS, SceneContext

pytestmark = [
    pytest.mark.director_live,
    pytest.mark.links("tools"),  # the director runs from .local\tools\llama (the path guard checks it)
    pytest.mark.skipif(sys.platform != "win32", reason="Windows build"),
]

REPO = Path(__file__).resolve().parents[2]
IMAGES = REPO / "tests" / "fixtures" / "images"
ATTEMPTS = 3  # the director samples at temperature 1: a description may fail its guard and is retried


def _scratch(root: Path):
    spec = importlib.util.spec_from_file_location("scratch_roots", REPO / "tests" / "windows_gpu" / "scratch_roots.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # it defines a dataclass
    spec.loader.exec_module(module)
    return module.scratch_settings(root)


class StoreCache:
    """The runtime's persistent description cache, directly over the scene database."""

    def __init__(self, store: SqliteSceneStore) -> None:
        self.store = store

    def get(self, key: DescriptionKey) -> str | None:
        return self.store.reference_description(key.sha256, key.role, key.request_sha256, key.director_id)

    def put(self, key: DescriptionKey, text: str) -> None:
        self.store.save_reference_description(key.sha256, key.role, key.request_sha256, key.director_id, text)


class Recorder:
    def __init__(self, inner) -> None:
        self.inner, self.payloads = inner, []

    def chat(self, payload, timeout_s):
        self.payloads.append(payload)
        return self.inner.chat(payload, timeout_s)

    def descriptions(self, tasks=None) -> list[dict]:
        """The description requests (the appearance request's text, then "Task: <one of tasks>", after the image):
        by default each Cast picture's and the opening upload's."""
        tasks = set(tasks or (DESCRIBE_SCENE_TEXT, *DESCRIBE_TEXT.values()))
        return [p for p in self.payloads
                if p["messages"][1]["content"][1]["text"].rpartition("\n\nTask: ")[2] in tasks]  # fmt: skip


@pytest.fixture(scope="module")
def scratch(tmp_path_factory):
    return _scratch(tmp_path_factory.mktemp("scratch"))


@pytest.fixture(scope="module")
def service(scratch):
    svc = start_director_service(scratch)
    try:
        yield svc
    finally:
        svc.close()


def _references(root: Path) -> tuple[DirectorReference, ...]:
    """Normalized like the product's (no metadata, long side <= 2048, uncropped)."""
    room = root / "room.png"
    with Image.open(IMAGES / "person_beside_table.jpg") as table:
        w, h = table.size
        table.crop((0, 0, w // 3, h // 2)).save(room)  # chairs and the room, no person
    sources = (("Anna", "subject", IMAGES / "person_beside_table.jpg"), ("Ben", "subject", IMAGES / "portrait.jpg"),
               ("Room", "background", room))  # fmt: skip
    out = []
    for slot, (label, role, source) in enumerate(sources, 1):
        done = anchors.normalize_reference(source, root / f"upload_{slot:016x}.png")
        out.append(DirectorReference(slot, role, label, done.path, done.sha256))
    return tuple(out)


def test_reference_descriptions_are_produced_cached_and_labelled(service, scratch, tmp_path) -> None:
    references = _references(tmp_path)
    roots = MediaRoots(tmp_path / "u", tmp_path / "s", tmp_path / "p")
    store = SqliteSceneStore.open(scratch.data_dir / "references-live.sqlite3", roots)
    cache = StoreCache(store)
    recorder = Recorder(service.server)
    director = Director(recorder, service.prompts, service.director.bundle_id, appearance=service.director._appearance)
    sha = service.prompts.current().sha256
    opening = IMAGES / "person_beside_table.jpg"
    attempts = []
    try:
        for _ in range(ATTEMPTS):
            result = director.resolve_opening(opening, "they greet each other and smile", sha, references=references,
                                              descriptions=cache)  # fmt: skip
            attempts.append({"appearance_references": result.appearance_references,
                             "failure": result.appearance_failure, "describe_calls": len(recorder.descriptions())})  # fmt: skip
            if result.appearance_references == references_sha256(references):
                break
        assert result.appearance_references == references_sha256(references), attempts
        calls = recorder.descriptions(DESCRIBE_TEXT.values())  # the Cast pictures'
        # One request per reference image (a failed one is asked again), each with exactly one image.
        assert 3 <= len(calls) <= 3 * ATTEMPTS
        for payload in calls:
            assert sum(1 for part in payload["messages"][1]["content"] if part["type"] == "image_url") == 1
        task = director._request()[0]
        assert {p["messages"][1]["content"][1]["text"] for p in calls} <= {f"{task}\n\nTask: {t}"
                                                                    for t in DESCRIBE_TEXT.values()}  # fmt: skip
        texts = {r.label: cache.get(DescriptionKey(r.sha256, r.role, director._request()[1], director.bundle_id))
                 for r in references}  # fmt: skip
        assert all(texts.values()), texts  # cached (in SQLite) by SHA-256, role, request and director

        # The Cast, labelled per subject, the background as the setting, reaches the direction request.
        cast = recorder.payloads[-1]["messages"][1]["content"][1]["text"]
        assert "Anna: " in cast and "; Ben: " in cast and "Setting (Room): " in cast
        appearance = result.appearance
        assert appearance.startswith("People: ") and len(appearance) <= MAX_DESCRIPTION_CHARS
        assert any(w in texts["Ben"].lower() for w in ("man", "beard", "glasses", "male")), texts["Ben"]
        assert any(w in texts["Anna"].lower() for w in ("woman", "hood", "coat", "jacket", "parka", "female")), texts["Anna"]

        # Cached: the same set asks for no description again, here and after a "restart" (a new director).
        before = len(recorder.payloads)
        ctx = SceneContext(epoch=1, context_revision=2, anchor_revision=1, appearance=appearance,
                           appearance_origin="observed", appearance_revision=1,
                           appearance_references=result.appearance_references)  # fmt: skip
        kept = director.resolve_direction(AnchorRef("anchor_000001", opening, 1), "she laughs", ctx, sha,
                                          references=references, descriptions=cache)  # fmt: skip
        assert kept.enhanced or kept.appearance == appearance
        restarted = Director(recorder, service.prompts, service.director.bundle_id,
                             appearance=service.director._appearance)  # fmt: skip
        restarted.resolve_opening(opening, "they wave", sha, references=references, descriptions=StoreCache(store))
        # No Cast description request after the first (the opening's upload is described again, as every opening).
        assert len(recorder.descriptions(DESCRIBE_TEXT.values())) == len(calls)
        evidence = {"director": service.director.bundle_id, "attempts": attempts, "descriptions": texts,
                    "appearance": appearance, "opening_prompt": result.prompt, "enhanced": result.enhanced,
                    "kept_prompt": kept.prompt, "describe_calls": len(calls)}  # fmt: skip
        print("\n" + json.dumps(evidence, indent=1, ensure_ascii=False))
        folder = os.environ.get("IATDN_EVIDENCE_DIR")
        if folder:
            (Path(folder) / "i4-references-live.json").write_text(json.dumps(evidence, indent=1, ensure_ascii=False),
                                                                    encoding="utf-8")  # fmt: skip
    finally:
        store.close()
