"""W27: a fixed scene script whose requests show what the starting image's faces change, and what they do not.

A cast whose face detector finds two faces in every picture and the reference adapter loaded (identity hold can run):
a seeded opening and a direction, then an image-only scene and a direction, with identity hold off or on. What
:func:`run` returns: each worker request as encoded, the references each director call was given and each revision's
reference record, the temporary root written as ``<root>``; upload ids come from a counting ``uuid.uuid4``, so two runs
in one process compare byte for byte (``test_starting_faces.py`` runs it with the starting-faces step as shipped and
with that step made a no-op).
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from i_am_the_director_now.cast import geometry as geo
from i_am_the_director_now.inference.protocol import encode

from .test_api import BASE, SEED, _seed
from .test_identity_hold import INFO
from .test_reference_person import PICTURE, PersonRig
from .test_references_api import _direct

FACES = [geo.Face(380.0, 70.0, 72.0, 90.0, 0.8), geo.Face(60.0, 60.0, 60.0, 75.0, 0.95)]  # largest first


def _director_refs(kw: dict[str, Any], root: str) -> list[list[Any]]:
    return [[r.slot, r.role, r.label, str(r.path).replace(root, "<root>"), r.sha256, bool(r.face_only)]
            for r in kw.get("references") or ()]  # fmt: skip


def run(root: Path, *, hold: bool = False) -> list[str]:
    """The script's lines (requests, director references, reference records), the root written as ``<root>``;
    ``hold``: identity hold on (MSR) before the first scene starts."""
    counter = iter(range(1, 1_000_000))
    real = uuid.uuid4
    uuid.uuid4 = lambda: uuid.UUID(int=next(counter) << 64)  # upload ids differ in their first 16 hex digits
    try:
        rig = PersonRig(root, FACES, adapter=INFO)
        with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE) as c:
            assert c.get("/").status_code == 200
            if hold:
                assert c.put("/api/settings/identity-hold", json={"enabled": True}).status_code == 200
            assert rig.runtime.identity_hold_view()["enabled"] is hold
            revisions = [rig.wait_published(_seed(c, image=PICTURE, prompt=SEED).json()["revision"]).revision]
            revisions.append(_direct(rig, c, "Wren looks up").revision)
            revisions.append(rig.wait_published(_seed(c, image=PICTURE).json()["revision"]).revision)
            revisions.append(_direct(rig, c, "she nods").revision)
            records = [rig.runtime.wait_for_revision(r, 10.0) for r in revisions]
    finally:
        uuid.uuid4 = real
    escaped = json.dumps(str(root))[1:-1]
    lines = [encode(request).decode("utf-8").replace(escaped, "<root>") for request in rig.renderer.requests]
    lines += [json.dumps([kind, _director_refs(kw, str(root))]) for kind, kw in rig.director.kwargs]
    lines += [json.dumps(record.references, sort_keys=True).replace(escaped, "<root>") for record in records]
    return lines
