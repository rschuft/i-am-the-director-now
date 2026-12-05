"""The rules the page checks before it sends come from the server that enforces them (``server/page_rules.py``).

``GET /api/page-rules`` serves the values of the modules that apply them; the page's defaults (``web/src/
referenceRules.ts``, ``web/src/castRules.ts``) must be the same values, and the page's same-name rule must give every
name of the shared table (``web/src/personKeyCases.ts``, also checked by ``web/src/pageRules.test.ts``) the key the
server gives it.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from fastapi.testclient import TestClient

from i_am_the_director_now.cast import geometry, triggers
from i_am_the_director_now.domain import references
from i_am_the_director_now.domain.coordinator_records import CLEAR_REASONS
from i_am_the_director_now.server import page_rules

from .test_api import BASE, Rig

WEB = Path(__file__).resolve().parents[2] / "web" / "src"


def _page_number(source: str, name: str) -> int:
    (value,) = re.findall(rf"^export let {name} = (\d+);$", source, re.M)
    return int(value)


def test_the_rules_are_the_values_the_server_enforces() -> None:
    rules = page_rules.rules()
    assert rules["references"] == {"max_references": references.MAX_REFERENCES, "max_subjects": references.MAX_SUBJECTS,
                                   "label_chars": references.MAX_LABEL_CHARS}  # fmt: skip
    assert re.compile(rules["cast"]["trigger_pattern"]).pattern == triggers.TRIGGER_RE.pattern
    assert rules["cast"]["buckets"] == {o: {"width": w, "height": h} for o, (w, h) in geometry.BUCKETS.items()}
    assert (rules["cast"]["min_box_side"], rules["cast"]["upscale_side"]) == (geometry.MIN_BOX_SIDE, geometry.UPSCALE_SIDE)


def test_the_api_serves_them(tmp_path) -> None:
    rig = Rig(tmp_path)
    with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE) as c:
        assert c.get("/").status_code == 200
        r = c.get("/api/page-rules")
    assert r.status_code == 200 and r.json() == page_rules.rules()


def test_the_pages_defaults_are_the_servers_values() -> None:
    rules = page_rules.rules()
    refs_ts = (WEB / "referenceRules.ts").read_text(encoding="utf-8")
    assert {"max_references": _page_number(refs_ts, "MAX_REFERENCES"), "max_subjects": _page_number(refs_ts, "MAX_SUBJECTS"),
            "label_chars": _page_number(refs_ts, "MAX_LABEL_CHARS")} == rules["references"]  # fmt: skip
    cast_ts = (WEB / "castRules.ts").read_text(encoding="utf-8")
    (pattern,) = re.findall(r"^export let TRIGGER_RE = /(.+)/;$", cast_ts, re.M)
    assert pattern == rules["cast"]["trigger_pattern"]
    (buckets,) = re.findall(r"^export const BUCKETS[^=]*= \{\n(.*?)\n\};$", cast_ts, re.M | re.S)
    page_buckets = {name: {"width": int(w), "height": int(h)} for name, w, h in
                    re.findall(r"^  (\w+): \{ width: (\d+), height: (\d+) \},$", buckets, re.M)}  # fmt: skip
    assert page_buckets == rules["cast"]["buckets"]
    assert _page_number(cast_ts, "MIN_BOX_SIDE") == rules["cast"]["min_box_side"]
    assert _page_number(cast_ts, "UPSCALE_SIDE") == rules["cast"]["upscale_side"]


def test_the_server_gives_every_name_of_the_shared_table_its_person_key() -> None:
    source = (WEB / "personKeyCases.ts").read_text(encoding="utf-8")
    table = json.loads(source[source.index("=", source.index("PERSON_KEY_CASES")) + 1:].strip().rstrip(";"))
    assert len(table) >= 10
    for name, key in table:
        assert (name, references.person_key(name)) == (name, key)


def test_the_page_words_every_reason_the_server_clears_the_queue_for() -> None:
    """#148: the page's one map of the queue's clearing reasons (``queueRules.ts``) has every reason the server sends,
    and only those (``web/src/queueRules.test.ts`` checks the words for each)."""
    source = (WEB / "queueRules.ts").read_text(encoding="utf-8")
    (body,) = re.findall(r"^const REASON_TEXT: Record<string, string> = \{\n(.*?)\n\};$", source, re.M | re.S)
    assert re.findall(r"^  (\w+): ", body, re.M) == list(CLEAR_REASONS)
    tests = (WEB / "queueRules.test.ts").read_text(encoding="utf-8")
    (listed,) = re.findall(r"^const SERVER_REASONS = \[(.*?)\];$", tests, re.M)
    assert re.findall(r'"(\w+)"', listed) == list(CLEAR_REASONS)