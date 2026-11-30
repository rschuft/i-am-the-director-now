"""The rules the page checks before it sends anything, served by the code that enforces them (``GET /api/page-rules``).

The page checks a reference set and a Cast box or trigger as it is edited, to spare a round trip; the server checks
them again and its answer is final. So that both apply one rule, every value comes from the module that enforces it:

* **references** (``domain/references.py``): how many references a scene holds, how many people (photos with the same
  name are one person: :func:`~i_am_the_director_now.domain.references.person_key`), and a name's length.
* **cast** (``cast/triggers.py``, ``cast/geometry.py``): the pattern a trigger word matches, the crop bucket of each
  orientation, a box's shortest side, and the short side under which a crop is enlarged.
* **director** (``host_memory.py``, W59): whether the director's switch starts on when the user never chose
  (``default_on``), and the line beside it on a PC too small for that (``off_note`` while it is off for that reason,
  ``on_note`` while it is on; None elsewhere). The page has no default of its own here: it waits for this answer.

The page (``web/src/pageRules.ts``) starts with the same values as safe defaults and takes these once they load;
``tests/unit/test_page_rules.py`` checks that the page's defaults and its same-name rule match these.
"""

from __future__ import annotations

from typing import Any


def rules(memory: Any = None) -> dict[str, Any]:
    """What ``GET /api/page-rules`` serves (``memory``: the computer's, ``host_memory.Memory``, or None)."""
    from i_am_the_director_now import host_memory
    from i_am_the_director_now.cast import geometry, triggers
    from i_am_the_director_now.domain import references as refs

    off_note, on_note = host_memory.director_notes(memory)
    return {
        "director": {"default_on": not host_memory.director_starts_off(memory), "off_note": off_note,
                     "on_note": on_note},
        "references": {"max_references": refs.MAX_REFERENCES, "max_subjects": refs.MAX_SUBJECTS,
                       "label_chars": refs.MAX_LABEL_CHARS},
        "cast": {"trigger_pattern": triggers.TRIGGER_RE.pattern,
                 "buckets": {name: {"width": w, "height": h} for name, (w, h) in geometry.BUCKETS.items()},
                 "min_box_side": geometry.MIN_BOX_SIDE, "upscale_side": geometry.UPSCALE_SIDE},
    }  # fmt: skip
