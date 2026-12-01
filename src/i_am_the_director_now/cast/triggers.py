"""Actor trigger tokens: rare, stable, unique, derived from the actor's name; editable.

A trigger is the one word an identity LoRA is trained on (L1b prepends it to every caption: ``"<trigger> " +
caption``) and the word a bound LoRA's prompts carry. It is generated once, when the actor is created, and is
then stable: renaming the actor keeps it (a trained LoRA depends on it); the user may edit it.

**Rule** (:func:`generate`): the name folded to ASCII letters (accents dropped, everything else removed), its
first five letters (``cast`` when none remain), then three consonants drawn from SHA-256 of the casefolded name
(``"#<n>"`` appended for the n-th retry). ``"Anna Berg"`` gives ``anna`` + three consonants, e.g. ``annakzq``: a
word no caption or prompt uses by accident, and the same name always proposes the same token. When the token is
already another actor's, the next ``n`` is tried, so triggers stay unique (compared case-insensitively).

**Valid trigger** (:func:`checked`): 4..24 characters, lowercase ASCII letters and digits, starting with a letter
(one token: no spaces, no punctuation), unique among the actors.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Iterable

from i_am_the_director_now.domain.user_error import UserError

_CONSONANTS = "bcdfghjklmnpqrstvwxz"
TRIGGER_RE = re.compile(r"^[a-z][a-z0-9]{3,23}$")
BASE_LETTERS = 5
SUFFIX_LETTERS = 3


class TriggerRejected(UserError, ValueError):
    """A trigger the user typed cannot be used; the message is user-facing."""


def _letters(name: str) -> str:
    folded = unicodedata.normalize("NFKD", name)
    return "".join(ch for ch in folded.lower() if "a" <= ch <= "z")


def _suffix(name: str, attempt: int) -> str:
    seed = name.casefold().strip() + (f"#{attempt}" if attempt else "")
    digest = hashlib.sha256(seed.encode("utf-8")).digest()
    return "".join(_CONSONANTS[b % len(_CONSONANTS)] for b in digest[:SUFFIX_LETTERS])


def generate(name: str, taken: Iterable[str] = ()) -> str:
    """The trigger proposed for a new actor called ``name``, unique among ``taken``."""
    used = {t.casefold() for t in taken}
    base = _letters(name)[:BASE_LETTERS] or "cast"
    for attempt in range(1000):
        token = base + _suffix(name, attempt)
        if token not in used:
            return token
    raise RuntimeError("no free trigger")  # 20**3 suffixes per name: unreachable in practice


def checked(trigger: object, taken: Iterable[str] = ()) -> str:
    """A trigger as stored (trimmed, lowercase), or :class:`TriggerRejected` with the reason."""
    if not isinstance(trigger, str):
        raise TriggerRejected("a trigger is a single word")
    token = trigger.strip().lower()
    if not TRIGGER_RE.match(token):
        raise TriggerRejected("a trigger is one word of 4-24 lowercase letters and digits, starting with a letter "
                              "(for example annakzq)")  # fmt: skip
    if token in {t.casefold() for t in taken}:
        raise TriggerRejected(f"the trigger {token!r} is already another actor's; triggers must be unique")
    return token
