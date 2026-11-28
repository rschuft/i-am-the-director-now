"""Clothing in a Face only person's description: the words, and the code rule that takes them out.

A reference with Face only on (``domain/references.py``) is described by its face, hair, age, build and glasses only:
its clothing must never reach the scene's description, so that the outfit in the picture does not bleed into the
scene. The director is asked for that (``director.FACE_ONLY_ROLE``), but a small model asked to leave something out
sometimes writes it anyway (the description request it shares asks for each garment), so this rule is applied in code
to every Face only description before it is used: :func:`without_clothing`.

The rule works on phrases, not single words, so that what remains still reads as a sentence: each sentence is split
at commas, semicolons and the joining words a description uses (``and``, ``with``, ``wearing``, ``in``, ``over``,
``under``, ``plus``, ...), and every piece that names clothing (:data:`CLOTHING_WORDS`, a garment, footwear, a hat, a
bag or a piece of jewellery, or a word that says what someone is dressed in) is dropped with the joining word before
it. A sentence left without a person in it is dropped whole. Glasses are not clothing here: the Owner asked for them.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable

# Garments, footwear, headwear, accessories worn on the body, and the words that say what someone wears.
CLOTHING_WORDS = frozenset("""
    apron anorak attire backpack bag bags bandana beanie belt beret bikini blazer blouse bodysuit boot boots bowtie bra
    bracelet bracelets brooch buttons cap cape cardigan cloak clothes clothing coat coats collar collared costume
    crewneck denim dress dressed dresses dungarees earring earrings fleece garment garments gilet glove gloves gown
    handbag hat hats headband heels helmet hood hooded hoodie jacket jackets jeans jersey jewellery jewelry jumper
    jumpsuit kimono lanyard leggings lingerie loafers mittens necklace necklaces neckline outfit overalls pants parka
    pendant pocket pockets polo poncho purse pullover raincoat robe sandals sari scarf shawl shirt shirts shoe shoes
    shorts skirt sleeve sleeved sleeveless sleeves slippers sneakers socks stockings strap straps suit sundress sweater
    sweatshirt swimsuit tank tie tights trainers trench trousers tshirt t-shirt tunic turtleneck tuxedo uniform vest
    waistcoat wardrobe wetsuit windbreaker wristwatch zip zipper zipped
""".split())  # fmt: skip
# "top" is a garment ("a white top") but also a place ("the top of her head"): a garment only when no "of" follows.
_TOP_RE = re.compile(r"\btops?\b(?!\s+of\b)", re.IGNORECASE)
_WORD_RE = re.compile(r"[A-Za-z]+(?:-[A-Za-z]+)*")
# Where a description joins one thing to the next: the piece starts at the joining word.
_JOIN_RE = re.compile(
    r"\s*[,;:]\s*|\s+(?=(?:and|with|wearing|wears|in|over|under|plus|beneath|underneath|topped|paired|dressed|clad"
    r"|sporting|layered|along)\b)",
    re.IGNORECASE,
)
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
_JOINERS = ("and", "with", "plus", "along")
# A person or a part of one: a sentence without any of these after the cut says nothing about the person.
_PERSON_RE = re.compile(
    r"\b(?:he|she|they|his|her|their|man|woman|men|women|girl|boy|child|teenager|teen|person|adult|lady|gentleman"
    r"|face|hair|beard|moustache|mustache|eyes|eyebrows|skin|glasses|spectacles|build|frame|features|complexion"
    r"|jaw|cheeks|nose|lips|freckles|forehead|years|age|aged|in (?:his|her|their) \w+s)\b",
    re.IGNORECASE,
)


def clothing_words(text: str) -> list[str]:
    """The clothing words in ``text``, in order (empty: none)."""
    found = [w for w in _WORD_RE.findall(text) if w.lower() in CLOTHING_WORDS]
    found += [m.group(0) for m in _TOP_RE.finditer(text)]
    return found


def mentions_clothing(text: str) -> bool:
    return bool(clothing_words(text))


# Joining words that continue a garment's phrase ("a grey hoodie under a yellow raincoat", "dressed in yellow"): a
# piece starting with one right after a dropped piece goes with it.
_CONTINUATIONS = frozenset(("in", "over", "under", "beneath", "underneath", "topped", "paired", "layered", "clad",
                            "dressed"))  # fmt: skip
COLOURS = frozenset("""
    beige black blue brown burgundy charcoal cream crimson golden gold green grey gray indigo khaki lavender lilac
    magenta maroon mustard navy olive orange pink purple red rust scarlet silver tan teal turquoise violet white yellow
""".split())  # fmt: skip
_COLOUR_FILLERS = frozenset(("in", "a", "an", "all", "bright", "dark", "light", "pale", "deep", "and", "head", "to",
                             "toe", "shades", "of", "colours", "colors"))  # fmt: skip


_BARE_SUBJECT_RE = re.compile(r"^(?:and\s+)?(?:he|she|they|it|who|which|that)(?:\s+(?:is|are|was|were|also|is also))?$",
                              re.IGNORECASE)  # fmt: skip


_DANGLING_RE = re.compile(r"(?:^|\s)(?:a|an|the|wearing|wears|wore|in|with|and|over|under|his|her|their)$",
                          re.IGNORECASE)  # fmt: skip
# A subject whose verb phrase was the garment: "The person is" of "The person is wearing a green shirt".
_AUX_END_RE = re.compile(r"^(?P<head>.*?\S)\s+(?:is|are|was|were)(?:\s+also)?$", re.IGNORECASE)


def _rejoined_verbs(entries: list[tuple[str, str, bool]]) -> list[tuple[str, str, bool]]:
    """A subject left without its verb by a dropped garment phrase, joined to the piece that goes on after it: "The
    person is" + "wearing a green shirt" (dropped) + "and has a serious expression" -> "The person has a serious
    expression"; a continuation in "-ing" keeps the verb ("She is" ... "and smiling" -> "She is smiling"). Without such
    a continuation the entries are unchanged (the subject is then dropped as saying nothing)."""
    out: list[tuple[str, str, bool]] = []
    i = 0
    while i < len(entries):
        punct, piece, keep = entries[i]
        found = _AUX_END_RE.match(piece) if keep else None
        j = i + 1
        while j < len(entries) and not entries[j][2]:
            j += 1
        if found and i + 1 < j < len(entries) and not entries[j][0]:
            first, _, rest = entries[j][1].partition(" ")
            if first.lower() == "and" and rest:
                head = piece if rest.split(" ", 1)[0].lower().endswith("ing") else found.group("head")
                out.append((punct, f"{head} {rest}", True))
                i = j + 1
                continue
        out.append((punct, piece, keep))
        i += 1
    return out


def _names_clothing(piece: str) -> bool:
    """A piece that names clothing, or says only the colours someone is in ("in bright yellow")."""
    if mentions_clothing(piece):
        return True
    words = [w.lower() for w in _WORD_RE.findall(piece)]
    return bool(words) and words[0] == "in" and any(w in COLOURS for w in words) and \
        all(w in COLOURS or w in _COLOUR_FILLERS for w in words)


def _pieces(sentence: str) -> list[tuple[str, str]]:
    """``(punctuation before it, piece)`` for each non-empty piece of a sentence: the punctuation is ``,`` ``;`` ``:``
    or empty (the first piece, or a piece that starts with its joining word)."""
    out: list[tuple[str, str]] = []
    last, sep = 0, ""
    for match in _JOIN_RE.finditer(sentence):
        out.append((sep, sentence[last : match.start()]))
        sep, last = match.group(0).strip(), match.end()
    out.append((sep, sentence[last:]))
    return [(s, p.strip()) for s, p in out if p.strip()]


def _sentence_without_clothing(sentence: str, names: Callable[[str], bool] = _names_clothing) -> str:
    """One sentence with its clothing pieces dropped (see the module); "" when nothing about the person is left, or
    when the sentence is about a garment (its first piece names one and the rest continues that piece). ``names``:
    which pieces are clothing (default: any that names clothing)."""
    body = sentence.strip()
    end = body[-1] if body and body[-1] in ".!?" else ""
    body = body[:-1].rstrip() if end else body
    entries: list[tuple[str, str, bool]] = []  # (punctuation, piece, kept)
    dropping = False  # the piece before named clothing: a piece continuing its phrase goes with it
    for i, (punct, piece) in enumerate(_pieces(body)):
        word = piece.split(" ", 1)[0].lower()
        if names(piece):
            dropping = True
            entries.append((punct, piece, False))
            continue
        if dropping and not punct and word in _CONTINUATIONS:
            entries.append((punct, piece, False))
            continue
        if i > 0 and not any(k for _, _, k in entries) and not punct:  # the first piece was a garment; this continues it
            return ""
        dropping = False
        entries.append((punct, piece, True))
    entries = _rejoined_verbs(entries)
    # A piece the dropped one completed says nothing: a subject without its verb ("She" of "She wears a yellow
    # raincoat", "The person is" of "The person is wearing a green shirt"), or words that end on an article or a
    # joining word ("wearing a").
    kept = [(punct, piece) for i, (punct, piece, keep) in enumerate(entries)
            if keep and not ((i + 1 == len(entries) or not entries[i + 1][2])
                             and (_BARE_SUBJECT_RE.match(piece) or _DANGLING_RE.search(piece)
                                  or _AUX_END_RE.match(piece)))]  # fmt: skip
    if not kept:
        return ""
    text = kept[0][1]
    for punct, piece in kept[1:]:
        text += f"{punct} {piece}" if punct else f" {piece}"
    # A piece left at the start of the sentence with its joining word ("with short hair") drops the word.
    first, _, rest = text.partition(" ")
    if first.lower() in _JOINERS and rest:
        text = rest
    text = text.strip(" ,;:")
    if not text or not _PERSON_RE.search(text):
        return ""
    return text[:1].upper() + text[1:] + (end or ".")


# Glasses said to be absent ("a face with no glasses", "does not wear glasses"): a video model reads the word, not the
# "no", and draws glasses (W15: both Face only renders wore them). Such a mention says nothing worth keeping.
_NO_GLASSES = r"(?:glasses|spectacles|eyeglasses|eyewear)\b"
_NEGATED_GLASSES_RE = re.compile(
    r"(?:,?\s+and\s+(?:a|her|his|their)\s+face)?,?\s+(?:with\s+no|without(?:\s+any)?|and\s+no)\s+" + _NO_GLASSES
    + r"|,?\s+and\s+(?:does|do)(?:\s+not|n't)\s+wear\s+(?:any\s+)?" + _NO_GLASSES
    # W17: "..., and has no glasses" after other features (the sentence keeps them); alone, the sentence goes below.
    + r"|(?:,\s+(?:and\s+)?|\s+and\s+)(?:has|have)\s+no\s+" + _NO_GLASSES,
    re.IGNORECASE,
)  # fmt: skip
_NEGATED_GLASSES_SENTENCE_RE = re.compile(
    r"^(?:no\s+" + _NO_GLASSES + r"|.*\b(?:does|do|is|are)(?:\s+not|n't)\s+wear(?:ing)?\s+(?:any\s+)?" + _NO_GLASSES
    + r"|.*\bhas\s+no\s+" + _NO_GLASSES + r")",
    re.IGNORECASE,
)  # fmt: skip


def without_negated_glasses(text: str) -> str:
    """``text`` without any mention of glasses being absent (the phrase, or a sentence that only says so)."""
    sentences = [s for s in _SENTENCE_RE.split(" ".join(text.split())) if s.strip()]
    kept = [_NEGATED_GLASSES_RE.sub("", s) for s in sentences]
    return " ".join(s for s in kept if not _NEGATED_GLASSES_SENTENCE_RE.match(s))


def without_clothing(text: str) -> str:
    """``text`` with every phrase that names clothing taken out (see the module), and any mention of glasses being
    absent (:func:`without_negated_glasses`); a sentence left without the person is dropped. The result names no
    clothing word (:func:`mentions_clothing` is False); it may be empty."""
    sentences = [s for s in _SENTENCE_RE.split(without_negated_glasses(text)) if s.strip()]
    out = [kept for s in sentences if (kept := _sentence_without_clothing(s))]
    result = " ".join(out)
    assert not mentions_clothing(result), result  # every kept piece was checked
    return result


def without_garments(text: str, garments: Iterable[str]) -> str:
    """``text`` with the phrases that name one of ``garments`` (clothing words, any case) taken out, the same way
    :func:`without_clothing` takes out all clothing (W22: a garment only a Face only person's picture shows, in the
    director's description and prompt). A sentence that names none of them is kept as it is; one left without the
    person is dropped."""
    wanted = {g.casefold() for g in garments}

    def names(piece: str) -> bool:
        return any(w.casefold() in wanted for w in clothing_words(piece))

    out = []
    for sentence in (s for s in _SENTENCE_RE.split(" ".join(text.split())) if s.strip()):
        if not names(sentence):
            out.append(sentence)
        elif kept := _sentence_without_clothing(sentence, names):
            out.append(kept)
    return " ".join(out)
