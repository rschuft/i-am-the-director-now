"""W20: a direction of several lines, as it goes on (steering/typed_words.py)."""

from __future__ import annotations

import pytest

from i_am_the_director_now.steering.typed_words import as_sent

LINES = "Wren looks up\nshe smiles\nThe camera slowly pushes in.\nThe camera pans slowly to the left."


def test_the_director_gets_the_words_verbatim_line_breaks_kept() -> None:
    assert as_sent(LINES, director=True) == LINES
    assert as_sent("  a\r\n\nb  ", director=True) == "  a\r\n\nb  "


def test_ltx_gets_one_paragraph_with_a_period_only_where_a_line_lacks_one() -> None:
    assert as_sent(LINES, director=False) == (
        "Wren looks up. she smiles. The camera slowly pushes in. The camera pans slowly to the left.")
    assert as_sent("she waves\nThe camera stays still.", director=False) == "she waves. The camera stays still."
    assert as_sent("The camera stays still.\nshe waves", director=False) == "The camera stays still. she waves"


@pytest.mark.parametrize("line", ["Run!", "Why?", "Wait…", 'She says "go."', "(he nods.)", "first,", "then;",
                                  "she says:", "她笑了。"])  # fmt: skip
def test_a_line_that_ends_in_punctuation_is_joined_as_it_is(line: str) -> None:
    assert as_sent(f"{line}\nnext", director=False) == f"{line} next"


def test_blank_lines_and_line_end_spaces_go_and_nothing_else_changes() -> None:
    assert as_sent("  Wren  waves \r\n\r\n  The camera tilts slowly up.  \n", director=False) == (
        "Wren  waves. The camera tilts slowly up.")


def test_text_of_one_line_is_sent_exactly_as_typed() -> None:
    for text in ("  A woman lifts a red cup.  ", "she waves", ""):
        assert as_sent(text, director=False) == text
