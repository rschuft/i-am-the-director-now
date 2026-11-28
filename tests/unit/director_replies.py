"""Director replies in the W22 reply form (steering/director.py ``parse_direction_reply``), for fake transports."""

from i_am_the_director_now.steering.director import SceneDescription

WOMAN = "A woman with long dark hair wears a light grey hooded parka."
CAFE = "A dim cafe with a round wooden table, empty chairs and a wooden railing in warm light."
PROMPT = (
    "A woman with long dark hair in a light grey hooded parka sits at a round wooden table in a dim cafe. She lays "
    "plates and cutlery on the table, then settles into calm breathing. The camera holds still and the framing stays "
    "as in the first frame. Soft tableware sounds fill the quiet room."
)


def reply(prompt: str = PROMPT, *, persons: tuple[str, ...] = (WOMAN,), place: str = CAFE, changes: str = "none",
          people: int | None = None) -> str:  # fmt: skip
    """One direction reply: the Changes line, the scene description, the Prompt line."""
    count = len(persons) if people is None else people
    return "\n".join([f"Changes: {changes}", f"People: {count}", *persons, f"Place: {place}", f"Prompt: {prompt}"])


def description(persons: tuple[str, ...] = (WOMAN,), place: str = CAFE) -> str:
    """The scene description such a reply stores (its canonical reply form)."""
    return SceneDescription(len(persons), tuple(persons), place).canonical()
