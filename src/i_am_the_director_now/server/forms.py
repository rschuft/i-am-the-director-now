"""Request bodies: the size limit per route and the multipart forms (images, labels, the seed form)."""

from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import dataclass
from typing import Any

from fastapi import HTTPException, Request
from python_multipart.exceptions import MultipartParseError
from python_multipart.multipart import MultipartParser, parse_options_header

import i_am_the_director_now.domain.references as refs
from i_am_the_director_now.domain.coordinator import MAX_TEXT_CHARS
from i_am_the_director_now.media.anchors import MAX_UPLOAD_BYTES


_log = logging.getLogger("i_am_the_director_now.server")

JSON_BODY_LIMIT = 64 << 10
PROMPT_BODY_LIMIT = 256 << 10  # a 12000-character prompt, JSON-escaped (\uXXXX) at worst 6 bytes a character
# The image, up to five reference images, multipart framing, the prompt and the labels.
SEED_BODY_LIMIT = (1 + refs.MAX_REFERENCES) * MAX_UPLOAD_BYTES + (256 << 10)
REFERENCE_BODY_LIMIT = MAX_UPLOAD_BYTES + (64 << 10)  # one reference image, its label and role
SEED_PROMPT_MAX_BYTES = MAX_TEXT_CHARS * 4
UNREADABLE = "the request could not be read; reload the page, then try again"


_SETTINGS_PROMPT_RE = re.compile(r"^/api/settings/prompts/[a-z_]{1,64}$")
_REFERENCE_IMAGE_RE = re.compile(r"^/api/references(?:/upload_[0-9a-f]{16}/image)?$")
_CAST_PHOTO_RE = re.compile(r"^/api/cast/actors/actor_[0-9a-f]{16}/photos$")
START_JOB_RE = re.compile(r"^start_[0-9a-f]{16}$")  # a starting image's job id
KEYFRAME_RE = re.compile(r"^k_[0-9a-f]{12}$")  # a keyframe (draft) id (W41)


def body_limit(path: str) -> int:
    if path == "/api/seed":
        return SEED_BODY_LIMIT
    if _REFERENCE_IMAGE_RE.match(path) or _CAST_PHOTO_RE.match(path) or path in (
            "/api/seed/frame", "/api/seed/start-image", "/api/keyframes/upload", "/api/keyframes/edit",
            "/api/keyframes/preview", "/api/storyboard/start"):  # one image (W41: a keyframe, or the starting picture
        # of a scene about to start; W44: the storyboard's starting picture, refused above 64 KiB since W42)
        return REFERENCE_BODY_LIMIT
    return PROMPT_BODY_LIMIT if _SETTINGS_PROMPT_RE.match(path) else JSON_BODY_LIMIT


# --- multipart seed form -----------------------------------------------------------------


@dataclass
class _Part:
    name: str | None = None
    data: bytearray | None = None
    header_field: bytearray | None = None
    header_value: bytearray | None = None


async def read_multipart(request: Request, *, files: dict[str, int], fields: tuple[str, ...], route: str,
                         limit: int) -> list[tuple[str, bytes]]:  # fmt: skip
    """Stream-parse ``multipart/form-data`` into ``(name, bytes)`` parts in body order.

    ``files``: image part names and how many of each may appear (each at most :data:`MAX_UPLOAD_BYTES`);
    ``fields``: small text parts (each at most :data:`SEED_PROMPT_MAX_BYTES`, at most once). Bounded in
    memory; nothing touches the disk here and no part is spooled to a system temp directory.
    """
    content_type, params = parse_options_header(request.headers.get("content-type"))
    boundary = params.get(b"boundary")
    if content_type != b"multipart/form-data" or not boundary:
        raise HTTPException(415, f"{route} takes multipart/form-data with an 'image' file")
    max_parts = sum(files.values()) + len(fields)
    parts: list[_Part] = []
    state: dict[str, Any] = {"part": None, "ended": False}

    def part_begin() -> None:
        if len(parts) >= max_parts:
            raise HTTPException(400, "too many form fields")
        state["part"] = _Part(data=bytearray(), header_field=bytearray(), header_value=bytearray())

    def header_field(data: bytes, start: int, end: int) -> None:
        state["part"].header_field += data[start:end]

    def header_value(data: bytes, start: int, end: int) -> None:
        state["part"].header_value += data[start:end]

    def header_end() -> None:
        part: _Part = state["part"]
        if bytes(part.header_field).lower() == b"content-disposition":
            disposition, options = parse_options_header(bytes(part.header_value))
            if disposition == b"form-data" and b"name" in options:
                part.name = options[b"name"].decode("utf-8", "replace")
        part.header_field, part.header_value = bytearray(), bytearray()

    def part_data(data: bytes, start: int, end: int) -> None:
        part: _Part = state["part"]
        assert part.data is not None
        part.data += data[start:end]
        if part.name in files and len(part.data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, f"the image exceeds {MAX_UPLOAD_BYTES} bytes")
        if part.name not in files and len(part.data) > SEED_PROMPT_MAX_BYTES:
            raise HTTPException(422, f"the seed prompt is longer than {MAX_TEXT_CHARS} characters")

    def part_end() -> None:
        parts.append(state["part"])

    def end() -> None:
        state["ended"] = True

    parser = MultipartParser(
        boundary,
        {"on_part_begin": part_begin, "on_part_data": part_data, "on_part_end": part_end,
         "on_header_field": header_field, "on_header_value": header_value, "on_header_end": header_end,
         "on_end": end},
        max_size=limit,
    )  # fmt: skip
    try:
        async for chunk in request.stream():
            if chunk:
                parser.write(chunk)
        parser.finalize()
    except MultipartParseError as exc:
        _log.warning("malformed multipart body: %s", exc)
        raise HTTPException(400, UNREADABLE) from None
    if not state["ended"]:
        raise HTTPException(400, "incomplete multipart body")
    names = (*files, *fields)
    counts: dict[str, int] = {}
    out: list[tuple[str, bytes]] = []
    for part in parts:
        if part.name not in names:
            _log.warning("unexpected form field %r; expected %s", part.name, ", ".join(names))
            raise HTTPException(400, UNREADABLE)
        counts[part.name] = counts.get(part.name, 0) + 1
        if counts[part.name] > files.get(part.name, 1):
            raise HTTPException(400, f"form field {part.name!r} given more than once")
        assert part.data is not None
        out.append((part.name, bytes(part.data)))
    return out


def _text_field(value: bytes, what: str) -> str:
    try:
        return value.decode("utf-8")
    except UnicodeDecodeError:
        raise HTTPException(422, f"the {what} is not valid UTF-8") from None


@dataclass(frozen=True)
class FormReference:
    """A reference image as received: its bytes, label, role and Face & hair switch (checked by the runtime)."""

    image: bytes
    label: str
    role: str
    face_only: bool = False  # the subject's Face & hair switch, set before the scene starts


def _reference_meta(raw: bytes | None, count: int) -> list[dict[str, Any]]:
    """The ``references`` part of a seed form: a JSON list of ``{"label", "role", "face_only"}`` (``face_only``
    optional, true or false: a subject's Face & hair switch), one per ``reference`` image."""
    if raw is None:
        if count:
            raise HTTPException(422, "reference images need a 'references' part with their labels and roles")
        return []
    try:
        meta = json.loads(_text_field(raw, "references part"))
    except json.JSONDecodeError:
        raise HTTPException(422, "'references' must be a JSON list of {label, role}") from None
    if not isinstance(meta, list) or not all(
        isinstance(m, dict) and set(m) <= {"label", "role", "face_only"} and isinstance(m.get("label"), str)
        and m.get("role", "subject") in ("subject", "background") and isinstance(m.get("face_only", False), bool)
        for m in meta
    ):  # fmt: skip
        raise HTTPException(422, "'references' must be a JSON list of {label, role}")
    if len(meta) != count:
        raise HTTPException(422, f"'references' lists {len(meta)} labels for {count} reference images")
    return meta


def _cast_part(raw: bytes | None) -> list[str]:
    """The ``cast`` part of a seed form: a JSON list of actor ids."""
    if raw is None:
        return []
    try:
        ids = json.loads(_text_field(raw, "cast part"))
    except json.JSONDecodeError:
        ids = None
    if not isinstance(ids, list) or len(ids) > refs.MAX_REFERENCES or not all(
            isinstance(i, str) and re.match(r"^actor_[0-9a-f]{16}$", i) for i in ids) or len(set(ids)) != len(ids):  # fmt: skip
        raise HTTPException(422, "'cast' must be a JSON list of distinct actor ids")
    return ids


def _cast_face_only_part(raw: bytes | None, cast: list[str]) -> list[str]:
    """The ``cast_face_only`` part of a seed form: the actors of its ``cast`` part whose Face & hair switch is on."""
    ids = _cast_part(raw)
    if any(i not in cast for i in ids):
        raise HTTPException(422, "'cast_face_only' may name only actors of the 'cast' part")
    return ids


def _flag(fields: dict[str, bytes], name: str) -> bool | None:
    if name not in fields:
        return None
    flag = fields[name].strip().lower()
    if flag not in (b"true", b"false", b"1", b"0"):
        raise HTTPException(422, f"'{name}' must be true or false")
    return flag in (b"true", b"1")


def _frame_part(raw: bytes | None) -> dict[str, float] | None:
    """The ``frame`` part of a seed form: ``{"x", "y", "w", "h"}``, the dragged crop window in the
    image's pixels (checked against the image by the runtime); absent: the app places it."""
    if raw is None:
        return None
    try:
        frame = json.loads(_text_field(raw, "frame part"))
    except json.JSONDecodeError:
        frame = None
    if not (isinstance(frame, dict) and set(frame) == {"x", "y", "w", "h"} and all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in frame.values())):  # fmt: skip
        raise HTTPException(422, "'frame' must be a JSON object {x, y, w, h} of numbers")
    return {k: float(v) for k, v in frame.items()}


async def read_seed_form(request: Request) -> tuple[bytes, str | None, bool, list[FormReference], list[str]]:
    """Fields ``image`` (required unless ``start_image``, W86 ``start_picture`` or ``storyboard``), ``seed_prompt``,
    ``direct`` (``true``/``false``: the director switch,
    default on = not direct) and up to five ``reference`` images with one ``references``
    part (a JSON list of ``{"label", "role", "face_only"}`` in the same order); a ``cast`` part (actor ids) and a
    ``cast_face_only`` part (those of them with Face & hair on, ``request.state.seed_cast_face_only``);
    a ``frame`` part (the dragged crop window, :func:`_frame_part`)."""
    parts = await read_multipart(request, files={"image": 1, "reference": refs.MAX_REFERENCES},
                                 fields=("seed_prompt", "direct", "references", "cast", "cast_face_only",
                                         "keyframe", "frame", "start_image", "start_picture", "download", "storyboard",
                                         "without_undone"),
                                 route="POST /api/seed", limit=SEED_BODY_LIMIT)  # fmt: skip
    fields = {name: data for name, data in parts if name != "reference"}
    images = [data for name, data in parts if name == "reference"]
    image = fields.get("image")
    start = fields.get("start_image")  # a Fit or Generate result instead of an image
    request.state.seed_start = None
    # W86 (C4): ``start_picture``, the kept starting picture (a draft id: the next new scene's, made by Fit or Generate).
    kept = fields.get("start_picture")
    request.state.seed_start_picture = None
    if kept is not None:
        if image or start is not None or "storyboard" in fields or "frame" in fields:
            raise HTTPException(422, "the kept starting picture goes alone (no image, start image, frame or storyboard)")
        draft = _text_field(kept, "start picture").strip()
        if not KEYFRAME_RE.match(draft):
            raise HTTPException(422, "'start_picture' must be a kept starting picture's id")
        request.state.seed_start_picture = draft
        image = b""
    # W42: ``storyboard=new``: the new scene's storyboard starts it (its starting picture, beat 1's words and keyframe;
    # the later beats queue behind the opening), so no picture, seed prompt or keyframe is sent with it.
    request.state.seed_storyboard = False
    request.state.seed_without_undone = False
    if "without_undone" in fields and "storyboard" not in fields:
        raise HTTPException(422, "'without_undone' goes with the storyboard only")
    if "storyboard" in fields:
        if _text_field(fields["storyboard"], "storyboard").strip() != "new":
            raise HTTPException(422, "'storyboard' is 'new' (the new scene's storyboard)")
        if image or start is not None or "seed_prompt" in fields or "keyframe" in fields or "frame" in fields:
            raise HTTPException(422, "the storyboard brings its own picture, words and keyframe")
        request.state.seed_storyboard = True
        # W86 (ruling C1): the user went on: beats whose end picture is undone are sent without one.
        request.state.seed_without_undone = bool(_flag(fields, "without_undone"))
        image = b""
    elif start is not None:
        if image:
            raise HTTPException(422, "send an 'image' or a 'start_image', not both")
        job_id = _text_field(start, "start image").strip()
        if not START_JOB_RE.match(job_id):
            raise HTTPException(422, "'start_image' must be a starting image's job id")
        request.state.seed_start = job_id
        image = b""
    elif not image and kept is None:
        raise HTTPException(422, "an 'image' file is required")
    prompt: str | None = None
    if "seed_prompt" in fields:
        prompt = _text_field(fields["seed_prompt"], "seed prompt")
        if len(prompt) > MAX_TEXT_CHARS:
            raise HTTPException(422, f"the seed prompt is longer than {MAX_TEXT_CHARS} characters")
    direct = False
    if "direct" in fields:
        flag = fields["direct"].strip().lower()
        if flag not in (b"true", b"false", b"1", b"0"):
            raise HTTPException(422, "'direct' must be true or false")
        direct = flag in (b"true", b"1")
    meta = _reference_meta(fields.get("references"), len(images))
    if any(not data for data in images):
        raise HTTPException(422, "a reference image is empty")
    references = [FormReference(data, m["label"], m.get("role", "subject"), m.get("face_only", False))
                  for data, m in zip(images, meta)]  # fmt: skip
    request.state.seed_keyframe = None  # W41: the opening's end keyframe (a draft id; absent: none)
    if "keyframe" in fields:
        keyframe = _text_field(fields["keyframe"], "keyframe").strip()
        if not KEYFRAME_RE.match(keyframe):
            raise HTTPException(422, "'keyframe' must be a keyframe's id")
        request.state.seed_keyframe = keyframe
    request.state.seed_download = _flag(fields, "download")  # W16: the answer to downloading models (absent: ask)
    request.state.seed_frame = _frame_part(fields.get("frame"))  # the dragged crop window
    cast = _cast_part(fields.get("cast"))
    request.state.seed_cast_face_only = _cast_face_only_part(fields.get("cast_face_only"), cast)
    return image, prompt, direct, references, cast


async def read_reference_form(request: Request, *, with_meta: bool) -> tuple[bytes, str | None, str | None]:
    """``image`` (required) and, when adding, ``label`` (required), ``role`` (default subject) and ``face_only``
    (``true``/``false``, default off: the subject's Face & hair switch, ``request.state.reference_face_only``)."""
    fields = ("label", "role", "face_only") if with_meta else ()
    parts = dict(await read_multipart(request, files={"image": 1}, fields=fields, route="this route",
                                      limit=REFERENCE_BODY_LIMIT))  # fmt: skip
    image = parts.get("image")
    if not image:
        raise HTTPException(422, "an 'image' file is required")
    if not with_meta:
        return image, None, None
    request.state.reference_face_only = bool(_flag(parts, "face_only"))
    label = _text_field(parts["label"], "label") if "label" in parts else ""
    role = _text_field(parts["role"], "role") if "role" in parts else "subject"
    return image, label, role
