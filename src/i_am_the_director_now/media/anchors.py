"""Canonical scene anchors: immutable, lossless, metadata-free RGB PNGs at the output canvas.

Two sources produce an anchor:

* :func:`extract_last_frame` - the next anchor of an action is the LAST PRESENTATION FRAME
  of the packaged (browser-served) MP4 as a player shows it. FFmpeg decodes the whole file
  in presentation order (edit lists honoured, no seeking) and keeps exactly frame
  ``frames - 1`` (the ffprobe-decoded count of that same file); the output must be exactly
  one ``width x height`` RGB frame. YUV -> RGB uses the stream's matrix (BT.709 when the
  stream does not say; upstream ``encode_video`` and the re-encode path both tag BT.709),
  limited -> full range, full-precision chroma.
* :func:`normalize_upload` - an uploaded still becomes a literal anchor (A0, image only)
  or the literal first frame of a seeded opening. It is decoded the way upstream
  ``media_io.decode_image`` feeds an image to LTX (EXIF orientation applied - all eight orientations, where upstream
  handles only the three rotations - embedded ICC profile converted to sRGB, RGB), then
  fitted with upstream's conditioning geometry, ``resize_and_center_crop``:
  scale to COVER the canvas (``ceil(src * max(H/src_h, W/src_w))``) and center-crop
  (``(new - target) // 2``). No padding is ever invented. The starting image's cut may
  slide along the overflowing axis instead (``framing``: around its faces, or where the user dragged it,
  ``media/framing.py``); the scale, size and pixels-only PNG are unchanged. Because the anchor is already
  576x320, upstream's own resize of it at the final stage is an identity. The resampling
  filter is antialiased Lanczos (upstream's bilinear tensor interpolation has no
  antialiasing, which would alias a large photo; geometry is identical).

Either way the anchor PNG is written once from raw pixels (no EXIF/ICC/text chunks), its
SHA-256 is its identity, and it is never rewritten.

:func:`normalize_reference` stores a scene reference image the same way - the same
upload guard, decode, orientation and sRGB conversion, a fresh metadata-free PNG written once - but
never crops it: its long side is scaled down to at most :data:`MAX_REFERENCE_SIDE` (never up).
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import time
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image, ImageCms, ImageOps, UnidentifiedImageError

from i_am_the_director_now.domain.user_error import UserError
from i_am_the_director_now.inference import recipe
from i_am_the_director_now.media import framing as framings
from i_am_the_director_now.media.ffmpeg import DEFAULT_TIMEOUT_S, FFmpegTools, ffmpeg_args, probe, run_tool

_log = logging.getLogger("i_am_the_director_now.anchors")

ANCHOR_SUFFIX = ".png"
MAX_UPLOAD_BYTES = 32 << 20
MAX_UPLOAD_PIXELS = 50_000_000
# The formats an upload may be in (PIL's name -> MIME type; the page converts any other it can decode).
UPLOAD_FORMATS = {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp"}
MIN_UPLOAD_SIDE = 64
MAX_REFERENCE_SIDE = 2048  # a reference image's long side after normalization
PNG_COMPRESS_LEVEL = 6

# ffprobe color_space -> swscale matrix name. Anything else (including "unknown") is
# treated as BT.709, which is what upstream encode_video and our re-encode path write.
_MATRICES = {"bt709": "bt709", "bt470bg": "bt601", "smpte170m": "bt601", "fcc": "fcc", "smpte240m": "smpte240m"}
_SRGB = ImageCms.createProfile("sRGB")


class AnchorError(ValueError):
    """An anchor could not be derived (a picture that cannot be used, wrong frame, write-once violation)."""


class PictureRejected(UserError, AnchorError):
    """A picture the user gave cannot be used; the message is user-facing."""


@dataclass(frozen=True)
class AnchorImage:
    path: Path
    sha256: str
    width: int
    height: int
    bytes: int
    source: str  # "action_last_frame" | "upload"
    frame_index: int | None  # presentation index in the source video, for action anchors
    extract_ms: float

    def to_json(self) -> dict[str, Any]:
        return {
            "file": self.path.name,
            "sha256": self.sha256,
            "width": self.width,
            "height": self.height,
            "bytes": self.bytes,
            "source": self.source,
            "frame_index": self.frame_index,
            "format": "png/rgb24",
        }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_png_once(pixels: bytes, size: tuple[int, int], dest: Path) -> tuple[str, int]:
    """Write RGB ``pixels`` as a fresh PNG at ``dest`` (never overwriting); return sha/bytes."""
    dest = Path(dest)
    if dest.suffix.lower() != ANCHOR_SUFFIX:
        raise AnchorError(f"anchor must be a {ANCHOR_SUFFIX} file: {dest}")
    if dest.exists():
        raise AnchorError(f"anchor {dest} already exists; anchors are written once")
    image = Image.frombytes("RGB", size, pixels)  # fresh image: no info, EXIF or ICC to carry
    partial = dest.with_name(dest.name + ".partial")
    try:
        with open(partial, "wb") as fh:
            image.save(fh, format="PNG", optimize=False, compress_level=PNG_COMPRESS_LEVEL)
            fh.flush()
            os.fsync(fh.fileno())
        if dest.exists():
            raise AnchorError(f"anchor {dest} appeared while writing; anchors are written once")
        os.replace(partial, dest)
    finally:
        partial.unlink(missing_ok=True)
    return sha256_file(dest), dest.stat().st_size


def _matrix(color_space: str) -> str:
    return _MATRICES.get(color_space, "bt709")


def rgb24_filter(color_space: str) -> str:
    """The decode-to-RGB filter every anchor and seam comparison uses (stream matrix, tv -> pc)."""
    return (
        f"scale=in_color_matrix={_matrix(color_space)}:in_range=tv:out_range=pc"
        ":flags=accurate_rnd+full_chroma_int+bilinear,format=rgb24"
    )


def extract_last_frame(
    tools: FFmpegTools,
    video: Path,
    dest: Path,
    *,
    frames: int | None = None,
    width: int | None = None,
    height: int | None = None,
    color_space: str | None = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    index: int | None = None,
) -> AnchorImage:
    """Extract the exact last presentation frame of ``video`` as the canonical next anchor (``index``: that frame
    instead, 0-based; W41's keyframe picked from a segment or a preview).

    ``frames``/``width``/``height``/``color_space`` come from an ffprobe of this same file
    (the packaging validation already ran one); when omitted the file is probed here.
    """
    started = time.perf_counter()
    video, dest = Path(video), Path(dest)
    if None in (frames, width, height, color_space):
        info = probe(tools, video, timeout_s=timeout_s)
        if info.video is None:
            raise AnchorError(f"{video} has no video stream")
        v = info.video
        frames, width, height, color_space = v.frames, v.width, v.height, v.color_space
    assert frames is not None and width is not None and height is not None and color_space is not None
    if frames < 1 or width < 1 or height < 1:
        raise AnchorError(f"{video}: cannot take a last frame of {frames} frames at {width}x{height}")
    last = frames - 1 if index is None else int(index)
    if not 0 <= last < frames:
        raise AnchorError(f"{video}: frame {last} is outside 0..{frames - 1}")
    raw = dest.with_name(dest.name + ".rgb.partial")
    vf = f"select=eq(n\\,{last}),{rgb24_filter(color_space)}"
    try:
        run_tool(
            ffmpeg_args(
                tools, "-y", "-i", str(video), "-map", "0:v:0", "-an", "-sn", "-dn",
                "-fps_mode", "passthrough", "-vf", vf, "-frames:v", "1",
                "-f", "rawvideo", "-pix_fmt", "rgb24", str(raw),
            ),
            cwd=dest.parent,
            timeout_s=timeout_s,
        )  # fmt: skip
        pixels = raw.read_bytes() if raw.exists() else b""
    finally:
        raw.unlink(missing_ok=True)
    if len(pixels) != width * height * 3:
        raise AnchorError(
            f"{video}: decoding frame {last} produced {len(pixels)} bytes, expected one {width}x{height} RGB frame"
        )
    sha, size = _write_png_once(pixels, (width, height), dest)
    elapsed = (time.perf_counter() - started) * 1000.0
    return AnchorImage(dest, sha, width, height, size, "action_last_frame", last, elapsed)


def _cover_crop_box(
    src_w: int, src_h: int, width: int, height: int
) -> tuple[tuple[int, int], tuple[int, int, int, int]]:
    """Upstream ``resize_and_center_crop`` geometry: cover-scale size and crop box."""
    scale = max(height / src_h, width / src_w)
    new_w, new_h = math.ceil(src_w * scale), math.ceil(src_h * scale)
    left, top = (new_w - width) // 2, (new_h - height) // 2
    return (new_w, new_h), (left, top, left + width, top + height)


def _decoded_upload(source: Path) -> Image.Image:
    """An uploaded still decoded as a viewer shows it (orientation, sRGB, RGB), after the upload guard.

    Guards: at most :data:`MAX_UPLOAD_BYTES` and :data:`MAX_UPLOAD_PIXELS` (checked from
    the header, before decoding), at least :data:`MIN_UPLOAD_SIDE` per side, PNG/JPEG/WebP
    only.
    """
    source = Path(source)
    try:
        size = source.stat().st_size
    except OSError as exc:
        _log.warning("upload not read: %s: %s", type(exc).__name__, exc)
        raise PictureRejected("its file could not be read; add it again") from None
    if not 0 < size <= MAX_UPLOAD_BYTES:
        raise PictureRejected(f"upload must be 1..{MAX_UPLOAD_BYTES} bytes, got {size}")
    try:
        with Image.open(source) as opened:
            if opened.format not in UPLOAD_FORMATS:
                raise PictureRejected(f"upload must be PNG, JPEG or WebP, got {opened.format}")
            src_w, src_h = opened.size
            if src_w * src_h > MAX_UPLOAD_PIXELS:
                raise PictureRejected(f"upload has {src_w}x{src_h} pixels; the limit is {MAX_UPLOAD_PIXELS}")
            if min(src_w, src_h) < MIN_UPLOAD_SIDE:
                raise PictureRejected(f"upload is {src_w}x{src_h}; each side must be at least {MIN_UPLOAD_SIDE}")
            image = ImageOps.exif_transpose(opened)  # orientation as a viewer shows it
            icc = opened.info.get("icc_profile")
            return _to_srgb_rgb(image, icc)
    except Image.DecompressionBombError:
        raise PictureRejected(f"it has too many pixels; the limit is {MAX_UPLOAD_PIXELS}") from None
    except (UnidentifiedImageError, OSError) as exc:
        _log.warning("upload not decoded: %s: %s", type(exc).__name__, exc)
        raise PictureRejected("it could not be read as a picture; use a PNG, JPEG or WebP file") from None


def normalize_upload(
    source: Path,
    dest: Path,
    *,
    width: int = recipe.WIDTH,
    height: int = recipe.HEIGHT,
    framing: framings.Framing | None = None,
) -> AnchorImage:
    """Decode an uploaded still and write it as a canonical ``width x height`` anchor PNG.

    The upload guard of :func:`_decoded_upload` applies. Metadata never survives: the output is
    rebuilt from pixels. ``framing``: where the cut lies (made for this image and size);
    None: upstream's centred cut, as before.
    """
    started = time.perf_counter()
    image = _decoded_upload(source)
    (new_w, new_h), box = _cover_crop_box(image.width, image.height, width, height)
    if framing is not None:
        if (framing.src_w, framing.src_h, framing.width, framing.height) != (image.width, image.height, width, height):
            raise AnchorError(f"the framing is for a {framing.src_w}x{framing.src_h} image at {framing.width}x"
                              f"{framing.height}, not {image.width}x{image.height} at {width}x{height}")
        if not 0 <= framing.offset <= framing.limit:
            raise AnchorError(f"the framing offset {framing.offset} is outside 0..{framing.limit}")
        box = framing.crop_box()
    fitted = image.resize((new_w, new_h), Image.Resampling.LANCZOS).crop(box)
    sha, out_bytes = _write_png_once(fitted.tobytes(), (width, height), dest)
    elapsed = (time.perf_counter() - started) * 1000.0
    return AnchorImage(Path(dest), sha, width, height, out_bytes, "upload", None, elapsed)


def decode_upload(source: Path) -> Image.Image:
    """An upload decoded exactly as :func:`normalize_upload` decodes it (the upload guard, orientation, sRGB, RGB);
    a Fit start's original pixels are this image scaled (``imagegen/start_compose.py``)."""
    return _decoded_upload(source)


NO_DETECTOR_NOTE = "no face detector is installed"  # a centred cut, never placed by face (the page says so)


def frame_upload(source: Path, width: int, height: int, *, detector: Any = None,
                 frame: dict[str, Any] | None = None) -> tuple[framings.Framing, list[Any]]:  # fmt: skip
    """Where an upload is cut for a ``width x height`` scene, and the faces found (largest first).

    ``frame``: the window the user dragged (checked: ``framing.FramingRejected``); else around the faces
    ``detector`` (``cast/faces.FaceDetector``; None: not installed) finds, else centred. The upload guard
    applies (PictureRejected). A detector that fails leaves the centred cut, saying why.
    """
    image = _decoded_upload(source)
    if frame is not None:
        return framings.user_framing(image.width, image.height, width, height, frame), []
    if detector is None:
        return framings.centre_framing(image.width, image.height, width, height, note=NO_DETECTOR_NOTE), []
    try:
        faces = list(detector.detect(image))
    except Exception as exc:  # noqa: BLE001 - the centred cut still works
        _log.warning("face detection failed: %s: %s", type(exc).__name__, exc)
        note = "face detection failed: the picture is centred"
        return framings.centre_framing(image.width, image.height, width, height, note=note), []
    found = framings.face_framing(image.width, image.height, width, height, [(f.x, f.y, f.w, f.h) for f in faces])
    if not faces:
        found = framings.centre_framing(image.width, image.height, width, height, note="no face was found")
    return found, faces


def normalize_reference(source: Path, dest: Path, *, max_side: int = MAX_REFERENCE_SIDE) -> AnchorImage:
    """Decode an uploaded reference image and store it as a metadata-free PNG, uncropped.

    The upload guard of :func:`_decoded_upload` applies. The long side is scaled down to ``max_side``
    (antialiased Lanczos, aspect kept, never enlarged); the PNG is written once from pixels.
    """
    started = time.perf_counter()
    image = _decoded_upload(source)
    scale = min(1.0, max_side / max(image.width, image.height))
    if scale < 1.0:
        size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
        image = image.resize(size, Image.Resampling.LANCZOS)
    sha, out_bytes = _write_png_once(image.tobytes(), image.size, dest)
    elapsed = (time.perf_counter() - started) * 1000.0
    return AnchorImage(Path(dest), sha, image.width, image.height, out_bytes, "reference", None, elapsed)


def cut_reference(source: Path, box: tuple[int, int, int, int], dest: Path) -> AnchorImage:
    """The box ``(x, y, w, h)`` of a stored reference picture, stored as a PNG of its own: the picture's own pixels,
    never scaled (a person or face crop of a scene reference). Raises PictureRejected for an unreadable picture or a box
    outside it."""
    started = time.perf_counter()
    x, y, w, h = (int(v) for v in box)
    try:
        with Image.open(source) as opened:
            if w <= 0 or h <= 0 or x < 0 or y < 0 or x + w > opened.width or y + h > opened.height:
                raise PictureRejected("the box is not inside the picture")
            crop = opened.convert("RGB").crop((x, y, x + w, y + h))
    except (OSError, UnidentifiedImageError) as exc:
        _log.warning("reference picture not read: %s: %s", type(exc).__name__, exc)
        raise PictureRejected("its file could not be read; add it again") from None
    sha, out_bytes = _write_png_once(crop.tobytes(), crop.size, dest)
    elapsed = (time.perf_counter() - started) * 1000.0
    return AnchorImage(Path(dest), sha, crop.width, crop.height, out_bytes, "reference", None, elapsed)


def _to_srgb_rgb(image: Image.Image, icc: bytes | None) -> Image.Image:
    """Mirror upstream ``decode_image``: RGBA/LA drop alpha, ICC -> sRGB, else plain RGB."""
    if image.mode == "RGBA":
        image = image.convert("RGB")
    elif image.mode == "LA":
        image = image.convert("L")
    if icc:
        try:
            converted = ImageCms.profileToProfile(
                image, ImageCms.ImageCmsProfile(BytesIO(icc)), ImageCms.ImageCmsProfile(_SRGB), outputMode="RGB"
            )
            if converted is not None:
                return converted
        except (ImageCms.PyCMSError, OSError, ValueError):
            pass  # upstream also falls back to a plain conversion
    return image.convert("RGB")


def verify_anchor(path: Path, sha256: str, width: int, height: int) -> None:
    """Raise :class:`AnchorError` unless ``path`` is the recorded canonical anchor."""
    if not Path(path).is_file() or sha256_file(path) != sha256:
        raise AnchorError(f"anchor {path} is missing or does not match sha256 {sha256}")
    with Image.open(path) as image:
        if image.format != "PNG" or image.mode != "RGB" or image.size != (width, height):
            raise AnchorError(
                f"anchor {path} is {image.format} {image.mode} {image.size}, expected PNG RGB {width}x{height}"
            )
