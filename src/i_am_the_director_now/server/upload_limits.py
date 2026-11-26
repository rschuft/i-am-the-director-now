"""The largest image the app uses from each kind of upload (post-S13 U2, the Owner's requests of 2026-11-25: "If I use a
huge image, the system should just downscale it to avoid errors like: the image exceeds 33554432 bytes" and "Shrink it
to the size the video or training can use then.").

The page reduces a bigger image to these sizes before sending it (``web/src/uploadSizing.ts``); the server's guards
(``media/anchors.py`` :data:`~i_am_the_director_now.media.anchors.MAX_UPLOAD_BYTES` and
:data:`~i_am_the_director_now.media.anchors.MAX_UPLOAD_PIXELS`) stay as they are. Every number is derived here from the
code that reads the image, so the page never repeats a constant:

* **starting image** (``start``): a size the image is scaled to COVER (both sides at least these). Fill cuts the scene's
  first frame from the image scaled to cover the scene's ``width x height`` (``anchors.normalize_upload``; the U4
  window slides, it never zooms in); Fit scales the whole image to fit inside the scene and its image model works on
  :func:`~i_am_the_director_now.imagegen.still.edit_size` (about one megapixel) or the outpaint canvas
  :func:`~i_am_the_director_now.imagegen.start_compose.green_size`; Generate takes no upload. The maximum over those
  uses, for every render size the Owner can choose (``recipe.SIZES``, the largest setting, not the current one), side
  by side: a cover of it holds every pixel any of them reads.
* **reference image** (``reference``): the long side the server keeps of it
  (:data:`~i_am_the_director_now.media.anchors.MAX_REFERENCE_SIDE`, ``anchors.normalize_reference``); everything
  downstream reads the kept image.
* **Cast photo** (``cast``): the long side the server keeps of it (``cast/library.py`` ``MAX_PHOTO_SIDE``). The crops
  are made later from that kept photo: a head-and-shoulders box is ``2.8`` face heights tall (``cast/geometry.py``
  ``_HEAD``: 0.5 above the face box, the face, 1.3 below), so a crop at the training bucket's short side
  (``geometry.UPSCALE_SIDE``, 448: no enlargement) needs a face at least 160 px tall, and the reference sheet's
  close-up (``imagegen/sources.py`` ``FACE_PX``, 288) a face 288 px tall. In a wide 16:9 photo kept at 4096 x 2304 those
  are faces of 7 % and 12.5 % of the photo's height (a full-body photo's face is about 7-10 %, a half-body one's
  15-25 %); at half that side (2048) they would be 14 % and 25 %, and most full-body photos would give enlarged
  crops. So the kept side is also the side a photo needs.

Post-S13 U2b: ``formats``, the MIME types the server takes (:data:`~i_am_the_director_now.media.anchors.UPLOAD_FORMATS`);
the page converts any other image it can decode before sending it, and offers no other in its pickers.
"""

from __future__ import annotations

import functools
from typing import Any


@functools.cache
def start_cover() -> tuple[int, int]:
    """The size a starting image is scaled to cover (see the module): the largest width and height over every render
    size and the image model canvases Fit makes for it."""
    from i_am_the_director_now.imagegen import start_compose, still
    from i_am_the_director_now.inference import recipe

    canvases = [s for w, h in recipe.SIZES for s in ((w, h), still.edit_size(w, h), start_compose.green_size(w, h))]
    return max(w for w, _ in canvases), max(h for _, h in canvases)


def limits() -> dict[str, Any]:
    """What ``GET /api/uploads/limits`` serves: the server's per-image limits and the size each use keeps."""
    from i_am_the_director_now.cast.library import MAX_PHOTO_SIDE
    from i_am_the_director_now.media.anchors import MAX_REFERENCE_SIDE, MAX_UPLOAD_BYTES, MAX_UPLOAD_PIXELS, UPLOAD_FORMATS

    width, height = start_cover()
    return {"bytes": MAX_UPLOAD_BYTES, "pixels": MAX_UPLOAD_PIXELS,
            "start": {"cover": {"width": width, "height": height}},
            "reference": {"long_side": MAX_REFERENCE_SIDE},
            "cast": {"long_side": MAX_PHOTO_SIDE},
            "formats": list(UPLOAD_FORMATS.values())}  # fmt: skip
