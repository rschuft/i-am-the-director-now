"""The image model's release (W41: no end-frame hold; W49: no tone hold)."""

from __future__ import annotations


class HoldsMixin:
    """Releases the image model for :class:`~.runtime_core.SceneRuntime`."""

    # -- the image model beside the video model ----------------------------------------------------------
    # Post-S13 W41: the end-frame hold (H1, "Preserve styling") is superseded by keyframe directions
    # (``runtime_keyframes.py``): nothing makes an end still automatically any more. Its records still read
    # (``domain/end_hold.py`` ``view_of``); klein, resident after a keyframe edit, is released here.

    def _release_stills(self, reason: str) -> None:
        if self.stills is not None:
            try:
                self.stills.release(reason)
            except Exception as exc:  # noqa: BLE001 - a defect is surfaced, never fatal
                self._fault(f"image model release: {type(exc).__name__}: {exc}"[:1000])
