"""The tone hold's setting and each render's tone plan; the image model's release (W41: no end-frame hold)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import i_am_the_director_now.application.tone_hold as tones
from i_am_the_director_now.domain.coordinator import SubmissionRejected
from i_am_the_director_now.application.runtime_support import _sha256_file
from i_am_the_director_now.media import tone


class HoldsMixin:
    """Plans the tone hold for :class:`~.runtime_core.SceneRuntime`."""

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

    # -- hold opening look -------------------------------------------------------------

    def tone_hold_view(self) -> dict[str, Any]:
        with self._lock:
            return tones.view(self._tone_hold)

    def set_tone_hold(self, enabled: bool) -> dict[str, Any]:
        """Switch the tone hold (persisted; applies from the next dispatched render, no reload)."""
        if not isinstance(enabled, bool):
            raise SubmissionRejected("hold opening look is on or off")
        with self._lock:
            self._check_open()
            self.store.save_preferences({tones.PREFERENCE_KEY: enabled})
            self._tone_hold = enabled
        return self.tone_hold_view()

    def _tone_plan(self, job: Any, image: str) -> tones.Plan:
        """The render's tone hold (``application/tone_hold.py``): the anchor look in force and its recipe record."""
        with self._lock:
            enabled = self._tone_hold
            direction = self._directions.get(job.revision)
        opening = job.render_mode == "seeded_opening"
        previous, previous_revision = None, None
        if not opening and job.conditioning_anchor_id is not None:
            for rec in reversed(self.store.records(epoch=job.epoch)):
                if rec.revision < job.revision and rec.result.next_anchor_id == job.conditioning_anchor_id:
                    previous_revision = rec.revision
                    previous = (rec.recipe or {}).get(tones.RECORD_KEY)
                    break
        starting = job.starting_image

        def measure_upload() -> tone.ToneStats | None:
            if starting is None:
                return None
            try:
                if _sha256_file(Path(starting.path)) != starting.sha256:
                    return None
                return tone.measure_image(Path(starting.path))
            except (OSError, ValueError):
                return None

        return tones.plan(
            enabled=enabled, opening=opening, lighting_requested=bool(getattr(direction, "lighting_requested", False)),
            previous=previous, previous_revision=previous_revision,
            measure_start=lambda: tone.measure_image(Path(image)), measure_upload=measure_upload,
        )  # fmt: skip
