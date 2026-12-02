"""The models an actor LoRA training needs, downloaded when the user says yes (W11; the download itself is the app's
shared service since W16, ``models/downloads.py``).

* **What a training needs**: the LTX-2.5 dev transformer, always (``models.training_assets``); the LTX-2.5 video
  model at the version the app pins, always (its text encoder and VAE; a copy an update pinned anew is asked for again,
  ``models.downloads.bundle_changed``); BiRefNet when the
  background setting uses it (``backgrounds.USES_MODEL``, every setting but "keep": it finds the person for the mask,
  for "Face and hair only" and for the replaced backgrounds, ``models.birefnet``). They are the app's requirements whose
  operations include :data:`~..models.downloads.TRAINING`, filtered by the background setting (``Requirement.for_mode``).
* **Asking, downloading, then training**: Train asks first (``TrainingRunner.start`` raises ``ModelsNeeded`` with the
  offer); the yes downloads them through the shared service (one download at a time for the whole app) and the training
  starts when every model verifies, exactly as Train would have started it with the files there.
"""

from __future__ import annotations

from i_am_the_director_now.models.downloads import (  # noqa: F401 - the training's names for the shared service
    FAILURES,
    NOTHING_INSTALLED,
    TRAINING,
    DownloadBusy,
    ModelDownloads,
    ModelsNeeded,
    Requirement,
    app_requirements,
    failure_text,
    offer_text,
    size_text,
    space_text,
)


def training_requirements() -> tuple[Requirement, ...]:
    """The app's models a training can need (the dev transformer, the video model, BiRefNet, the director, the
    training environment)."""
    return tuple(r for r in app_requirements() if TRAINING in r.operations)


REQUIREMENTS = training_requirements()  # the production training's models (W11's name)
