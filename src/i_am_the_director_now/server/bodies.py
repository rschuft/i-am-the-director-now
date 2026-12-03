"""The JSON request bodies of the API routes (each refuses fields it does not know)."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StrictBool, StrictFloat, StrictInt, StrictStr

import i_am_the_director_now.domain.references as refs
from i_am_the_director_now.domain.coordinator import MAX_TEXT_CHARS
from i_am_the_director_now.media.leases import DEFAULT_TTL_S, MAX_MEDIA_PER_HOLDER
from i_am_the_director_now.models import picks as model_picks


# --- request bodies ----------------------------------------------------------------------


def _distinct(ids: list[str]) -> list[str]:
    if len(set(ids)) != len(ids):
        raise ValueError("the actors must be distinct")
    return ids


# #28: the cast chosen in the seed panel, sent with a picture for the next new scene (as the seed form's ``cast`` part)
SeedCast = Annotated[list[Annotated[StrictStr, Field(pattern=r"^actor_[0-9a-f]{16}$")]],
                     Field(max_length=refs.MAX_REFERENCES), AfterValidator(_distinct)]  # fmt: skip


class SceneBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    instruction: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)
    direct: bool = False  # the director switch is off: the instruction is the LTX prompt as typed
    keyframe: str | None = Field(default=None, pattern=r"^k_[0-9a-f]{12}$")  # W41: the end keyframe sent with it
    download: StrictBool | None = None  # W16: the user's answer to downloading the models it needs (None: ask)


class RedoBody(BaseModel):
    """A new take of segment ``slot`` of the current scene (its direction, editable)."""

    model_config = ConfigDict(extra="forbid")
    slot: int = Field(ge=1)
    instruction: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)
    direct: bool = False
    download: StrictBool | None = None  # W16: the user's answer to downloading the models it needs (None: ask)


class QueueRemoveBody(BaseModel):
    """The waiting direction to take out of the queue."""

    model_config = ConfigDict(extra="forbid")
    revision: int = Field(ge=1)


class QueueClearBody(BaseModel):
    """Why every waiting direction leaves the queue: the Stop button (the only reason;
    playing from a segment and watching another scene are playback and never clear it)."""

    model_config = ConfigDict(extra="forbid")
    reason: Literal["stop"]


class StorageCleanBody(BaseModel):
    """W7: one Settings > Storage cleanup."""

    model_config = ConfigDict(extra="forbid")
    action: str


class RetryBody(BaseModel):
    """The failed direction to make again (W17: ``download`` answers the director question)."""

    model_config = ConfigDict(extra="forbid")
    revision: int = Field(ge=1)
    download: StrictBool | None = None


class TakeBody(BaseModel):
    """The take to make active."""

    model_config = ConfigDict(extra="forbid")
    revision: int = Field(ge=1)


class DeleteBody(BaseModel):
    """A delete is sent only after the page's confirmation (``confirm`` must be true)."""

    model_config = ConfigDict(extra="forbid")
    confirm: StrictBool


class BeatScopeBody(BaseModel):
    """W42: which storyboard: the next new scene's (``new``) or the current scene's (``scene``)."""

    model_config = ConfigDict(extra="forbid")
    scope: Literal["new", "scene"] = "scene"


class BeatAddBody(BeatScopeBody):
    text: str = Field(default="", max_length=MAX_TEXT_CHARS)
    keyframe: str | None = Field(default=None, pattern=r"^k_[0-9a-f]{12}$")
    after: str | None = Field(default=None, pattern=r"^b_[0-9a-f]{10}$")  # None: at the end


class BeatPatchBody(BeatScopeBody):
    """Only the fields sent change (``keyframe: null``: the beat has none; W44: an earlier picture of its history).
    ``keep_picture`` (W44): keep the end picture although the picture it was made from changed."""

    text: str | None = Field(default=None, max_length=MAX_TEXT_CHARS)
    keyframe: str | None = Field(default=None, pattern=r"^k_[0-9a-f]{12}$")
    keep_picture: StrictBool = False


class BeatPictureBody(BeatScopeBody):
    """W44: make a beat's end picture: ``end`` the user's own description (None: the director writes it from the
    words; ``direct``, the director off: the words themselves); ``download``: the answer to the image model's question."""

    end: str | None = Field(default=None, max_length=500)
    again: StrictBool = False  # Try again: the beat's "Ends on" as it is (a new seed)
    direct: StrictBool = False
    download: StrictBool | None = None
    cast: SeedCast | None = None  # #28: scope ``new`` only: the seed panel's actors, whose picture LoRAs it fuses


class BeatMoveBody(BeatScopeBody):
    delta: Literal[-1, 1]


class StoryboardRenderBody(BaseModel):
    """W42: Render all (``start`` None) or Render from here (the beat ``start``) of the current scene's storyboard."""

    model_config = ConfigDict(extra="forbid")
    start: str | None = Field(default=None, pattern=r"^b_[0-9a-f]{10}$")
    direct: StrictBool = False  # the director switch is off: each beat's words are the LTX prompt as typed
    download: StrictBool | None = None  # W16: the user's answer to downloading the models it needs (None: ask)
    without_undone: StrictBool = False  # W86 (C1): the user went on: undone end pictures are left out


class TipsBody(BaseModel):
    """W42: Settings > General "Show tips"."""

    model_config = ConfigDict(extra="forbid")
    shown: StrictBool


class PreviewIdBody(BaseModel):
    """A video-model preview the page lets go (W41)."""

    model_config = ConfigDict(extra="forbid")
    id: str = Field(pattern=r"^p_[0-9a-f]{12}$")


class KeyframeFrameBody(BaseModel):
    """A frame of a published segment of the scene (``bundle_id``) or of a preview (``preview_id``) as the keyframe."""

    model_config = ConfigDict(extra="forbid")
    bundle_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{1,64}$")
    preview_id: str | None = Field(default=None, pattern=r"^p_[0-9a-f]{12}$")
    frame: int = Field(ge=0, le=10000)
    beat: str | None = Field(default=None, pattern=r"^b_[0-9a-f]{10}$")  # W86: it joins this storyboard beat's pictures


class EmptyBody(BaseModel):
    """A request that carries nothing but its route (``{}``)."""

    model_config = ConfigDict(extra="forbid")


class EndPictureBody(BaseModel):
    """W86: the end picture in use of a place (``scene``: the next direction's; ``new``: the next new scene's opening):
    its unused result, or the one it has; ``null``: Remove."""

    model_config = ConfigDict(extra="forbid")
    scope: Literal["new", "scene"] = "scene"
    keyframe: str | None = Field(pattern=r"^k_[0-9a-f]{12}$")


class KeyframePrepareBody(BaseModel):
    """The page opened a keyframe edit: the image model may load early (``opening``: for the scene about to start;
    #28 ``cast``, with ``opening`` only: the seed panel's actors, whose picture LoRAs the load fuses)."""

    model_config = ConfigDict(extra="forbid")
    opening: StrictBool = False
    cast: SeedCast | None = None


class PromptBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(max_length=64_000)


class PreferencesPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    width: int | None = None
    height: int | None = None
    fps: int | None = None


class SplitBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: StrictBool


class SegmentLengthBody(BaseModel):
    """W38: the longest segment (whole seconds, 2-20) and/or whether each segment's length is predicted."""

    model_config = ConfigDict(extra="forbid")
    longest_s: StrictInt | None = Field(default=None, ge=2, le=20)
    predict: StrictBool | None = None


class ModelPickBody(BaseModel):
    """One picker's choice (None: no pick, the first found). W43: the sizes the stored picks take
    (``models.picks.MAX_KEY``: a key of up to three Windows names; ``MAX_NAME``: one name)."""

    model_config = ConfigDict(extra="forbid")
    key: str = Field(min_length=1, max_length=model_picks.MAX_KEY)
    choice: str | None = Field(default=None, min_length=1, max_length=model_picks.MAX_NAME)


class LoraStrengthBody(BaseModel):
    """W12: a LoRA's strength set in the app (null: "Reset", the LoRA's file or the default applies). The value is
    a number from -10 to 10 (W12b), rounded to 3 decimals; one outside the range is refused with 422, never clamped
    (``models.picks.checked_strength``)."""

    model_config = ConfigDict(extra="forbid")
    key: str = Field(min_length=1, max_length=model_picks.MAX_KEY)  # W43: the size the stored picks take
    value: StrictFloat | StrictInt | None


class ReferenceEdit(BaseModel):
    model_config = ConfigDict(extra="forbid")
    label: str | None = Field(default=None, max_length=200)
    role: Literal["subject", "background"] | None = None


class ReferenceOrder(BaseModel):
    model_config = ConfigDict(extra="forbid")
    order: list[str] = Field(max_length=refs.MAX_REFERENCES)


class ReferenceLora(BaseModel):
    model_config = ConfigDict(extra="forbid")
    lora: str | None = Field(max_length=64)  # a loaded identity LoRA's id (its folder name); null: unbind


class ReferencePersonBody(BaseModel):
    """The person a reference picture is for: a face found in it, or a box drawn on it (picture pixels)."""

    model_config = ConfigDict(extra="forbid")
    face: StrictInt | None = Field(default=None, ge=0, le=999)
    box: dict[str, float] | None = None


class ReferenceFaceOnlyBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    on: StrictBool


class ActorBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: StrictStr = Field(max_length=200)


class LoraReferenceBody(BaseModel):
    """The actor's cropped photo that becomes their LoRA's reference image."""

    model_config = ConfigDict(extra="forbid")
    photo_id: StrictStr = Field(max_length=64)


class ActorEdit(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: StrictStr | None = Field(default=None, max_length=200)
    trigger: StrictStr | None = Field(default=None, max_length=64)
    lora: StrictStr | None = Field(default=None, max_length=64)  # a loaded identity LoRA id; null: unbind
    lora_training: StrictBool | None = None


class BoxBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    face: int | None = Field(default=None, ge=0, le=999)
    box: dict[str, float] | None = None
    framing: Literal["head", "body"] | None = None
    orientation: Literal["landscape", "portrait"] | None = None


class BackgroundsBody(BaseModel):
    """The training photos' background setting."""

    model_config = ConfigDict(extra="forbid")
    mode: Literal["keep", "grey", "varied", "mask", "face"]  # mask; face: the face and the hair only


class AnswerBody(BaseModel):
    """W16: the user's answer to a question that has no request of its own (start a scene again, face detection)."""

    model_config = ConfigDict(extra="forbid")
    download: StrictBool | None = None  # W16: the user's answer to downloading the models it needs (None: ask)


class OptionalModelBody(BaseModel):
    """S14: an optional video model file the user asked for in Settings > Models (``model``: its bundle name)."""

    model_config = ConfigDict(extra="forbid")
    model: str
    download: StrictBool | None = None  # None: ask first (409 ``models_needed`` with its size and the free space)


class TrainBody(BaseModel):
    """Train: ``download`` is the user's yes to downloading the models the training needs first; ``picture_only``
    trains the picture LoRA alone ("Train the picture LoRA", W87)."""

    model_config = ConfigDict(extra="forbid")
    download: StrictBool = False
    picture_only: StrictBool = False


class FitModeBody(BaseModel):
    """How Fit fills the sides (the user's last choice, a preference)."""

    model_config = ConfigDict(extra="forbid")
    mode: Literal["blurred", "outpaint"]


class PhotosModeBody(BaseModel):
    """W37: the actors' photos Generate sends, as they are or cut out."""

    model_config = ConfigDict(extra="forbid")
    mode: Literal["original", "cutout"]


class PhotoEdit(BaseModel):
    model_config = ConfigDict(extra="forbid")
    caption: StrictStr | None = Field(default=None, max_length=4000)
    view: Literal["face", "three_quarter", "profile", "full"] | None = None


class ActorReferenceBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    actor: StrictStr = Field(pattern=r"^actor_[0-9a-f]{16}$")
    face_only: StrictBool = False  # the actor's Face & hair switch, set when adding


class PlaybackBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    holder: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    action: Literal["heartbeat", "release"]
    media: list[str] = Field(default_factory=list, max_length=MAX_MEDIA_PER_HOLDER)
    ttl_s: float = Field(default=DEFAULT_TTL_S, gt=0)
