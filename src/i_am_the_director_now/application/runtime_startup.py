"""Starting the scene runtime: the director, GPU worker, cast and stores it runs with."""

from __future__ import annotations

import dataclasses
import os
import re
import stat
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from i_am_the_director_now.application.runtime_bundles import (
    GpuSelection,
    actor_lora_pairs,
    identity_hold_options,
    identity_loras_of,
    picks_subset,
    video_selection_picks,
)
from i_am_the_director_now.application.runtime_core import SceneRuntime
from i_am_the_director_now.application.runtime_ports import FFmpegMedia, ServiceDirector
from i_am_the_director_now.application.runtime_support import _startup_log
from i_am_the_director_now.persistence.migrations import RETIRED_SHEETS_UNTIL
from i_am_the_director_now.persistence.store import MediaRoots, SqliteSceneStore


def start_cast(settings: Any, store: SqliteSceneStore, *, captioner: Any = None) -> Any:
    """The launch's cast: the cast folder, the pinned face detector (built on first use; without it
    boxes are drawn by hand) and the director as captioner."""
    from i_am_the_director_now.cast.library import CastLibrary

    def detector() -> Any:
        from i_am_the_director_now.cast.faces import FaceDetector

        return FaceDetector(settings.face_detector_dir)

    from i_am_the_director_now.cast.lora_references import LoraStore
    from i_am_the_director_now.training import export

    settings.cast_dir.mkdir(parents=True, exist_ok=True)
    cast = CastLibrary(settings.cast_dir, store, detector_factory=detector, captioner=captioner)
    # The LoRAs' sidecars and reference images (the trained-LoRA storage), and the actors deleted on purpose.
    cast.lora_refs = LoraStore(settings.trained_lora_dir, settings.training_dir)
    cast.removal_scheduled = lambda: export.scheduled(settings.training_dir)
    return cast


def record_lora_detections(store: SqliteSceneStore, gpu: Any) -> None:
    """Persist what the LoRA slot's header detection found: the app never writes into the override
    folders, so detected kinds, base models and triggers live in app-owned state."""
    from i_am_the_director_now.persistence.cast import CastRows

    found = {lora.sha256: lora for lora in (*getattr(gpu, "loras", ()), *getattr(gpu, "cast_loras", ()),
                                            getattr(gpu, "reference_adapter", None)) if lora is not None}  # fmt: skip
    CastRows(store).save_lora_detections(lora.detection_row() for lora in found.values()
                                         if hasattr(lora, "detection_row"))  # fmt: skip


# W16c: a launch without the LTX-2.5 video model (not downloaded at setup: it is gated). The coordinator holds this
# placeholder id until a scene start downloads the model and the models are selected again (``adopt_video_model``).
NO_VIDEO_BUNDLE = "ltx25-distilled@000000000000"
VIDEO_NOT_DOWNLOADED = "the LTX-2.5 video model is not downloaded yet: the app asks to download it when a scene starts"


def launch_video_selection(settings: Any, disabled: frozenset[str], picks: dict[str, str]) -> Any:
    """The launch's video model selection, or None when the video model is not downloaded (and verified) yet: the app
    then starts without it and asks at the first scene. Any other selection problem stops the launch, as before."""
    from i_am_the_director_now.inference.client import BUNDLE_MISSING_MESSAGE, WorkerUnavailable
    from i_am_the_director_now.models.resolver import BundleUnavailableError, select_bundle

    try:
        return select_bundle(settings, "ltx", disabled=disabled, picks=picks)
    except BundleUnavailableError as exc:
        _startup_log.info("starting without the video model: %s", str(exc).splitlines()[0][:200])
        return None
    except (ValueError, OSError) as exc:
        raise WorkerUnavailable(BUNDLE_MISSING_MESSAGE) from exc


def no_hold_options() -> Any:
    """Identity hold's options for a launch without the video model (none: they come with the model)."""
    from i_am_the_director_now.application.runtime_bundles import HoldOptions
    from i_am_the_director_now.models.reference_adapter import UNAVAILABLE_NO_ADAPTER

    return HoldOptions(None, UNAVAILABLE_NO_ADAPTER, None, None)


def launch_director_missing(settings: Any) -> bool:
    """W17: whether the launch has no director's model (a file of the pinned director bundle is not at its place with its
    size): the app then starts without the director and the first operation that needs it asks to download it. A
    director that is there but does not verify or start still stops the launch, as before."""
    from i_am_the_director_now.models.downloads import bundle_missing
    from i_am_the_director_now.models.manifest import DIRECTOR

    return bundle_missing(settings, DIRECTOR)


def model_report(service: Any, gpu: Any, settings: Any) -> dict[str, Any]:
    """The launch's model selection (S11's report), also without the director's or the video model."""
    from i_am_the_director_now.application.runtime_ports import DIRECTOR_NOT_DOWNLOADED
    from i_am_the_director_now.models.resolver import launch_report

    if service is not None and gpu is not None:
        return launch_report(service.selection, gpu, settings, director_fallback=service.fallback_reason)
    report: dict[str, Any] = {
        "director": None if service is None else {**service.selection.to_json(),
                                                  "fallback_reason": service.fallback_reason},
        "gpu": None if gpu is None else gpu.to_json(), "unassigned": []}  # fmt: skip
    if service is None:
        report["director_model"] = DIRECTOR_NOT_DOWNLOADED
    if gpu is None:
        report["video_model"] = VIDEO_NOT_DOWNLOADED
    return report


def no_video_probe() -> str:
    """The GPU worker's bundle before the video model is downloaded: none (a scene start asks first)."""
    from i_am_the_director_now.inference.client import WorkerUnavailable

    raise WorkerUnavailable(VIDEO_NOT_DOWNLOADED)


def _log_kept_backups(db_path: Path, why: str) -> None:
    from i_am_the_director_now.persistence.migrations import backup_files

    kept = backup_files(db_path)
    if kept:
        _startup_log.warning("%s: its backup(s) are kept next to it: %s", why, ", ".join(p.name for p in kept))


def settle_backups(store: SqliteSceneStore) -> list[Path]:
    """Post-S13 W28b (the Owner: "after a successful restoration, any backups before updates or migration should get
    cleaned up automatically"). Called once a launch is known good: the database opened at the current schema (a
    migration this start ran has committed), startup recovery restored the scene from it, the launch record was
    written, and the store's own check passes (``SqliteSceneStore.check``). Then every migration backup next to it
    is deleted - this start's, an earlier update's, the one a restore was copied from. A failed check keeps them (and
    says why in the log); a failure here never stops the launch. Returns the backups removed."""
    try:
        removed, kept = store.settle_backups()
    except Exception as exc:  # noqa: BLE001 - the backups simply stay; the app runs as it would have
        _startup_log.warning("database backups kept: %s", type(exc).__name__)
        return []
    if removed:
        _startup_log.info("removed %d database backup(s): the database opened and passed its checks at schema %d",
                          len(removed), store.schema_version())  # fmt: skip
    if kept is not None and store.db_path is not None:
        _log_kept_backups(store.db_path, kept)
    return removed


SHEET_FILE_RE = re.compile(r"^sheet-(face|front|three_quarter|side|back|card)-(?:[0-9a-f]{8}|[0-9a-f]{16})\.png$")
ACTOR_ID_RE = re.compile(r"^actor_[0-9a-f]{16}$")
SHEET_JOBS_DIR = "sheet-jobs"  # an actor's reference sheet job folders (each removed when its job ended)


def remove_retired_sheets(cast_dir: Path, files: Sequence[tuple[str, str]], actors: Sequence[str]) -> list[str]:
    """W37: after a verified start, the reference sheet files the app made in the actors' cast folders, as the rows
    migration 24 dropped named them (``(actor id, file name)``: each a plain file of the sheet maker's name, never a
    link), and each actor's then emptied ``sheet-jobs`` folder (a plain ``rmdir``: kept when not empty). Nothing is
    listed. Returns what was removed (relative to the cast folder), and logs it in one line."""
    removed: list[str] = []
    root = Path(cast_dir)
    for actor_id, name in files:
        if not ACTOR_ID_RE.match(actor_id) or not SHEET_FILE_RE.match(name):
            continue
        path = root / actor_id / name
        try:
            info = os.lstat(path)
            if not stat.S_ISREG(info.st_mode) or path.is_junction():
                continue
            path.unlink()
        except OSError:
            continue
        removed.append(f"{actor_id}\\{name}")
    for actor_id in sorted(set(actors) | {a for a, _ in files}):
        if not ACTOR_ID_RE.match(actor_id):
            continue
        folder = root / actor_id / SHEET_JOBS_DIR
        try:
            info = os.lstat(folder)
            if not stat.S_ISDIR(info.st_mode) or stat.S_ISLNK(info.st_mode) or folder.is_junction():
                continue
            os.rmdir(folder)
        except OSError:
            continue
        removed.append(f"{actor_id}\\{SHEET_JOBS_DIR}")
    if removed:
        note = (f"The reference sheet maker was removed from the app: removed {len(removed)} of its file(s) and "
                "folder(s) from the actors' folders: " + ", ".join(removed) + ".")  # fmt: skip
        _startup_log.info("%s", note)
        from i_am_the_director_now.models import retired

        retired.remember(note)
    return removed


def start_scene_runtime(
    settings: Any,
    *,
    media_root: Path | None = None,
    worker_config: Any = None,
    store: SqliteSceneStore | None = None,
) -> SceneRuntime:
    """Start the resident CPU director and wire it with the GPU worker.

    The GPU worker is not started here (post-S13 W18, the Owner's decision: nothing loads or warms the video model
    ahead of need, so a first Fit or Generate has the GPU and RAM to itself): the first job that needs the video model
    starts it, and that render loads the model (its progress says so). Scene memory is ``settings.state_db_file``
    (``.local\\data\\state.sqlite3``) unless ``store`` is given; the runtime restores its last
    committed scene from it.
    """
    from i_am_the_director_now.inference.client import GpuWorkerClient, default_worker_config, pinned_bundle_probe
    from i_am_the_director_now.media.ffmpeg import FFmpegTools
    from i_am_the_director_now.models.overrides import DISABLE_ENV, disabled_setting, disabled_slots
    from i_am_the_director_now.models.resolver import select_bundle
    from i_am_the_director_now.steering.director import start_director_service
    from i_am_the_director_now.steering.prompts import DIRECTOR_SYSTEM, PromptCatalog

    # Model overrides are read here, once per launch (S11): every worker generation of this launch
    # gets the same pinned bundle id, and the director is selected (with its fallback) at its start.
    # IATDN_DISABLE_OVERRIDES is parsed once too (an unknown value raises OverrideSettingError) and
    # handed to the worker explicitly, so its own re-selection ignores exactly the same slots.
    disabled = disabled_slots()
    from i_am_the_director_now.training import export as trained_loras

    removed = trained_loras.purge_scheduled(settings.training_dir, settings.trained_lora_dir)  # L1b/L7: deleted actors' LoRAs, first
    if removed:
        _startup_log.info("removed %d trained LoRA folder(s) of deleted actors", len(removed))
    from i_am_the_director_now.application.models_in_use import ModelsContext
    from i_am_the_director_now.models import picks as model_picks

    tools = FFmpegTools.from_settings(settings)
    media = FFmpegMedia(tools, media_root or settings.media_dir)
    opened = store is None
    if store is None:
        try:
            store = SqliteSceneStore.open(settings.state_db_file, MediaRoots.of(media, settings.cast_dir))
        except BaseException:
            _log_kept_backups(settings.state_db_file, "the database could not be opened or migrated")
            raise
    scene_store = store

    # The Owner's model picks (Settings > Models in use), stored with the preferences; the video ones are
    # selected with here and handed to the GPU worker (IATDN_MODEL_PICKS), the director's at its start.
    def stored_picks() -> dict[str, str]:
        return model_picks.normalized(scene_store.load_preferences().get(model_picks.PREFERENCE_KEY))

    def save_picks(picks: dict[str, str]) -> None:
        scene_store.save_preferences({model_picks.PREFERENCE_KEY: picks})

    def actor_loras() -> list[tuple[str, str]]:  # W12: an actor's LoRA strength is kept by actor
        return actor_lora_pairs(scene_store)

    try:
        launch_picks = stored_picks()
        video_picks = video_selection_picks(launch_picks, actor_loras())
        gpu = launch_video_selection(settings, disabled, video_picks)
        hold = identity_hold_options(settings, gpu, disabled, video_picks) if gpu is not None else no_hold_options()
    except BaseException:
        if opened:
            store.close()
        raise
    identity_loras = identity_loras_of(gpu) if gpu is not None else ()
    gpu_bundle_id = gpu.bundle_id if gpu is not None else NO_VIDEO_BUNDLE
    try:
        # The editable prompts; opening them adopts an edit file that only repeats
        # its default (the pre-D-ui first-use copy of the director prompt) as unedited.
        prompts = PromptCatalog.for_settings(settings)
        worker_config = worker_config or default_worker_config(settings)
        worker_env = tuple((k, v) for k, v in worker_config.extra_env if k not in (DISABLE_ENV, model_picks.PICKS_ENV))
        worker_config = dataclasses.replace(worker_config, extra_env=(
            *worker_env, (DISABLE_ENV, disabled_setting(disabled)), (model_picks.PICKS_ENV, model_picks.to_env(video_picks))))
        probe = pinned_bundle_probe(gpu.bundle_id) if gpu is not None else no_video_probe
        client = GpuWorkerClient(worker_config, bundle_probe=probe, variants=hold.variants)

        def start_director() -> Any:  # at launch, or after its model was downloaded (W17): the same start
            return start_director_service(settings, disabled=disabled, catalog=prompts,
                                          picks=picks_subset(launch_picks, "director"))  # fmt: skip

        if launch_director_missing(settings):  # W17: the first operation that needs the director asks for it
            _startup_log.info("starting without the director: its model is not downloaded yet")
            service = None
        else:
            service = start_director()
    except BaseException:
        store.close()
        raise
    director = ServiceDirector(service, prompts.loader(DIRECTOR_SYSTEM))

    def reselect(picks: dict[str, str] | None = None) -> GpuSelection:
        """The models selected again (a trained LoRA was added), as at launch; with the
        Owner's current video picks (``picks``: these instead, W12's strength change keeps the other picks)."""
        if picks is None:
            picks = video_selection_picks(stored_picks(), actor_loras())
        again = select_bundle(settings, "ltx", disabled=disabled, picks=picks)
        options = identity_hold_options(settings, again, disabled, picks)
        record_lora_detections(store, again)
        report = model_report(director.service, again, settings)
        return GpuSelection(again.bundle_id, identity_loras_of(again), options, report, picks, dict(options.bundles))

    models = ModelsContext(settings, disabled, stored_picks, save_picks, None if service is None else service.selection,
                           None if service is None else service.fallback_reason,
                           dict(hold.bundles), gpu_bundle_id, dict(video_picks), reselect,
                           actor_loras=actor_loras)  # fmt: skip
    cast = None
    try:
        cast = start_cast(settings, store, captioner=director if service is not None else None)
        from i_am_the_director_now.imagegen.jobs import image_picks
        from i_am_the_director_now.imagegen.still import KleinStills

        # Keyframe edits (W41, on the end-frame hold's machinery), with klein's LoRAs as switched for stills.
        stills = KleinStills(settings, picks=lambda: image_picks(store.load_preferences()))
        runtime = SceneRuntime(
            director=director, renderer=client, media=media, gpu_bundle_id=gpu_bundle_id,
            store=store, owned=(director.close, client.stop), prompts=prompts, identity_loras=identity_loras,
            cast=cast, reselect=reselect, stills=stills, **hold.runtime_kwargs(),
        )  # fmt: skip
        media.model_notes = runtime.render_model_notes  # recorded with each render
        from i_am_the_director_now.models.downloads import ModelDownloads

        from i_am_the_director_now.models.hub_account import HubAccount

        # W16: one model download service for every operation that needs a model (training included); W16c: the app's
        # Hugging Face sign-in, and the access check before a gated download stages anything.
        hub_account = HubAccount()
        downloads = ModelDownloads(settings, access=hub_account.check_access)
        from i_am_the_director_now.training.jobs import TrainingRunner

        training = TrainingRunner(settings, store, cast, runtime, downloads=downloads)
        from i_am_the_director_now.imagegen.sources import ActorPhotos

        orphans = cast.orphan_loras()
        if orphans:
            _startup_log.info("%d trained LoRA(s) without an actor (the Cast offers Restore actor)", len(orphans))
        from i_am_the_director_now.imagegen.start_jobs import ROOT_DIR, StartImageRunner

        # Generate takes the actors' photos (or a LoRA's reference image without photos).
        actors = ActorPhotos(cast.root, store, cast.lora_refs)
        start_images = StartImageRunner(settings, runtime, root=Path(media.uploads_root).parent / ROOT_DIR,
                                        actors=actors, store=store)  # Fit and Generate
        # W46a: the one typed wiring step (the runners take the runtime as their host).
        runtime.wire(training=training, start_images=start_images, downloads=downloads, hub_account=hub_account,
                     models_context=models, start_director=start_director, video_model_missing=gpu is None,
                     director_missing=service is None)  # fmt: skip
    except BaseException:
        if cast is not None:
            cast.close()
        director.close()
        client.stop()
        store.close()
        raise
    try:
        report = model_report(service, gpu, settings)
        if gpu is not None:
            record_lora_detections(store, gpu)
        runtime.record_model_launch(director.bundle_id, gpu_bundle_id, report)
    except BaseException:
        runtime.close()
        raise
    settle_backups(store)  # W28b: the database is known good now; its backups have done their job
    if store.retired_sheet_files or RETIRED_SHEETS_UNTIL in store.migration.applied:  # W37: once, after migration 24
        remove_retired_sheets(settings.cast_dir, store.retired_sheet_files,
                              [a["actor_id"] for a in cast.rows.actors()] if cast is not None else [])  # fmt: skip
    # A restored queue and re-runs go on (everything its renders use is set), unless the scene never answered the
    # length question while the length model is missing: then it waits for the answer (W16b).
    runtime.resume_restored_queue()
    return runtime
