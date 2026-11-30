"""Identity and ageing yardstick (post-S13 I1): development and evaluation tooling only.

Nothing under ``dev/`` is part of the shipped application: ``src/i_am_the_director_now`` never imports
it (a unit test checks), and its one extra dependency, ``opencv-python-headless``, is in the ``dev``
dependency group only. The face models (YuNet detection, MIT; SFace identity, Apache-2.0; both from
the official OpenCV Zoo) are fetched into ``.local/cache/eval-models/`` and verified by SHA-256
(:mod:`identity_eval.eval_models`).

Modules:

* :mod:`identity_eval.eval_models` - the two ONNX models: pinned URLs, sizes, SHA-256, fetch/verify.
* :mod:`identity_eval.faces` - YuNet + SFace: detect, gate, align, embed.
* :mod:`identity_eval.metrics` - per-segment identity, skin colour (CIELAB), texture, seams, cost.
* :mod:`identity_eval.thresholds` - the frozen thresholds file and its hash check.
* :mod:`identity_eval.verdict` - pass/fail of a chain against the frozen thresholds.
* :mod:`identity_eval.protocol` - the frozen chain protocol (fixtures, canned directions, size).
* :mod:`identity_eval.media_io` - FFmpeg decode helpers (the clone's recorded FFmpeg).
* :mod:`identity_eval.sheets` - contact sheets.
* :mod:`identity_eval.join_probe` - the hand-off join step (post-S13 H1): first new raw frames against the
  regenerated prefix (mean luma, luma std ratio, high-pass detail ratio) and its predeclared classes.
* :mod:`identity_eval.latent_stats` - per-channel latent statistics across the hand-off and the continuity
  what-if maps (torch; post-S13 H1).

Entry points (``python -I dev/identity_eval/<script>.py``; each puts ``dev`` and ``src`` on the path):
``fetch_models.py``, ``calibrate.py``, ``run_chain.py``, ``worker_hook.py``, ``score_run.py``, ``join_probe.py``,
``tone_chain.py`` (post-S13 T1: a requested lighting change mid-chain under the tone hold) and ``tone_report.py``
(post-S13 T1: whole-frame against face tone per segment, and the recorded tone hold).
"""
