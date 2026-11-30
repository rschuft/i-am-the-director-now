"""Identity and ageing yardstick (post-S13 I1): development and evaluation tooling only.

It is not part of the shipped application: ``src/i_am_the_director_now`` never imports it (a unit test
checks). Its OpenCV use is the app's own ``opencv-python-headless`` dependency. The face models (YuNet detection, MIT; SFace identity, Apache-2.0; both from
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

Entry points (``python -I tests/windows_gpu/identity_eval/<script>.py``; each puts ``tests/windows_gpu`` on the
path): ``fetch_models.py``, ``score_run.py`` and ``join_probe.py``. The chain runner and worker hook that produced
the runs they score are no longer in the tree.
"""
