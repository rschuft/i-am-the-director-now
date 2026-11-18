"""MEASUREMENT ONLY (R1): the product GPU worker with two extra 241-frame render profiles.

Not a product path and not collected by pytest. ``test_r1_measurement.py`` launches it in place
of ``python -m i_am_the_director_now.inference.worker`` so the R1 10-second action renders pass
the protocol's locked-profile check in the worker. Everything else is the unchanged worker.
The recipe defaults (``recipe.RENDER_PROFILES``) are not changed for anyone else.
"""

import sys

from i_am_the_director_now.inference import recipe, worker

# (width, height, fps, frames): 241 = 8 * 30 + 1 frames, 10.04 s at 24 FPS.
R1_PROFILES = frozenset({(576, 320, 24, 241), (448, 256, 24, 241)})

if __name__ == "__main__":
    recipe.RENDER_PROFILES = recipe.RENDER_PROFILES | R1_PROFILES
    sys.exit(worker.main())
