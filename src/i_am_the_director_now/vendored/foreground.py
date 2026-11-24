# Foreground colour estimation by blur fusion (Forte and Pitie, "Approximate Fast Foreground Colour Estimation",
# ICIP 2021; https://github.com/Photoroom/fast-foreground-estimation, MIT).
# Vendored (post-S13 C2c) from the functions refine_foreground / FB_blur_fusion_foreground_estimator(_2) of handler.py
# in the Hugging Face repository ZhengPeng7/BiRefNet at revision e2bf8e4460fc8fa32bba5ea4d94b3233d367b0e4 (git blob
# a7125cb498ca55e30b3632caa474056dff1f59a5; MIT, Copyright (c) 2024 Peng Zheng and the BiRefNet contributors; the
# full text is docs/licenses/BiRefNet.LICENSE.txt). Unchanged in computation; PIL conversions moved to the caller.
# The rest of handler.py (a hosted endpoint that fetches an image URL) is not vendored and never runs.
"""Estimate the subject's own colours at soft matte edges (hair), so a new background does not show the old one's
colour through them."""

from __future__ import annotations

import numpy as np


def estimate_foreground(image: np.ndarray, alpha: np.ndarray, r: int = 90) -> np.ndarray:
    """``image`` HxWx3 float in [0, 1], ``alpha`` HxW float in [0, 1] -> the foreground colours, HxWx3 in [0, 1]."""
    alpha = alpha[:, :, None]
    foreground, blur_background = _blur_fusion(image, image, image, alpha, r)
    return _blur_fusion(image, foreground, blur_background, alpha, r=6)[0]


def _blur_fusion(image: np.ndarray, F: np.ndarray, B: np.ndarray, alpha: np.ndarray, r: int = 90):
    import cv2

    blurred_alpha = cv2.blur(alpha, (r, r))[:, :, None]

    blurred_FA = cv2.blur(F * alpha, (r, r))
    blurred_F = blurred_FA / (blurred_alpha + 1e-5)

    blurred_B1A = cv2.blur(B * (1 - alpha), (r, r))
    blurred_B = blurred_B1A / ((1 - blurred_alpha) + 1e-5)
    F = blurred_F + alpha * (image - alpha * blurred_F - (1 - alpha) * blurred_B)
    F = np.clip(F, 0, 1)
    return F, blurred_B
