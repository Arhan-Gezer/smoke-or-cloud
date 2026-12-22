"""Horizon profile and ground-contact feature group (#11).

Goal: make the project's core hypothesis measurable — smoke rises from the terrain so its
box extends below the horizon, while clouds float above the horizon. Reads the cached sky
mask produced by features/sky.py.
"""
import cv2
import numpy as np
import pandas as pd

from features import sky
from features.common import cached

GROUP = "horizon"
NAMES = ["bottom_to_horizon", "touches_ground", "above_horizon_ratio"]

# Named parameters (each with a one-line rationale for Report §4.1)
MAX_NAN_COL_FRAC = 0.50   # reject horizon if >50% of columns start with False at the top row
SMOOTH_WINDOW = 31        # 31-column rolling median removes jagged steps and narrow towers/poles
TOUCH_MARGIN = 0.01       # box bottom must reach >=1% of image height below horizon to touch ground


def horizon_profile(mask):
    """Estimate per-column horizon y-coordinate from a boolean sky mask.

    For each column, the raw horizon is the count of leading True pixels from row 0 down
    to the first False pixel. Columns whose top pixel is False (e.g. FIgLib corners or
    timestamp overlays) are treated as NaN; if more than MAX_NAN_COL_FRAC of columns are
    NaN, returns None. Otherwise smooths with a centered rolling median and interpolates
    any remaining gaps.
    """
    if mask is None:
        return None

    h, _ = mask.shape
    profile = np.where(mask.all(axis=0), float(h), np.argmax(~mask, axis=0).astype(np.float64))
    profile[~mask[0, :]] = np.nan

    if float(np.isnan(profile).mean()) > MAX_NAN_COL_FRAC:
        return None

    series = pd.Series(profile)
    smoothed = series.rolling(SMOOTH_WINDOW, center=True, min_periods=1).median()
    filled = smoothed.interpolate().bfill().ffill()
    return filled.to_numpy(dtype=np.float64)


def get_horizon(img_bgr, cache):
    """Return the cached horizon profile for `img_bgr`, computing it once per image."""
    def _compute():
        mask = sky.get_mask(img_bgr, cache)
        return horizon_profile(mask)

    return cached(cache, "horizon", _compute)


def extract(img_bgr, box, cache):
    """Horizon-relative vertical position features for one candidate box."""
    profile = get_horizon(img_bgr, cache)
    if profile is None:
        return {name: float(np.nan) for name in NAMES}

    h = float(img_bgr.shape[0])
    x1, y1, x2, y2 = (int(v) for v in box)
    if x2 <= x1 or y2 <= y1:
        return {name: float(np.nan) for name in NAMES}

    hy = float(np.median(profile[x1:x2]))
    bottom_to_horizon = float((y2 - hy) / h)
    touches_ground = 1.0 if y2 > hy + TOUCH_MARGIN * h else 0.0
    above_horizon_ratio = float(np.clip((hy - y1) / float(y2 - y1), 0.0, 1.0))

    return {
        "bottom_to_horizon": bottom_to_horizon,
        "touches_ground": touches_ground,
        "above_horizon_ratio": above_horizon_ratio,
    }


def debug_image(img_bgr, boxes):
    """Draw the horizon profile as a red line and annotate each box with bottom_to_horizon."""
    out = img_bgr.copy()
    cache = {}
    profile = get_horizon(img_bgr, cache)

    img_h, img_w = img_bgr.shape[:2]
    if profile is None:
        cv2.putText(out, "no horizon", (12, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2, cv2.LINE_AA)
    else:
        xs = np.arange(img_w, dtype=np.int32)
        ys = np.clip(np.round(profile), 0, img_h - 1).astype(np.int32)
        pts = np.stack([xs, ys], axis=1).reshape(-1, 1, 2)
        cv2.polylines(out, [pts], isClosed=False, color=(0, 0, 255), thickness=2)

    for box in boxes:
        x1 = max(0, int(round(box[0])))
        y1 = max(0, int(round(box[1])))
        x2 = min(img_w, int(round(box[2])))
        y2 = min(img_h, int(round(box[3])))
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 255), 2)
        if profile is not None and x2 > x1 and y2 > y1:
            b2h = extract(img_bgr, (x1, y1, x2, y2), cache)["bottom_to_horizon"]
            cv2.putText(out, f"{b2h:+.2f}", (x2 + 4, max(16, y1 + 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)
    return out
