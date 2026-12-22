"""Horizon profile and ground-contact feature group (#11).

Goal: make the project's core hypothesis measurable — smoke rises from the terrain so its
box extends below the horizon, while clouds float above the horizon. Reads the cached sky
mask produced by features/sky.py.

The horizon is the LOWEST sky pixel of each column, not the first non-sky pixel from the
top: textured clouds, camera overlays (FIgLib timestamps) and antennas leave holes in the
sky mask, and a scan from the top stops at the first hole, above the clouds. Clouds close to
the horizon can be missing from the mask altogether because they are not smooth, so the
line then continues downwards while the pixels stay on the bright side of Otsu's threshold.
Measured on 27 hand-annotated frames (docs/kaynak-notlari.md, section 1).
"""
import cv2
import numpy as np
import pandas as pd

from features import sky
from features.common import cached

GROUP = "horizon"
NAMES = ["bottom_to_horizon", "touches_ground", "above_horizon_ratio"]

# Named parameters (each with a one-line rationale for Report §4.1)
MAX_NAN_COL_FRAC = 0.50   # reject the horizon if >50% of the columns have no sky pixel at all
SMOOTH_WINDOW = 31        # 31-column rolling median removes jagged steps and narrow towers/poles
TOUCH_MARGIN = 0.01       # a box bottom up to 1% of the image height above the horizon still touches the
                          # ground: distant plumes start exactly on the line, whose own error is about 1%


def _smooth_columns(profile):
    """Centered rolling median over the columns; remaining gaps are interpolated."""
    smoothed = pd.Series(profile).rolling(SMOOTH_WINDOW, center=True, min_periods=1).median()
    return smoothed.interpolate().bfill().ffill().to_numpy(dtype=np.float64)


def bright_side(img_bgr):
    """Pixels on the bright side of Otsu's threshold on blurred HSV V (same step as sky.py)."""
    v = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)[:, :, 2]
    v = cv2.GaussianBlur(v, (sky.BLUR_KSIZE, sky.BLUR_KSIZE), 0)
    _, bright = cv2.threshold(v, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return bright > 0


def horizon_profile(mask, bright=None):
    """Estimate per-column horizon y-coordinate from a boolean sky mask.

    For each column the raw horizon is the row below the lowest True pixel (scan from the
    bottom). Columns without any sky are NaN; if more than MAX_NAN_COL_FRAC of the columns
    are NaN, returns None. Otherwise the profile is smoothed with a centered rolling median
    and gaps are interpolated. With `bright` (bool array, see bright_side), each column then
    moves down to its first non-bright pixel at or below the profile, which carries the line
    through textured clouds that the sky mask misses, and is smoothed again.
    """
    if mask is None:
        return None

    h, _ = mask.shape
    profile = np.where(mask.any(axis=0), h - np.argmax(mask[::-1], axis=0), np.nan).astype(np.float64)
    if float(np.isnan(profile).mean()) > MAX_NAN_COL_FRAC:
        return None
    profile = _smooth_columns(profile)

    if bright is not None:
        rows = np.arange(h)[:, None]
        dark_below = ~bright & (rows >= np.floor(profile)[None, :])
        profile = np.where(dark_below.any(axis=0), np.argmax(dark_below, axis=0), profile)
        profile = _smooth_columns(profile)
    return profile


def get_horizon(img_bgr, cache):
    """Return the cached horizon profile for `img_bgr`, computing it once per image."""
    def _compute():
        mask = sky.get_mask(img_bgr, cache)
        return None if mask is None else horizon_profile(mask, bright_side(img_bgr))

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
    touches_ground = 1.0 if y2 >= hy - TOUCH_MARGIN * h else 0.0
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
