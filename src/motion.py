"""Did this place really change? Frame-to-frame pixel comparison for the camera memory (K29).

A new YOLO box is not yet a new thing: the confidence of a hill or a roof also moves up and down
from frame to frame. Smoke leaves a trace in the pixels, so a box may start an alarm only when the
inside of the box changed more than its surroundings since the last frames:

  1. registration   phase correlation finds the small shift between two frames (wind on the mast)
  2. crop           the same place in every frame, with three times the size of the box around it
  3. light          brightness and contrast of the old crops are matched on the surroundings only,
                    so a cloud shadow over the whole view is not a change of the box
  4. subtraction    |now - mean of the old crops|, on the lightness channel of LAB
  5. ratio          mean change inside the box / mean change around it

A ratio of 1 means the box changed as much as everything around it.
"""
import cv2
import numpy as np

GRID = (640, 360)        # frames are registered at this size
CROP = 160               # every crop is resized to CROP x CROP before the comparison
CONTEXT, MIN_SIDE = 3.0, 80
MAX_SHIFT = 40           # pixels; a larger shift is a failed registration, not wind
MIN_RESPONSE = 0.05      # peak height of the phase correlation; below it no common pattern was found
MARGIN = 6               # pixels between the box and what counts as its surroundings


def registration_gray(img_bgr):
    return cv2.resize(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY), GRID).astype(np.float32)


def shift_between(now_gray, old_gray, shape):
    """(dx, dy) in full-size pixels: what is at x now was at x + dx in the old frame."""
    window = cv2.createHanningWindow(GRID, cv2.CV_32F)
    (dx, dy), response = cv2.phaseCorrelate(now_gray, old_gray, window)
    dx, dy = dx * shape[1] / GRID[0], dy * shape[0] / GRID[1]
    return (dx, dy) if response >= MIN_RESPONSE and max(abs(dx), abs(dy)) <= MAX_SHIFT else (0.0, 0.0)


def square_crop(img, box, shift=(0.0, 0.0)):
    """Square around the box, CONTEXT times its longer side; outside the image the border repeats."""
    w, h = box[2] - box[0], box[3] - box[1]
    side = int(round(max(CONTEXT * max(w, h), MIN_SIDE)))
    x = int(round((box[0] + box[2]) / 2 + shift[0] - side / 2))
    y = int(round((box[1] + box[3]) / 2 + shift[1] - side / 2))
    pad = max(0, -x, -y, x + side - img.shape[1], y + side - img.shape[0])
    if pad:
        img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        x, y = x + pad, y + pad
    part = img[y:y + side, x:x + side]
    return cv2.resize(part, (CROP, CROP), interpolation=cv2.INTER_AREA if side > CROP else cv2.INTER_LINEAR)


def box_and_ring(box):
    """Masks of the box and of its surroundings inside a CROP x CROP crop."""
    side = max(CONTEXT * max(box[2] - box[0], box[3] - box[1]), MIN_SIDE)
    half_w = min(1.0, (box[2] - box[0]) / side) * CROP / 2
    half_h = min(1.0, (box[3] - box[1]) / side) * CROP / 2
    x0, x1 = int(CROP / 2 - half_w), int(np.ceil(CROP / 2 + half_w))
    y0, y1 = int(CROP / 2 - half_h), int(np.ceil(CROP / 2 + half_h))
    inside = np.zeros((CROP, CROP), dtype=bool)
    inside[y0:y1, x0:x1] = True
    ring = np.ones((CROP, CROP), dtype=bool)
    ring[max(0, y0 - MARGIN):y1 + MARGIN, max(0, x0 - MARGIN):x1 + MARGIN] = False
    return inside, ring


def difference_map(now_crop, old_crops, ring):
    """|now - old| in grey levels after matching the light of the old crops on the ring."""
    light = [cv2.cvtColor(cv2.GaussianBlur(c, (3, 3), 0), cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32)
             for c in (now_crop, *old_crops)]
    mean, spread = light[0][ring].mean(), max(light[0][ring].std(), 4.0)
    matched = [(o - o[ring].mean()) / max(o[ring].std(), 4.0) * spread + mean for o in light[1:]]
    return np.abs(light[0] - np.mean(matched, axis=0))


def pixel_change(now, olds, box, shifts=None):
    """Change inside the box relative to its surroundings; NaN without an earlier frame.

    now, olds: full frames (BGR). shifts: one (dx, dy) per old frame, computed here if missing.
    """
    olds = [o for o in olds if o is not None and o.shape == now.shape]
    if not olds:
        return float("nan")
    if shifts is None:
        gray = registration_gray(now)
        shifts = [shift_between(gray, registration_gray(o), now.shape) for o in olds]
    inside, ring = box_and_ring(box)
    change = difference_map(square_crop(now, box), [square_crop(o, box, s) for o, s in zip(olds, shifts)], ring)
    return float(change[inside].mean() / (change[ring].mean() + 1.0))
