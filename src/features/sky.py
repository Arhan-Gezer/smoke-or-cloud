"""Sky (and cloud) segmentation feature group (#10).

Goal: separate the region above the terrain (sky and clouds together) from the textured
terrain below. Clouds are white or grey, so a colour rule such as B > R would drop them;
instead this module combines brightness thresholding (Otsu on HSV V), local smoothness
(box-averaged Sobel magnitude), morphological closing/opening, top-row connectivity, and
hole filling for regions not connected to the bottom edge.
"""
import cv2
import numpy as np

from features.common import cached, ring_window

GROUP = "sky"
NAMES = ["sky_fraction", "sky_fraction_ring"]

# Named parameters (each with a one-line rationale for Report §4.1)
BLUR_KSIZE = 5            # 5x5 Gaussian blur on V suppresses sensor/JPEG noise before Otsu
DARK_MEAN = 40.0          # mean HSV-V below this indicates a night/dawn frame -> None
MIN_SEPARATION = 25.0     # minimum mean-V gap between Otsu classes; below this is uniform fog -> None
SOBEL_BOX_KSIZE = 9       # 9x9 box average of Sobel magnitude separates smooth sky from textured terrain
SMOOTH_MAX = 0.05         # max mean Sobel magnitude (0-1 scale) for smooth sky/cloud pixels
MORPH_WIDTH_FRAC = 0.012  # ellipse kernel size as 1.2% of image width, rounded to odd (15 px at 1280)
MIN_COMPONENT_FRAC = 0.01 # top-touching components smaller than 1% of image area are ignored


def _morph_kernel_size(img_w):
    """Odd morphological kernel diameter scaled to image width (15 px at 1280 px)."""
    k = int(round(img_w * MORPH_WIDTH_FRAC))
    k = max(3, k)
    if k % 2 == 0:
        k += 1
    return k


def sky_mask(img_bgr):
    """Segment the sky+cloud region above the terrain.

    Returns a bool array of shape (H, W), or None when the frame is too dark, lacks
    sky/terrain brightness separation (uniform fog), or has no valid top component.
    """
    h, w = img_bgr.shape[:2]

    # 1. Blurred HSV Value (brightness) channel.
    v = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)[:, :, 2]
    v = cv2.GaussianBlur(v, (BLUR_KSIZE, BLUR_KSIZE), 0)

    # 2. Dark frame guard (night/dawn).
    if float(v.mean()) < DARK_MEAN:
        return None

    # 3. Otsu threshold on V.
    _, bright_u8 = cv2.threshold(v, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bright = bright_u8 > 0

    # 4. Separation guard: reject scenes where Otsu does not split two brightness clusters.
    if not bright.any() or bright.all():
        return None
    if float(v[bright].mean()) - float(v[~bright].mean()) < MIN_SEPARATION:
        return None

    # 5. Smoothness: 3x3 Sobel magnitude on [0, 1] grey, averaged over a 9x9 box.
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    smooth = cv2.blur(mag, (SOBEL_BOX_KSIZE, SOBEL_BOX_KSIZE)) < SMOOTH_MAX

    # 6. Combine brightness and smoothness.
    cand = (bright & smooth).astype(np.uint8) * 255

    # 7. Morphological closing (fill small holes inside clouds) then opening (remove terrain specks).
    k = _morph_kernel_size(w)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    cleaned = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel)

    # 8. Union of connected components touching the top row with area >= 1% of image.
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    if num_labels <= 1:
        return None

    min_area = MIN_COMPONENT_FRAC * h * w
    top_labels = np.unique(labels[0, :])
    valid = [int(lbl) for lbl in top_labels if lbl > 0 and stats[lbl, cv2.CC_STAT_AREA] >= min_area]
    if not valid:
        return None

    mask = np.isin(labels, valid)

    # 9. Hole filling: add any non-mask region not connected to the bottom row (recovers
    # cloud interiors disconnected from the sky by their boundary gradient).
    inv = (~mask).astype(np.uint8)
    _, inv_labels = cv2.connectedComponents(inv, connectivity=8)
    bottom_labels = np.unique(inv_labels[-1, :])
    bottom_labels = bottom_labels[bottom_labels > 0]
    ground = np.isin(inv_labels, bottom_labels)
    return ~ground


def get_mask(img_bgr, cache):
    """Return the cached sky mask for `img_bgr`, computing it once per image."""
    return cached(cache, "sky_mask", lambda: sky_mask(img_bgr))


def extract(img_bgr, box, cache):
    """Sky fraction inside `box` and inside the surrounding ring."""
    mask = get_mask(img_bgr, cache)
    if mask is None:
        return {"sky_fraction": float(np.nan), "sky_fraction_ring": float(np.nan)}

    x1, y1, x2, y2 = (int(v) for v in box)
    box_mask = mask[y1:y2, x1:x2]
    sky_frac = float(box_mask.mean()) if box_mask.size > 0 else float(np.nan)

    ys, xs, ring = ring_window(mask.shape, (x1, y1, x2, y2))
    sky_frac_ring = float(mask[ys, xs][ring].mean()) if ring.any() else float(np.nan)

    return {"sky_fraction": sky_frac, "sky_fraction_ring": sky_frac_ring}


def debug_image(img_bgr, boxes):
    """Overlay the sky mask in semi-transparent green and draw boxes in yellow."""
    out = img_bgr.copy()
    mask = sky_mask(img_bgr)

    if mask is None:
        cv2.putText(out, "no mask", (12, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2, cv2.LINE_AA)
    else:
        green = np.array([0, 255, 0], dtype=np.float32)
        out[mask] = np.clip(0.65 * out[mask].astype(np.float32) + 0.35 * green, 0, 255).astype(np.uint8)

    img_h, img_w = img_bgr.shape[:2]
    for box in boxes:
        x1 = max(0, int(round(box[0])))
        y1 = max(0, int(round(box[1])))
        x2 = min(img_w, int(round(box[2])))
        y2 = min(img_h, int(round(box[3])))
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 255), 2)
    return out
