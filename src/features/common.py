"""Helpers shared by dip_features.py and the feature modules in this package.

Modules in src/features must not import dip_features (that would be a circular import).
Anything two modules need lives here.
"""
import cv2
import numpy as np

DCP_PATCH = 15        # local-minimum window of the dark channel, in pixels
SURROUND_PAD = 0.2    # ring width as a fraction of the box size (at least 4 px)


def dark_channel(img_bgr, patch=DCP_PATCH):
    """Dark Channel Prior: min over channels, then a patch x patch minimum filter."""
    b, g, r = cv2.split(img_bgr)
    min_rgb = cv2.min(cv2.min(b, g), r)   # same values as np.min(axis=2), about 20 times faster
    patch = max(1, min(patch, min(img_bgr.shape[:2])))
    if patch % 2 == 0:
        patch -= 1
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(patch, 1), max(patch, 1)))
    return cv2.erode(min_rgb, kernel)


def ring_window(img_shape, box, pad=SURROUND_PAD):
    """Window around a box and the ring between the box and that window.

    box is (x1, y1, x2, y2) in integer pixels, already clipped to the image. The box is
    enlarged by max(4, int(pad * side)) pixels on every side and clipped to the image.
    Returns (ys, xs, ring): ys and xs are slices of the enlarged window, ring is a bool
    array of the window's shape, True on the ring and False inside the box. When the box
    covers the whole image, ring.any() is False. Same ring as dip_features.ring_mean.

        ys, xs, ring = ring_window(gray.shape, box)
        ring_pixels = gray[ys, xs][ring]
    """
    img_h, img_w = img_shape[:2]
    x1, y1, x2, y2 = (int(v) for v in box)
    pad_x = max(4, int(pad * (x2 - x1)))
    pad_y = max(4, int(pad * (y2 - y1)))
    sx1, sy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
    sx2, sy2 = min(img_w, x2 + pad_x), min(img_h, y2 + pad_y)
    ring = np.ones((sy2 - sy1, sx2 - sx1), dtype=bool)
    ring[y1 - sy1:y2 - sy1, x1 - sx1:x2 - sx1] = False
    return slice(sy1, sy2), slice(sx1, sx2), ring


def cached(cache, key, fn):
    """Return cache[key], computing it with fn() on first use.

    Whole-image maps (sky mask, transmission map) are computed once per image: every
    candidate box of an image receives the same cache dict.
    """
    if key not in cache:
        cache[key] = fn()
    return cache[key]
