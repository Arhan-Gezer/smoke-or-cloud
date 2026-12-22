"""Transmission map feature group (#12): how much haze or smoke lies in front of the scene.

Haze model: I = J * t + A * (1 - t). I is the image, J the clear scene, A the colour of the
air light and t the transmission: 1 means nothing in between, near 0 means fully veiled.
He, Sun and Tang (2009, 2011) estimate t with the dark channel prior: in a clear outdoor
patch at least one colour channel is very dark, and haze lifts that dark value.

The prior does not hold in the sky or on white surfaces, where t comes out low without any
haze. That is why the box is also compared with the ring around it (trans_diff_ring).

dark_channel_mean / _std in dip_features.py look only inside the box and do not divide by the
air light; the map here is normalised by the whole image, so frames are comparable.
"""
import cv2
import numpy as np

from features.common import DCP_PATCH, cached, dark_channel, ring_window

GROUP = "haze"  # same ablation group as dark_channel_mean and dark_channel_std
NAMES = ["trans_mean", "trans_std", "trans_diff_ring"]

OMEGA = 0.95         # He et al.: keep 5 % of the haze, so distant objects still look distant
AIRLIGHT_FRAC = 0.001  # He et al.: air light from the 0.1 % brightest dark-channel pixels
AIRLIGHT_MIN = 0.1   # night frames: avoids dividing by a colour that is almost black


def air_light(img, dark):
    """Mean colour (B, G, R in 0-1) of the pixels where the dark channel is brightest."""
    n = max(1, int(dark.size * AIRLIGHT_FRAC))
    top = np.argpartition(dark.ravel(), dark.size - n)[-n:]
    return np.maximum(img.reshape(-1, 3)[top].mean(axis=0), AIRLIGHT_MIN).astype(np.float32)


def transmission_map(img_bgr, patch=DCP_PATCH, omega=OMEGA):
    """float32 map (H x W) with values in 0-1. No guided-filter refinement: we only average it."""
    img = img_bgr.astype(np.float32) / 255.0
    air = air_light(img, dark_channel(img, patch))
    return np.clip(1.0 - omega * dark_channel(img / air, patch), 0.0, 1.0).astype(np.float32)


def get_transmission(img_bgr, cache):
    return cached(cache, "transmission", lambda: transmission_map(img_bgr))


def extract(img_bgr, box, cache):
    """trans_mean, trans_std: inside the box. trans_diff_ring: box mean minus ring mean;
    negative means the box is hazier than its surroundings. NaN when there is no ring."""
    trans = get_transmission(img_bgr, cache)
    x1, y1, x2, y2 = (int(v) for v in box)
    inside = trans[y1:y2, x1:x2]
    ys, xs, ring = ring_window(img_bgr.shape, box)
    around = trans[ys, xs][ring]
    mean = float(inside.mean())
    return {"trans_mean": mean, "trans_std": float(inside.std()),
            "trans_diff_ring": mean - float(around.mean()) if around.size else float("nan")}


def debug_image(img_bgr, boxes):
    """The image beside its transmission map (warm = low transmission), boxes drawn on both."""
    trans = transmission_map(img_bgr)
    heat = cv2.applyColorMap(np.round((1.0 - trans) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    out = np.hstack([img_bgr, heat])
    img_w = img_bgr.shape[1]
    for box in boxes:
        x1, y1, x2, y2 = (int(round(v)) for v in box)
        for dx in (0, img_w):
            cv2.rectangle(out, (x1 + dx, y1), (x2 + dx, y2), (0, 255, 0), 2)
    return out
