"""Histogram distance feature group (#13).

Question: how different is the inside of the box from its immediate surroundings? The
existing `surround_v_diff` compares two mean grey levels only. Here the whole distributions
are compared, for hue-saturation (colour) and for grey level (brightness), so a candidate
with the same mean but a different spread still stands out.

Both histograms are normalized to sum 1, because the box and the ring differ in area.
"""
import cv2
import numpy as np

from features.common import cached, ring_window

GROUP = "histogram"
NAMES = ["hist_bhatta_hs", "hist_chi2_gray"]

# Named parameters (each with a one-line rationale for Report section 4.1)
HS_BINS = (30, 32)   # 6 degrees of hue x 8 saturation levels per bin: tolerant to small colour noise
GRAY_BINS = 32       # 8 grey levels per bin: small crops cannot fill 256 bins


def _normalized_hist(images, channels, mask, bins, ranges):
    hist = cv2.calcHist(images, channels, mask, bins, ranges)
    return cv2.normalize(hist, None, alpha=1.0, norm_type=cv2.NORM_L1)


def box_ring_histograms(img_bgr, box, cache):
    """(hs_box, hs_ring, gray_box, gray_ring), each summing to 1, or None if there is no ring."""
    ys, xs, ring = ring_window(img_bgr.shape, box)
    if not ring.any() or ring.all():
        return None
    hsv = cached(cache, "hsv", lambda: cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV))[ys, xs]
    gray = cached(cache, "gray", lambda: cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY))[ys, xs]
    ring_mask = ring.astype(np.uint8) * 255
    box_mask = 255 - ring_mask
    hs = [_normalized_hist([hsv], [0, 1], m, list(HS_BINS), [0, 180, 0, 256]) for m in (box_mask, ring_mask)]
    grey = [_normalized_hist([gray], [0], m, [GRAY_BINS], [0, 256]) for m in (box_mask, ring_mask)]
    return hs[0], hs[1], grey[0], grey[1]


def extract(img_bgr, box, cache):
    """Bhattacharyya distance of the H-S histograms (0 same, 1 disjoint) and symmetric
    chi-square distance of the grey histograms (0 same, 4 disjoint) between box and ring."""
    hists = box_ring_histograms(img_bgr, box, cache)
    if hists is None:
        return {name: float(np.nan) for name in NAMES}
    hs_box, hs_ring, g_box, g_ring = hists
    return {
        "hist_bhatta_hs": float(cv2.compareHist(hs_box, hs_ring, cv2.HISTCMP_BHATTACHARYYA)),
        # _ALT is the symmetric version; plain HISTCMP_CHISQR divides by the first histogram only
        "hist_chi2_gray": float(cv2.compareHist(g_box, g_ring, cv2.HISTCMP_CHISQR_ALT)),
    }


def debug_image(img_bgr, boxes):
    """Draw each box (yellow) and its ring (blue) with the two distances next to it."""
    out, cache = img_bgr.copy(), {}
    img_h, img_w = img_bgr.shape[:2]
    for b in boxes:
        x1, y1 = max(0, int(round(b[0]))), max(0, int(round(b[1])))
        x2, y2 = min(img_w, int(round(b[2]))), min(img_h, int(round(b[3])))
        if x2 <= x1 or y2 <= y1:
            continue
        ys, xs, _ = ring_window(img_bgr.shape, (x1, y1, x2, y2))
        cv2.rectangle(out, (xs.start, ys.start), (xs.stop, ys.stop), (255, 160, 0), 1)
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 255), 2)
        f = extract(img_bgr, (x1, y1, x2, y2), cache)
        cv2.putText(out, f"HS {f['hist_bhatta_hs']:.2f}  grey {f['hist_chi2_gray']:.2f}", (x2 + 6, max(16, y1 + 14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)
    return out
