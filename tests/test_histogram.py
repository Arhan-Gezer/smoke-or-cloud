import numpy as np
import pytest

from dip_features import FEATURE_GROUPS, extract_roi_dip_features
from features import histogram

BOX = (60, 40, 120, 90)


def two_colours(outside, inside, h=150, w=200):
    img = np.empty((h, w, 3), np.uint8)
    img[:] = outside
    x1, y1, x2, y2 = BOX
    img[y1:y2, x1:x2] = inside
    return img


def test_histogram_module_is_loaded_by_dip_features():
    assert FEATURE_GROUPS["histogram"] == histogram.NAMES
    feats = extract_roi_dip_features(two_colours((50, 50, 50), (200, 200, 200)), list(BOX), {})
    assert feats["hist_chi2_gray"] > 3


def test_uniform_image_has_zero_distance():
    f = histogram.extract(two_colours((120, 130, 140), (120, 130, 140)), BOX, {})
    assert abs(f["hist_bhatta_hs"]) < 1e-6 and abs(f["hist_chi2_gray"]) < 1e-6


def test_colour_change_is_seen_by_the_hue_saturation_histogram():
    f = histogram.extract(two_colours((0, 0, 255), (255, 0, 0)), BOX, {})   # blue box on red
    assert f["hist_bhatta_hs"] > 0.9


def test_brightness_change_is_seen_only_by_the_grey_histogram():
    f = histogram.extract(two_colours((50, 50, 50), (200, 200, 200)), BOX, {})
    assert f["hist_chi2_gray"] > 3 and abs(f["hist_bhatta_hs"]) < 1e-6


def test_same_mean_different_spread_is_detected():
    """What surround_v_diff cannot see: equal means, different distributions."""
    img = two_colours((128, 128, 128), (128, 128, 128))
    x1, y1, x2, y2 = BOX
    checker = np.indices((y2 - y1, x2 - x1)).sum(0) % 2
    img[y1:y2, x1:x2] = np.where(checker, 178, 78)[..., None]
    assert abs(img[y1:y2, x1:x2].mean() - 128) < 1
    assert histogram.extract(img, BOX, {})["hist_chi2_gray"] > 3


def test_box_covering_the_image_gives_nan():
    img = two_colours((0, 0, 0), (9, 9, 9))
    f = histogram.extract(img, (0, 0, img.shape[1], img.shape[0]), {})
    assert all(np.isnan(v) for v in f.values())


@pytest.mark.parametrize("seed", range(5))
def test_value_ranges_on_random_images(seed):
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 256, (150, 200, 3), dtype=np.uint8)
    f = histogram.extract(img, BOX, {})
    assert 0 <= f["hist_bhatta_hs"] <= 1 and 0 <= f["hist_chi2_gray"] <= 4 + 1e-6


def test_colour_conversions_are_shared_between_boxes():
    cache = {}
    img = two_colours((10, 20, 30), (40, 50, 60))
    histogram.extract(img, BOX, cache)
    first = cache["hsv"]
    histogram.extract(img, (10, 10, 40, 40), cache)
    assert cache["hsv"] is first


def test_debug_image_keeps_the_input():
    img = two_colours((10, 20, 30), (40, 50, 60))
    before = img.copy()
    out = histogram.debug_image(img, [BOX, (500, 500, 510, 510)])
    assert out.shape == img.shape and np.array_equal(img, before)
