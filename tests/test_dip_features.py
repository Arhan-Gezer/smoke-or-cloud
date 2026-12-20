import numpy as np

from dip_features import (EXTRA_MODULES, FEATURE_NAMES, circular_hue_stats, dark_channel,
                          extract_roi_dip_features)


def test_surround_is_a_ring_around_the_box():
    # bright 200 box on a flat 100 background: the true box-vs-surround difference is 100.
    # The first notebook version returned 49 here because its "surround" contained the box.
    img = np.full((400, 400, 3), 100, np.uint8)
    img[150:250, 150:250] = 200
    feats = extract_roi_dip_features(img, [150, 150, 250, 250])
    assert abs(feats["surround_v_diff"] - 100.0) < 1e-6


def test_surround_is_zero_when_box_covers_whole_image():
    img = np.full((50, 50, 3), 120, np.uint8)
    assert extract_roi_dip_features(img, [0, 0, 50, 50])["surround_v_diff"] == 0.0


def test_dark_channel_applies_local_minimum():
    # white image with one black pixel: plain per-pixel min would be 255 almost everywhere,
    # the dark channel spreads the black pixel over its 15x15 neighbourhood
    img = np.full((60, 60, 3), 255, np.uint8)
    img[30, 30] = 0
    dc = dark_channel(img, patch=15)
    assert dc[30, 30] == 0
    assert dc[23, 23] == 0 and dc[37, 37] == 0      # inside the 15x15 window
    assert dc[30, 45] == 255                         # outside it


def test_hue_mean_is_circular():
    # hue 2 and hue 178 are both red; a plain mean would say 90 (cyan)
    h = np.array([[2, 178]], np.uint8)
    s = np.array([[255, 255]], np.uint8)
    cos, sin, conc = circular_hue_stats(h, s)
    assert cos > 0.99 and abs(sin) < 0.01 and conc > 0.99


def test_hue_of_grey_region_has_zero_concentration():
    h = np.array([[10, 100]], np.uint8)
    s = np.zeros((1, 2), np.uint8)
    assert circular_hue_stats(h, s) == (0.0, 0.0, 0.0)


def test_feature_vector_shape_and_values():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (240, 320, 3), dtype=np.uint8)
    feats = extract_roi_dip_features(img, [40, 30, 200, 180])
    assert list(feats) == FEATURE_NAMES
    # 28 features live in dip_features.py; each module in src/features adds its own NAMES
    assert len(FEATURE_NAMES) == 28 + sum(len(mod.NAMES) for mod in EXTRA_MODULES)
    # the 28 are always defined; an extra feature may be NaN (e.g. no horizon found)
    assert all(np.isfinite(feats[name]) for name in FEATURE_NAMES[:28])


def test_tiny_box_is_skipped():
    img = np.zeros((100, 100, 3), np.uint8)
    assert extract_roi_dip_features(img, [10, 10, 12, 40]) is None
