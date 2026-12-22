import cv2
import numpy as np

from dip_features import FEATURE_GROUPS, FEATURE_NAMES, extract_roi_dip_features
from features import sky


def synthetic_scene(h=400, w=600, horizon_y=200, seed=0):
    """Upper half smooth bright (200 +/- small noise), lower half textured dark (0-120)."""
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), dtype=np.uint8)
    sky_noise = rng.integers(-2, 3, size=(horizon_y, w, 3))
    img[:horizon_y, :] = np.clip(200 + sky_noise, 0, 255).astype(np.uint8)
    img[horizon_y:, :] = rng.integers(0, 121, size=(h - horizon_y, w, 3), dtype=np.uint8)
    return img


def test_sky_module_is_loaded_by_dip_features():
    assert "sky" in FEATURE_GROUPS
    assert FEATURE_GROUPS["sky"] == ["sky_fraction", "sky_fraction_ring"]
    assert "sky_fraction" in FEATURE_NAMES and "sky_fraction_ring" in FEATURE_NAMES


def test_sky_mask_separates_upper_sky_and_lower_terrain():
    img = synthetic_scene()
    mask = sky.sky_mask(img)
    assert mask is not None and mask.shape == img.shape[:2] and mask.dtype == bool
    assert mask[:200, :].mean() > 0.95
    assert mask[200:, :].mean() < 0.05


def test_bright_cloud_ellipse_interior_stays_in_mask():
    # Step 9 (hole filling): a brighter cloud ellipse whose edge breaks smoothness
    # must still remain inside the sky mask.
    img = synthetic_scene()
    cv2.ellipse(img, (300, 100), (80, 35), 0, 0, 360, (245, 245, 245), -1)
    mask = sky.sky_mask(img)
    assert mask is not None
    # Check interior of the ellipse
    yy, xx = np.ogrid[:400, :600]
    inside = ((xx - 300) / 60.0) ** 2 + ((yy - 100) / 25.0) ** 2 <= 1.0
    assert mask[inside].mean() > 0.99


def test_isolated_bright_rectangle_in_terrain_is_excluded():
    img = synthetic_scene()
    img[260:340, 220:380] = 220
    mask = sky.sky_mask(img)
    assert mask is not None
    assert mask[260:340, 220:380].mean() < 0.05


def test_sky_and_terrain_box_fractions():
    img = synthetic_scene()
    cache = {}
    in_sky = sky.extract(img, (100, 30, 250, 150), cache)
    in_terrain = sky.extract(img, (100, 240, 250, 360), cache)
    assert in_sky["sky_fraction"] > 0.95
    assert in_sky["sky_fraction_ring"] > 0.95
    assert in_terrain["sky_fraction"] < 0.05
    assert in_terrain["sky_fraction_ring"] < 0.05


def test_night_image_returns_nan():
    night = np.full((400, 600, 3), 20, dtype=np.uint8)
    feats = sky.extract(night, (100, 100, 250, 250), {})
    assert np.isnan(feats["sky_fraction"])
    assert np.isnan(feats["sky_fraction_ring"])


def test_uniform_fog_returns_nan():
    # Brightness separation below MIN_SEPARATION -> mask is None -> NaN
    rng = np.random.default_rng(1)
    fog = rng.integers(140, 155, size=(400, 600, 3), dtype=np.uint8)
    assert sky.sky_mask(fog) is None
    feats = sky.extract(fog, (100, 100, 250, 250), {})
    assert np.isnan(feats["sky_fraction"]) and np.isnan(feats["sky_fraction_ring"])


def test_extract_returns_exact_names():
    img = synthetic_scene()
    feats = sky.extract(img, (100, 50, 250, 150), {})
    assert list(feats.keys()) == sky.NAMES


def test_full_image_box_has_nan_ring():
    img = synthetic_scene()
    feats = sky.extract(img, (0, 0, 600, 400), {})
    assert np.isfinite(feats["sky_fraction"])
    assert np.isnan(feats["sky_fraction_ring"])


def test_cache_stores_sky_mask_and_reuses_it(monkeypatch):
    img = synthetic_scene()
    calls = []
    orig = sky.sky_mask

    def spy(im):
        calls.append(1)
        return orig(im)

    monkeypatch.setattr(sky, "sky_mask", spy)
    cache = {}
    extract_roi_dip_features(img, [50, 50, 150, 150], cache)
    extract_roi_dip_features(img, [200, 250, 350, 350], cache)
    assert len(calls) == 1
    assert "sky_mask" in cache and cache["sky_mask"].shape == img.shape[:2]


def test_debug_image_returns_valid_bgr():
    day = synthetic_scene()
    out_day = sky.debug_image(day, [(100, 40, 250, 150)])
    assert out_day.shape == day.shape and out_day.dtype == np.uint8

    night = np.full((400, 600, 3), 20, dtype=np.uint8)
    out_night = sky.debug_image(night, [(100, 40, 250, 150)])
    assert out_night.shape == night.shape and out_night.dtype == np.uint8
