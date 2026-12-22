import numpy as np

from dip_features import FEATURE_GROUPS, FEATURE_NAMES, extract_roi_dip_features
from features import horizon, sky


def flat_horizon_scene(h=600, w=800, horizon_y=300, seed=0):
    """Smooth bright sky above `horizon_y`, dark textured terrain below."""
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), dtype=np.uint8)
    sky_noise = rng.integers(-2, 3, size=(horizon_y, w, 3))
    img[:horizon_y, :] = np.clip(200 + sky_noise, 0, 255).astype(np.uint8)
    img[horizon_y:, :] = rng.integers(0, 121, size=(h - horizon_y, w, 3), dtype=np.uint8)
    return img


def tilted_horizon_scene(h=600, w=800, y_left=250, y_right=350, seed=1):
    """Horizon sloping linearly from `y_left` on the left edge to `y_right` on the right."""
    rng = np.random.default_rng(seed)
    sky_img = np.clip(200 + rng.integers(-2, 3, size=(h, w, 3)), 0, 255).astype(np.uint8)
    terrain_img = rng.integers(0, 121, size=(h, w, 3), dtype=np.uint8)
    ys = np.arange(h)[:, None]
    horizon_ys = np.linspace(y_left, y_right, w)[None, :]
    return np.where((ys < horizon_ys)[:, :, None], sky_img, terrain_img)


def test_horizon_module_is_loaded_by_dip_features():
    assert "horizon" in FEATURE_GROUPS
    assert FEATURE_GROUPS["horizon"] == ["bottom_to_horizon", "touches_ground", "above_horizon_ratio"]
    for name in horizon.NAMES:
        assert name in FEATURE_NAMES


def test_flat_horizon_profile_and_boxes():
    img = flat_horizon_scene(h=600, w=800, horizon_y=300)
    mask = sky.sky_mask(img)
    profile = horizon.horizon_profile(mask)
    assert profile is not None and profile.shape == (800,)
    assert 290.0 <= float(np.median(profile)) <= 302.0

    cache = {}
    # Above horizon
    above = horizon.extract(img, (100, 100, 200, 200), cache)
    assert abs(above["bottom_to_horizon"] - (-100.0 / 600.0)) < 0.03
    assert above["touches_ground"] == 0.0
    assert above["above_horizon_ratio"] == 1.0

    # Straddling horizon (y1=250, y2=400)
    straddling = horizon.extract(img, (100, 250, 200, 400), cache)
    assert abs(straddling["bottom_to_horizon"] - (100.0 / 600.0)) < 0.03
    assert straddling["touches_ground"] == 1.0
    assert 0.25 <= straddling["above_horizon_ratio"] <= 0.40

    # Completely below horizon
    below = horizon.extract(img, (100, 350, 200, 450), cache)
    assert below["above_horizon_ratio"] == 0.0
    assert below["touches_ground"] == 1.0


def test_tilted_horizon_increases_left_to_right():
    img = tilted_horizon_scene(h=600, w=800, y_left=250, y_right=350)
    cache = {}
    profile = horizon.get_horizon(img, cache)
    assert profile is not None
    assert float(np.median(profile[:150])) < float(np.median(profile[-150:]))

    # Same vertical span (y=240..320) on the left vs on the right
    left_box = horizon.extract(img, (40, 240, 140, 320), cache)
    right_box = horizon.extract(img, (660, 240, 760, 320), cache)
    assert left_box["bottom_to_horizon"] > right_box["bottom_to_horizon"] + 0.08
    assert left_box["touches_ground"] == 1.0 and right_box["touches_ground"] == 0.0


def test_night_image_returns_nan():
    night = np.full((600, 800, 3), 20, dtype=np.uint8)
    feats = horizon.extract(night, (100, 200, 250, 350), {})
    assert list(feats.keys()) == horizon.NAMES
    assert all(np.isnan(v) for v in feats.values())


def test_horizon_profile_rejects_mostly_nan_columns_and_fills_small_gaps():
    # >50% of the columns have no sky at all -> None
    mostly_false = np.zeros((100, 200), dtype=bool)
    mostly_false[:50, :90] = True
    assert horizon.horizon_profile(mostly_false) is None

    # Small left/right corners (like FIgLib) are interpolated cleanly
    with_corners = np.zeros((100, 200), dtype=bool)
    with_corners[:60, 20:180] = True
    prof = horizon.horizon_profile(with_corners)
    assert prof is not None and not np.isnan(prof).any()
    assert np.allclose(prof, 60.0)


def test_horizon_reuses_sky_cache(monkeypatch):
    img = flat_horizon_scene(h=400, w=600, horizon_y=200)
    sky_calls = []
    orig = sky.sky_mask

    def spy(im):
        sky_calls.append(1)
        return orig(im)

    monkeypatch.setattr(sky, "sky_mask", spy)
    cache = {}
    extract_roi_dip_features(img, [50, 50, 150, 150], cache)
    extract_roi_dip_features(img, [200, 220, 320, 340], cache)
    assert len(sky_calls) == 1
    assert "sky_mask" in cache and "horizon" in cache


def test_debug_image_returns_valid_bgr():
    day = flat_horizon_scene(h=400, w=600, horizon_y=200)
    out_day = horizon.debug_image(day, [(100, 150, 200, 250)])
    assert out_day.shape == day.shape and out_day.dtype == np.uint8

    night = np.full((400, 600, 3), 20, dtype=np.uint8)
    out_night = horizon.debug_image(night, [(100, 150, 200, 250)])
    assert out_night.shape == night.shape and out_night.dtype == np.uint8


def test_holes_in_the_sky_do_not_lift_the_horizon():
    """A timestamp strip and a dark cloud leave holes in the mask; the horizon stays below them."""
    mask = np.zeros((100, 200), dtype=bool)
    mask[:60] = True
    mask[2:6, :120] = False       # overlay text close to the top
    mask[20:40, 100:180] = False  # textured cloud
    assert np.allclose(horizon.horizon_profile(mask), 60.0)


def test_bright_clouds_missing_from_the_mask_are_crossed():
    """The mask ends at row 30, but the bright cloud band goes on down to the terrain at row 60."""
    mask = np.zeros((100, 200), dtype=bool)
    mask[:30] = True
    bright = np.zeros((100, 200), dtype=bool)
    bright[:60] = True
    bright[80:90] = True          # a bright roof further down is not part of the sky
    assert np.allclose(horizon.horizon_profile(mask), 30.0)
    assert np.allclose(horizon.horizon_profile(mask, bright), 60.0)


def test_textured_cloud_band_above_the_terrain():
    """Whole module on an image: smooth sky, textured bright clouds, dark terrain."""
    rng = np.random.default_rng(3)
    img = flat_horizon_scene(h=600, w=800, horizon_y=360)
    img[200:360] = rng.integers(170, 256, size=(160, 800, 3), dtype=np.uint8)
    cache = {}
    assert abs(float(np.median(horizon.get_horizon(img, cache))) - 360) <= 8
    cloud = horizon.extract(img, (300, 230, 420, 320), cache)
    assert cloud["touches_ground"] == 0.0 and cloud["above_horizon_ratio"] == 1.0
    plume = horizon.extract(img, (300, 300, 360, 420), cache)
    assert plume["touches_ground"] == 1.0


def test_distant_plume_starting_on_the_horizon_touches_the_ground():
    img = flat_horizon_scene(h=600, w=800, horizon_y=300)
    cache = {}
    hy = float(np.median(horizon.get_horizon(img, cache)[300:340]))
    margin = horizon.TOUCH_MARGIN * 600
    on_line = horizon.extract(img, (300, 240, 340, int(round(hy))), cache)
    assert on_line["touches_ground"] == 1.0
    clearly_above = horizon.extract(img, (300, 240, 340, int(hy - 3 * margin)), cache)
    assert clearly_above["touches_ground"] == 0.0
