import numpy as np
import pytest

from dip_features import FEATURE_GROUPS, FEATURE_NAMES, extract_roi_dip_features
from features import haze
from features.common import DCP_PATCH

RED, GREY = (0, 0, 200), (200, 200, 200)   # BGR


def halves():
    """200 x 400: saturated red on the left (clear), light grey on the right (veiled)."""
    img = np.empty((200, 400, 3), np.uint8)
    img[:, :200], img[:, 200:] = RED, GREY
    return img


def test_haze_module_joins_the_existing_haze_group():
    assert FEATURE_GROUPS["haze"] == ["dark_channel_mean", "dark_channel_std"] + haze.NAMES
    feats = extract_roi_dip_features(halves(), [240, 50, 340, 150], {})
    assert set(haze.NAMES) <= set(feats) and set(haze.NAMES) <= set(FEATURE_NAMES)


def test_grey_is_veiled_and_saturated_colour_is_clear():
    t = haze.transmission_map(halves())
    assert t.dtype == np.float32 and t.shape == (200, 400) and t.min() >= 0 and t.max() <= 1
    assert t[:, 200 + DCP_PATCH:].max() < 0.2 and t[:, :200 - DCP_PATCH].min() > 0.8
    cache = {}
    assert haze.extract(halves(), (240, 50, 340, 150), cache)["trans_mean"] < 0.2
    assert haze.extract(halves(), (40, 50, 140, 150), cache)["trans_mean"] > 0.8


def test_ring_difference_is_negative_for_a_veiled_box_on_clear_ground():
    img = np.empty((200, 400, 3), np.uint8)
    img[:] = RED
    img[50:150, 150:250] = GREY
    f = haze.extract(img, (150, 50, 250, 150), {})
    assert f["trans_diff_ring"] < -0.5 and f["trans_std"] > 0.1


def test_more_haze_gives_lower_transmission():
    rng = np.random.default_rng(0)
    clear = rng.integers(0, 120, (240, 320, 3)).astype(np.float32)
    clear[:20] = 255   # a strip of white sky fixes the air light
    def veil(t):
        img = clear.copy()
        img[100:200, 100:200] = clear[100:200, 100:200] * t + 255 * (1 - t)
        inner = (100 + DCP_PATCH, 100 + DCP_PATCH, 200 - DCP_PATCH, 200 - DCP_PATCH)   # away from the erosion edge
        return haze.extract(img.astype(np.uint8), inner, {})["trans_mean"]
    means = [veil(t) for t in (0.9, 0.6, 0.3)]
    assert means[0] > means[1] > means[2]
    assert means[2] == pytest.approx(0.33, abs=0.05)   # close to the true 0.3 (omega leaves 5 % haze)


def test_map_is_computed_once_per_image(monkeypatch):
    calls = []
    real = haze.transmission_map
    monkeypatch.setattr(haze, "transmission_map", lambda img: calls.append(1) or real(img))
    cache = {}
    haze.extract(halves(), (10, 10, 60, 60), cache)
    haze.extract(halves(), (240, 10, 300, 60), cache)
    assert len(calls) == 1


def test_black_frame_and_full_image_box():
    f = haze.extract(np.zeros((60, 80, 3), np.uint8), (0, 0, 80, 60), {})
    assert f["trans_mean"] == pytest.approx(1.0) and np.isnan(f["trans_diff_ring"])


def test_debug_image_puts_the_map_beside_the_image():
    img = halves()
    out = haze.debug_image(img, [(240, 50, 340, 150)])
    assert out.shape == (200, 800, 3) and out.dtype == np.uint8
    assert (out[50, 260] == (0, 255, 0)).all() and (out[50, 660] == (0, 255, 0)).all()
