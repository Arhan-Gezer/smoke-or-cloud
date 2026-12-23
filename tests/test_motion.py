"""Pixel change between frames, on made-up scenes: new smoke counts, light, wind and a still roof do not."""
import cv2
import numpy as np
import pytest

import motion

BOX = (600, 340, 660, 380)
RULE = 1.2


def scene(shift=(0, 0), light=1.0, smoke=False, seed=0):
    rng = np.random.default_rng(seed)
    base = cv2.resize(rng.integers(60, 160, (200, 340, 3), dtype=np.uint8), (1360, 800), interpolation=cv2.INTER_CUBIC)
    x, y = 40 + shift[0], 40 + shift[1]
    img = base[y:y + 720, x:x + 1280].astype(np.float32)
    if smoke:
        veil = np.zeros((720, 1280), np.float32)
        cv2.ellipse(veil, (630 - shift[0], 360 - shift[1]), (26, 16), 0, 0, 360, 1.0, -1)
        veil = 0.7 * cv2.GaussianBlur(veil, (0, 0), 4)[..., None]
        img = img * (1 - veil) + 225 * veil
    noise = np.random.default_rng(seed + 99).normal(0, 1.5, img.shape)
    return np.clip(img * light + noise, 0, 255).astype(np.uint8)


def test_new_smoke_is_a_change_and_a_still_scene_is_not():
    olds = [scene(), scene()]
    assert motion.pixel_change(scene(smoke=True), olds, BOX) > 2 * RULE
    assert motion.pixel_change(scene(), olds, BOX) < RULE


def test_smoke_that_was_already_there_is_not_new():
    assert motion.pixel_change(scene(smoke=True), [scene(smoke=True)] * 2, BOX) < RULE


def test_light_change_over_the_whole_view_does_not_count():
    assert motion.pixel_change(scene(light=0.7), [scene(), scene()], BOX) < RULE


def test_small_camera_shift_is_corrected():
    now, old = scene(), scene(shift=(6, 4))
    dx, dy = motion.shift_between(motion.registration_gray(now), motion.registration_gray(old), now.shape)
    assert (dx, dy) == pytest.approx((-6, -4), abs=0.7)
    assert motion.pixel_change(now, [old], BOX) < RULE
    assert motion.pixel_change(scene(smoke=True), [old], BOX) > RULE


def test_impossible_shift_is_ignored():
    a, b = scene(seed=1), scene(seed=2)
    dx, dy = motion.shift_between(motion.registration_gray(a), motion.registration_gray(b), a.shape)
    assert max(abs(dx), abs(dy)) <= motion.MAX_SHIFT


def test_box_at_the_image_border():
    assert np.isfinite(motion.pixel_change(scene(), [scene()], (0, 0, 40, 30)))
    assert np.isfinite(motion.pixel_change(scene(), [scene()], (1240, 700, 1280, 720)))


def test_without_an_earlier_frame_there_is_no_answer():
    assert np.isnan(motion.pixel_change(scene(), [], BOX))
    assert np.isnan(motion.pixel_change(scene(), [np.zeros((480, 640, 3), np.uint8), None], BOX))
