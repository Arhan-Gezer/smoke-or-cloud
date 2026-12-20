import types

import cv2
import numpy as np
import pandas as pd
import pytest

import dip_features
import feature_check
from dip_features import (BASE_FEATURE_NAMES, FEATURE_GROUPS, FEATURE_NAMES, extract_roi_dip_features,
                          load_extra_modules, ring_mean)
from features.common import cached, ring_window


def fake_module(name="fake", group="fake", names=("fake_a", "fake_b"), calls=None):
    """Stand-in for src/features/<name>.py: one whole-image map, two features."""
    calls = [] if calls is None else calls

    def whole_image_map(img):
        calls.append(1)
        return float(img.mean())

    def extract(img_bgr, box, cache):
        level = cached(cache, f"{name}_map", lambda: whole_image_map(img_bgr))
        return {names[1]: np.nan, names[0]: level + box[0]}   # wrong order on purpose

    def debug_image(img_bgr, boxes):
        out = img_bgr.copy()
        for x1, y1, x2, y2 in boxes:
            cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 3)
        return out

    return types.SimpleNamespace(__name__=f"features.{name}", GROUP=group, NAMES=list(names),
                                 extract=extract, debug_image=debug_image, calls=calls)


def test_groups_cover_every_feature_exactly_once():
    grouped = [name for names in FEATURE_GROUPS.values() for name in names]
    assert sorted(grouped) == sorted(FEATURE_NAMES)
    assert len(grouped) == len(set(grouped))


def test_base_groups_are_the_28_existing_features():
    assert len(BASE_FEATURE_NAMES) == 28
    assert FEATURE_NAMES[:28] == BASE_FEATURE_NAMES
    sizes = {"color": 11, "haze": 2, "edges": 5, "texture": 6, "geometry": 3, "context": 1}
    for group, size in sizes.items():
        assert len([n for n in FEATURE_GROUPS[group] if n in BASE_FEATURE_NAMES]) == size


def test_ring_window_excludes_the_box():
    ys, xs, ring = ring_window((400, 400), (150, 150, 250, 250))
    assert (ys, xs) == (slice(130, 270), slice(130, 270))      # 20 % of 100 px on every side
    assert ring.shape == (140, 140)
    assert not ring[20:120, 20:120].any()                      # inside the box
    assert ring.sum() == 140 * 140 - 100 * 100


def test_ring_window_is_clipped_at_the_image_border():
    ys, xs, ring = ring_window((100, 200), (0, 0, 50, 40))
    assert (ys.start, xs.start) == (0, 0)
    assert ring.shape == (48, 60)                              # pad 8 down, 10 right, none up/left
    assert not ring[:40, :50].any() and ring[40:, :].all() and ring[:, 50:].all()


def test_ring_window_uses_at_least_four_pixels():
    ys, xs, ring = ring_window((100, 100), (50, 50, 56, 56))   # 20 % of 6 px would be 1 px
    assert (ys, xs) == (slice(46, 60), slice(46, 60))


def test_ring_window_is_empty_when_box_covers_the_image():
    _, _, ring = ring_window((50, 50), (0, 0, 50, 50))
    assert not ring.any()


def test_ring_window_matches_ring_mean():
    rng = np.random.default_rng(1)
    gray = rng.integers(0, 256, (120, 160), dtype=np.uint8)
    box = (30, 20, 90, 70)
    ys, xs, ring = ring_window(gray.shape, box)
    expected = ring_mean(gray, *box, pad_x=max(4, int(0.2 * 60)), pad_y=max(4, int(0.2 * 50)))
    assert abs(float(gray[ys, xs][ring].mean()) - expected) < 1e-9


def test_cached_computes_once():
    cache, calls = {}, []
    for _ in range(3):
        assert cached(cache, "k", lambda: calls.append(1) or 7) == 7
    assert len(calls) == 1


def test_extract_accepts_a_cache():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (120, 160, 3), dtype=np.uint8)
    feats = extract_roi_dip_features(img, [10, 10, 80, 60], cache={})
    assert list(feats) == FEATURE_NAMES


def test_extra_module_features_are_appended_and_share_the_cache(monkeypatch):
    mod = fake_module()
    monkeypatch.setattr(dip_features, "EXTRA_MODULES", [mod])
    img = np.full((100, 100, 3), 50, np.uint8)
    cache = {}
    first = extract_roi_dip_features(img, [10.4, 10, 60, 60], cache)
    second = extract_roi_dip_features(img, [20, 10, 60, 60], cache)
    assert list(first) == BASE_FEATURE_NAMES + ["fake_a", "fake_b"]     # NAMES order, not dict order
    assert first["fake_a"] == 60.0 and second["fake_a"] == 70.0         # box arrives as clipped ints
    assert np.isnan(first["fake_b"])                                    # undefined value stays NaN
    assert len(mod.calls) == 1                                          # whole-image map computed once


def test_extra_module_without_cache_still_works(monkeypatch):
    mod = fake_module()
    monkeypatch.setattr(dip_features, "EXTRA_MODULES", [mod])
    img = np.full((100, 100, 3), 50, np.uint8)
    assert extract_roi_dip_features(img, [10, 10, 60, 60])["fake_a"] == 60.0


def test_extra_module_must_return_exactly_its_names(monkeypatch):
    mod = fake_module()
    mod.extract = lambda img, box, cache: {"fake_a": 1.0}
    monkeypatch.setattr(dip_features, "EXTRA_MODULES", [mod])
    with pytest.raises(ValueError, match="expected exactly"):
        extract_roi_dip_features(np.zeros((50, 50, 3), np.uint8), [5, 5, 30, 30])


def test_missing_module_files_are_skipped(tmp_path):
    assert load_extra_modules(("sky", "horizon"), package_dir=tmp_path) == []


def write_module(tmp_path, monkeypatch, name, body):
    import features
    (tmp_path / f"{name}.py").write_text(body)
    monkeypatch.setattr(features, "__path__", list(features.__path__) + [str(tmp_path)])
    monkeypatch.delitem(__import__("sys").modules, f"features.{name}", raising=False)


def test_module_file_is_loaded_when_present(tmp_path, monkeypatch):
    write_module(tmp_path, monkeypatch, "tmp_group_ok", (
        "GROUP = 'tmp'\nNAMES = ['tmp_one']\n"
        "def extract(img_bgr, box, cache):\n    return {'tmp_one': 1.0}\n"))
    mods = load_extra_modules(("tmp_group_ok", "not_there"), package_dir=tmp_path)
    assert [m.GROUP for m in mods] == ["tmp"] and mods[0].NAMES == ["tmp_one"]


def test_module_with_a_taken_feature_name_is_rejected(tmp_path, monkeypatch):
    write_module(tmp_path, monkeypatch, "tmp_group_clash", (
        "GROUP = 'tmp'\nNAMES = ['rel_area']\n"
        "def extract(img_bgr, box, cache):\n    return {'rel_area': 1.0}\n"))
    with pytest.raises(ValueError, match="unique"):
        load_extra_modules(("tmp_group_clash",), package_dir=tmp_path)


def test_module_without_contract_is_rejected(tmp_path, monkeypatch):
    write_module(tmp_path, monkeypatch, "tmp_group_bare", "GROUP = 'tmp'\n")
    with pytest.raises(AttributeError, match="NAMES"):
        load_extra_modules(("tmp_group_bare",), package_dir=tmp_path)


def test_feature_table_opens_one_cache_per_image(tmp_path, monkeypatch):
    mod = fake_module()
    monkeypatch.setattr(dip_features, "EXTRA_MODULES", [mod])
    for name in ("DATA_DIR", "CANDIDATES_DIR", "FEATURES_DIR"):
        monkeypatch.setattr(dip_features, name, tmp_path)
    for name, level in (("a.jpg", 60), ("b.jpg", 180)):
        cv2.imwrite(str(tmp_path / name), np.full((80, 120, 3), level, np.uint8))
    box = {"x1": 10.0, "y1": 10.0, "x2": 70.0, "y2": 50.0}
    pd.DataFrame([{"rel_path": "a.jpg", **box}, {"rel_path": "a.jpg", **box, "x1": 20.0},
                  {"rel_path": "b.jpg", **box}]).to_csv(tmp_path / "demo_candidates.csv", index=False)
    table = dip_features.build_feature_table("demo")
    assert len(table) == 3 and len(mod.calls) == 2              # two images, two maps
    assert table["fake_a"].round().tolist() == [70.0, 80.0, 190.0]   # each row used its own image


def demo_manifest(n_smoke=30, n_free=30):
    rows = [{"image_name": f"s{i:02d}.jpg", "has_smoke": True, "has_boxes": True} for i in range(n_smoke)]
    rows += [{"image_name": f"f{i:02d}.jpg", "has_smoke": False, "has_boxes": False} for i in range(n_free)]
    df = pd.DataFrame(rows)
    df["rel_path"] = df["image_name"]
    df["label_rel_path"] = df["image_name"].str.replace(".jpg", ".txt")
    return df


def test_check_sample_is_fixed_and_mixed():
    images = demo_manifest()
    first = feature_check.select_images(images, n=20)
    again = feature_check.select_images(images.sample(frac=1.0, random_state=3), n=20)
    assert first["image_name"].tolist() == again["image_name"].tolist()   # same images, any row order
    assert int(first["has_smoke"].sum()) == 12 and len(first) == 20


def test_check_sample_copes_with_few_smoke_free_images():
    picked = feature_check.select_images(demo_manifest(n_free=3), n=20)
    assert int(picked["has_smoke"].sum()) == 12 and len(picked) == 15


def test_check_images_are_written_with_ground_truth_boxes(tmp_path):
    images = demo_manifest(2, 2)
    data, out = tmp_path / "data", tmp_path / "figures" / "check_fake"
    data.mkdir()
    for name in images["image_name"]:
        if name != "f01.jpg":                                   # one image is missing on purpose
            cv2.imwrite(str(data / name), np.full((100, 200, 3), 90, np.uint8))
    (data / "s00.txt").write_text("0 0.5 0.5 0.5 0.5\n")
    written, unreadable = feature_check.write_check_images(fake_module(), images, out, data_dir=data)
    assert (written, unreadable) == (3, 1)
    assert sorted(p.name for p in out.iterdir()) == ["01_s00.jpg", "02_s01.jpg", "03_f00.jpg"]
    drawn = cv2.imread(str(out / "01_s00.jpg"))
    assert drawn[25, 100, 1] > 200 and drawn[50, 100, 1] < 120     # green box edge, plain inside


def test_check_needs_debug_image(tmp_path):
    mod = fake_module()
    del mod.debug_image
    with pytest.raises(AttributeError, match="debug_image"):
        feature_check.write_check_images(mod, demo_manifest(1, 1), tmp_path)
