import pandas as pd
import pytest

from make_splits import assign_groups, camera_site, check_no_leak, figlib_manifest, pyro_manifest


def fake_pyro(n_cameras=20, seed=0):
    import numpy as np
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(n_cameras):
        for i in range(int(rng.integers(20, 200))):
            day = f"2024-0{1 + i % 3}-1{i % 5}"
            rows.append({"image_name": f"cam{c}_{i}.jpg", "partner": f"sdis-0{(c // 2) % 3}",
                         "camera": f"tower{c // 2}-{20 + 90 * (c % 2)}", "date": f"{day}T10-00-00",
                         "n_boxes": int(rng.random() < 0.8),
                         "rel_image": f"images/train/cam{c}_{i}.jpg",
                         "rel_label": f"labels/train/cam{c}_{i}.txt"})
    df = pd.DataFrame(rows)
    df.loc[df["n_boxes"] == 0, "rel_label"] = ""
    return df


def test_assign_groups_is_deterministic_and_close_to_ratios():
    sizes = {f"g{i}": 10 + 7 * i for i in range(30)}
    ratios = {"a": 0.4, "b": 0.4, "c": 0.2}
    first, second = assign_groups(sizes, ratios), assign_groups(sizes, ratios)
    assert first == second
    total = sum(sizes.values())
    for split, share in ratios.items():
        got = sum(n for g, n in sizes.items() if first[g] == split) / total
        assert abs(got - share) < 0.05


def test_pyro_split_has_no_camera_leak():
    m = pyro_manifest(fake_pyro())
    check_no_leak(m)
    assert set(m["split"]) == {"yolo_train", "yolo_val", "lgbm_train", "test"}
    assert (m.loc[~m["has_boxes"], "label_rel_path"] == "").all()


def test_leak_check_catches_shared_group():
    m = pd.DataFrame({"group": ["a", "a"], "split": ["test", "lgbm_train"]})
    with pytest.raises(AssertionError):
        check_no_leak(m)


def fake_figlib():
    return pd.DataFrame({
        "image_name": [f"s{i}/x.jpg" for i in range(40)],
        "site": [f"site{i % 8}" for i in range(40)],
        "has_smoke": [i % 2 for i in range(40)],
        "rel_image": [f"images/s{i}/x.jpg" for i in range(40)],
    })


def test_figlib_is_test_only_by_default():
    m = figlib_manifest(fake_figlib())
    assert set(m["split"]) == {"test"}
    assert not m["has_boxes"].any()


def test_figlib_can_still_be_shared_with_lgbm_train():
    m = figlib_manifest(fake_figlib(), lgbm_fraction=0.5)
    check_no_leak(m)
    assert set(m["split"]) == {"lgbm_train", "test"}


def test_camera_site_drops_viewing_direction():
    cams = pd.Series(["brison-20", "brison-110", "mont-agel-290", "lookout"])
    assert camera_site(cams).tolist() == ["brison", "brison", "mont-agel", "lookout"]


def test_camera_site_drops_unit_numbers_too():
    cams = pd.Series(["nemours-100", "nemours-01-100", "nemours-02-25", "salaunes-2-90", "peumo18"])
    assert camera_site(cams).tolist() == ["nemours", "nemours", "nemours", "salaunes", "peumo18"]


def test_tower_under_two_partners_and_unit_numbers_lands_in_one_split():
    meta = fake_pyro()
    rows = []
    for k, (partner, camera) in enumerate([("force-06", "courmettes-80"), ("sdis-07", "courmettes-160"),
                                           ("sdis-07", "courmettes-01-212")] * 60):
        rows.append({"image_name": f"courm{k}.jpg", "partner": partner, "camera": camera,
                     "date": f"2023-10-1{k % 5}T10-00-00", "n_boxes": 1,
                     "rel_image": f"images/train/courm{k}.jpg", "rel_label": f"labels/train/courm{k}.txt"})
    meta = pd.concat([meta, pd.DataFrame(rows)], ignore_index=True)
    m = pyro_manifest(meta)
    check_no_leak(m)
    tower = m[m["image_name"].str.startswith("courm")]
    assert set(tower["group"]) == {"courmettes"}
    assert tower["split"].replace({"yolo_val": "yolo_train"}).nunique() == 1


def test_both_directions_of_a_tower_land_in_the_same_split():
    meta = fake_pyro()
    m = pyro_manifest(meta)
    tower = meta["camera"].str.split("-").str[0]
    side = m["split"].replace({"yolo_val": "yolo_train"})
    assert side.groupby(tower.values).nunique().max() == 1
