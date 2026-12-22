import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import horizon_check  # noqa: E402
from test_horizon import flat_horizon_scene  # noqa: E402

MANIFEST = Path(__file__).resolve().parents[1] / "splits" / "manifest.csv"


def test_annotated_points_are_valid_and_design_frames_are_not_test_frames():
    points = pd.read_csv(horizon_check.POINTS_CSV)
    ys = points[list(horizon_check.COLUMNS)]
    assert len(points) == 27 and points["rel_path"].is_unique
    assert ((ys >= 0) & (ys <= 1) | ys.isna()).all().all() and ys.notna().any(axis=1).all()
    split = pd.read_csv(MANIFEST).set_index("rel_path")["split"]
    design = points[points["role"] == "design"]["rel_path"]
    assert len(design) == 9 and (split.reindex(design) != "test").all() and split.reindex(design).notna().all()


def test_check_measures_the_distance_to_the_annotation(tmp_path):
    cv2.imwrite(str(tmp_path / "a.png"), flat_horizon_scene(h=600, w=800, horizon_y=300))
    cv2.imwrite(str(tmp_path / "night.png"), np.full((600, 800, 3), 10, np.uint8))
    points = pd.DataFrame({"rel_path": ["a.png", "night.png", "missing.png"], "role": ["design", "check", "check"],
                           "y_left": [0.5, 0.5, 0.5], "y_middle": [0.6, 0.5, 0.5], "y_right": [np.nan, 0.5, 0.5]})
    result = horizon_check.check(points, tmp_path)
    assert len(result) == 2 and abs(result["error"][0] - 0.05) < 0.01 and np.isnan(result["error"][1])
    table = horizon_check.summary(result)
    assert table.loc["all", "frames"] == 2 and table.loc["all", "found"] == 1
