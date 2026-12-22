"""Accuracy of the horizon line on hand-annotated frames (needs the data, so run it on Colab).

    python scripts/horizon_check.py

docs/horizon_points.csv holds 27 real frames with the true horizon read by eye at 1/6, 1/2
and 5/6 of the image width, as a fraction of the image height (0 = top; empty = not visible).
The error of a frame is the mean absolute difference at these points. `role` says whether the
frame was looked at while designing the method (design) or only used to check it (check);
the design frames are all outside the current test split.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from config import DATA_DIR  # noqa: E402
from features import horizon  # noqa: E402

POINTS_CSV = ROOT / "docs" / "horizon_points.csv"
COLUMNS = {"y_left": 1 / 6, "y_middle": 1 / 2, "y_right": 5 / 6}
HALF_WIDTH = 10  # the line is read as the median over 21 columns around each annotated column


def profile_error(profile, height, truth):
    """Mean absolute error at the annotated columns, as a fraction of the image height."""
    if profile is None:
        return np.nan
    errors = []
    for name, x in COLUMNS.items():
        if np.isnan(truth[name]):
            continue
        c = int(len(profile) * x)
        errors.append(abs(np.median(profile[max(0, c - HALF_WIDTH):c + HALF_WIDTH + 1]) / height - truth[name]))
    return float(np.mean(errors))


def check(points, data_dir=DATA_DIR):
    rows = []
    for p in points.to_dict("records"):
        img = cv2.imread(str(Path(data_dir) / p["rel_path"]))
        if img is None:
            print(f"unreadable: {p['rel_path']}")
            continue
        rows.append({"rel_path": p["rel_path"], "role": p["role"],
                     "error": profile_error(horizon.get_horizon(img, {}), img.shape[0], p)})
    return pd.DataFrame(rows, columns=["rel_path", "role", "error"])


def summary(result):
    def stats(g):
        return pd.Series({"frames": len(g), "found": int(g["error"].notna().sum()), "mean_error": g["error"].mean(),
                          "median_error": g["error"].median(), "error_below_0.03": int((g["error"] < 0.03).sum())})
    parts = {role: stats(g) for role, g in result.groupby("role")}
    return pd.DataFrame({**parts, "all": stats(result)}).T.round(3)


if __name__ == "__main__":
    result = check(pd.read_csv(POINTS_CSV))
    if result.empty:
        raise SystemExit("No image could be read. On Colab run the Data cell first.")
    print(result.round(3).to_string(index=False))
    print("\nError as a fraction of the image height:")
    print(summary(result).to_string())
