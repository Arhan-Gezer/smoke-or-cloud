"""Numbers and figure about the data for the report (issue #15).

    python scripts/data_stats.py

  metrics/split_table.csv          images, smoke images and towers per split (needs only the manifest)
  figures/data_overview.png        the splits, the size of the smoke boxes and where they stand

The box panels need the Pyro-SDIS label files under DATA_DIR. The splits are never changed here.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from boxes import load_gt_boxes  # noqa: E402
from config import DATA_DIR, MANIFEST_PATH, METRICS_DIR  # noqa: E402
from plots import DIP_COLOUR, INK, INK_2, LEGEND, YOLO_COLOUR, _figure, _save  # noqa: E402

SMALL = 0.0005      # share of the image; the same limit as in the coverage of yolo_detector.py
ORDER = (("yolo_train", "pyro_sdis"), ("yolo_val", "pyro_sdis"), ("lgbm_train", "pyro_sdis"), ("test", "pyro_sdis"),
         ("test", "figlib"))
NAMES = {("yolo_train", "pyro_sdis"): "YOLO training", ("yolo_val", "pyro_sdis"): "YOLO validation",
         ("lgbm_train", "pyro_sdis"): "Verifier training", ("test", "pyro_sdis"): "Test, Pyro-SDIS",
         ("test", "figlib"): "Test, FIgLib"}


def split_table(manifest):
    g = manifest.groupby(["split", "source"])
    t = pd.DataFrame({"images": g.size(), "smoke": g["has_smoke"].sum().astype(int), "groups": g["group"].nunique()})
    t["smoke_free"] = t["images"] - t["smoke"]
    return t.loc[[k for k in ORDER if k in t.index], ["images", "smoke", "smoke_free", "groups"]]


def smoke_boxes(manifest, data_dir=DATA_DIR):
    """Area (share of the image) and vertical centre (0 top, 1 bottom) of every labelled box."""
    rows = []
    for r in manifest[manifest["has_boxes"].astype(bool)].itertuples():
        for x1, y1, x2, y2 in load_gt_boxes(Path(data_dir) / r.label_rel_path, 1, 1):
            rows.append({"split": r.split, "area": (x2 - x1) * (y2 - y1), "centre_y": (y1 + y2) / 2})
    return pd.DataFrame(rows, columns=["split", "area", "centre_y"])


def plot_overview(table, boxes):
    fig, axes = _figure(7.6, 5.6, 3)
    a, b, c = axes
    grid = fig.add_gridspec(2, 2, height_ratios=(1, 1.35))
    for ax, place in ((a, grid[0, :]), (b, grid[1, 0]), (c, grid[1, 1])):
        ax.set_subplotspec(place)
    y = np.arange(len(table))[::-1]
    a.barh(y, table["smoke"], color=DIP_COLOUR, height=0.62, label="smoke")
    a.barh(y, table["smoke_free"], left=table["smoke"], color=YOLO_COLOUR, height=0.62, label="smoke-free", edgecolor="#ffffff", linewidth=1)
    for yy, n in zip(y, table["images"]):
        a.text(n + 40, yy, f"{n:,}", va="center", fontsize=9, color=INK)
    a.set(yticks=y, yticklabels=[NAMES[k] for k in table.index], xlim=(0, table["images"].max() * 1.32))
    a.set_title("Images per split", loc="left", fontsize=11, color=INK)
    a.legend(**LEGEND, loc="lower right", ncols=1)
    a.grid(False, axis="y")

    percent = 100 * boxes["area"].clip(lower=1e-6)
    b.hist(percent, bins=np.logspace(-3, 2, 41), color=DIP_COLOUR, edgecolor="#ffffff", linewidth=0.5)
    b.set_xscale("log")
    b.axvline(100 * SMALL, color=INK, linewidth=1.2)
    b.text(100 * SMALL * 0.85, 0.97, f"{100 * (boxes['area'] < SMALL).mean():.0f}% are small\n(under 0.05%)", ha="right", va="top", fontsize=9,
           color=INK, transform=b.get_xaxis_transform())
    b.set(xlabel="Box area, % of the image", ylabel="Smoke boxes", xticks=[0.001, 0.01, 0.1, 1, 10, 100], xticklabels=["0.001", "0.01", "0.1", "1", "10", "100"])
    b.minorticks_off()
    b.set_title("Size of the smoke", loc="left", fontsize=11, color=INK)

    c.hist(boxes["centre_y"], bins=np.linspace(0, 1, 41), color=DIP_COLOUR, edgecolor="#ffffff", linewidth=0.5, orientation="horizontal")
    c.set(ylim=(1, 0), yticks=[0, 0.25, 0.5, 0.75, 1], yticklabels=["top", "", "middle", "", "bottom"], xlabel="Smoke boxes")
    c.set_title("Height of the box centre in the image", loc="left", fontsize=11, color=INK)
    for ax in axes:
        ax.xaxis.label.set_color(INK_2)
        ax.yaxis.label.set_color(INK_2)
    fig.tight_layout(w_pad=2, h_pad=1.5)
    return _save(fig, "data_overview.png")


def main():
    manifest = pd.read_csv(MANIFEST_PATH)
    table = split_table(manifest)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(METRICS_DIR / "split_table.csv")
    print(table.to_string())
    boxes = smoke_boxes(manifest)
    if boxes.empty:
        print(f"no label files under {DATA_DIR}: the figure needs them (KURULUM.md 2.5)")
        return
    middle = boxes["centre_y"].between(0.25, 0.75).mean()
    print(f"\nboxes {len(boxes)} | under 0.05% of the image {(boxes['area'] < SMALL).sum()} ({100 * (boxes['area'] < SMALL).mean():.1f}%)"
          f" | median area {100 * boxes['area'].median():.3f}% | centre in the middle half of the height {100 * middle:.1f}%")
    print("small per split: " + ", ".join(f"{k} {100 * (v['area'] < SMALL).mean():.1f}%" for k, v in boxes.groupby("split")))
    plot_overview(table, boxes)


if __name__ == "__main__":
    main()
