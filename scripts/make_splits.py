"""Build splits/manifest.csv: which image goes to which split.

Rules
  * Pyro-SDIS is split by tower. Pyronear camera names end with the viewing direction
    in degrees ("brison-20", "brison-110" are two cameras on the same tower). Some towers
    also carry a unit number before it ("nemours-01-100", "salaunes-2-90"), and one tower
    appears under two partners ("force-06/courmettes" and "sdis-07/courmettes" have the same
    four cameras). So the tower key is the camera name with every trailing number removed,
    without the partner, and every camera of a tower goes to the same one of
    yolo_train / lgbm_train / test. Views of one tower share the background and weather and
    can see the same smoke plume; splitting them would leak it into the test set.
  * yolo_val is carved out of the yolo_train towers by (tower, day), for early stopping.
  * FIgLib has no boxes, so it never enters YOLO training, and all of it goes to test.
    In lgbm_train it could only add smoke-free frames (frames after ignition cannot be
    labelled), and its frames are easy to tell apart (timestamp, logos, fisheye corners),
    so the verifier could learn "looks like FIgLib -> false alarm". Kept out of training,
    FIgLib is a clean test on cameras from another country (DESIGN.md K15).

The manifest is small and committed to git; everyone trains and tests on the same split.
Run it once after the downloads finish:  python scripts/make_splits.py
"""
import argparse
import hashlib
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import (DATA_DIR, FIGLIB_DIR, MANIFEST_PATH, PYRO_DIR, RANDOM_SEED,  # noqa: E402
                    SPLIT_RATIOS, YOLO_VAL_FRACTION)

COLUMNS = ["image_name", "rel_path", "label_rel_path", "source", "group",
           "has_boxes", "has_smoke", "split"]


def assign_groups(sizes, ratios, seed=RANDOM_SEED):
    """Greedy, deterministic group -> split assignment that tracks the target image shares.

    sizes: {group: image_count}; ratios: {split: share}. Largest groups first, each to the
    split that is furthest below its target.
    """
    total = sum(sizes.values())
    targets = {s: r * total for s, r in ratios.items()}
    filled = {s: 0 for s in ratios}
    # hashlib, not hash(): Python's str hash changes between runs
    order = sorted(sizes, key=lambda g: (-sizes[g], hashlib.md5(f"{seed}:{g}".encode()).hexdigest()))
    out = {}
    for g in order:
        split = max(ratios, key=lambda s: (targets[s] - filled[s], s))
        out[g] = split
        filled[split] += sizes[g]
    return out


def camera_site(camera):
    """Tower key of a camera: drop every trailing number (unit number and viewing direction).

    'brison-110' -> 'brison', 'nemours-01-100' -> 'nemours', 'salaunes-2-90' -> 'salaunes'.
    """
    return camera.astype(str).str.replace(r"(-\d+)+$", "", regex=True)


def pyro_manifest(meta, ratios=SPLIT_RATIOS, val_fraction=YOLO_VAL_FRACTION, root="raw/pyro_sdis"):
    df = pd.DataFrame({
        "image_name": meta["image_name"],
        "rel_path": root + "/" + meta["rel_image"],
        "label_rel_path": [f"{root}/{p}" if isinstance(p, str) and p else "" for p in meta["rel_label"]],
        "source": "pyro_sdis",
        # no partner prefix: the same tower can be listed under two partners
        "group": camera_site(meta["camera"]),
        "has_boxes": meta["n_boxes"] > 0,
        "has_smoke": meta["n_boxes"] > 0,
    })
    df["split"] = df["group"].map(assign_groups(df["group"].value_counts().to_dict(), ratios))

    day = meta["date"].astype(str).str[:10]
    yolo = df["split"] == "yolo_train"
    sub = df.loc[yolo, "group"] + "@" + day[yolo]
    val_of = assign_groups(sub.value_counts().to_dict(),
                           {"yolo_val": val_fraction, "yolo_train": 1 - val_fraction})
    df.loc[yolo, "split"] = sub.map(val_of)
    return df[COLUMNS]


def figlib_manifest(meta, lgbm_fraction=0.0, root="raw/figlib"):
    df = pd.DataFrame({
        "image_name": meta["image_name"],
        "rel_path": root + "/" + meta["rel_image"],
        "label_rel_path": "",
        "source": "figlib",
        "group": "figlib/" + meta["site"].astype(str),
        "has_boxes": False,
        "has_smoke": meta["has_smoke"].astype(int) > 0,
    })
    ratios = {"lgbm_train": lgbm_fraction, "test": 1 - lgbm_fraction}
    ratios = {k: v for k, v in ratios.items() if v > 0}
    df["split"] = df["group"].map(assign_groups(df["group"].value_counts().to_dict(), ratios))
    return df[COLUMNS]


def check_no_leak(manifest):
    """A group may only appear in one of yolo_* / lgbm_train / test."""
    side = manifest["split"].replace({"yolo_val": "yolo_train"})
    per_group = side.groupby(manifest["group"]).nunique()
    leaking = per_group[per_group > 1]
    if len(leaking):
        raise AssertionError(f"groups in more than one split: {list(leaking.index)[:5]}")


def summary(manifest):
    return (manifest.groupby(["split", "source"])
            .agg(images=("image_name", "size"), with_smoke=("has_smoke", "sum"),
                 groups=("group", "nunique"))
            .reset_index())


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--figlib-lgbm-fraction", type=float, default=0.0,
                        help="share of FIgLib sites used to train the verifier (rest goes to test); "
                             "0 = all of FIgLib is test data")
    args = parser.parse_args()

    pyro_meta = pd.read_csv(PYRO_DIR / "metadata.csv", keep_default_na=False)
    cameras = pyro_meta["camera"].nunique()
    towers = camera_site(pyro_meta["camera"]).nunique()
    print(f"Pyro-SDIS: {cameras} cameras on {towers} towers (splits are made by tower)")
    parts = [pyro_manifest(pyro_meta)]
    figlib_meta = FIGLIB_DIR / "metadata.csv"
    if figlib_meta.exists():
        parts.append(figlib_manifest(pd.read_csv(figlib_meta), args.figlib_lgbm_fraction))
    else:
        print(f"No FIgLib metadata at {figlib_meta}; manifest has Pyro-SDIS only.")

    manifest = pd.concat(parts, ignore_index=True)
    check_no_leak(manifest)
    missing = [p for p in manifest["rel_path"].head(50) if not (DATA_DIR / p).exists()]
    if missing:
        print(f"Warning: some image paths do not exist under {DATA_DIR}, e.g. {missing[0]}")
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(MANIFEST_PATH, index=False)
    print(summary(manifest).to_string(index=False))
    print(f"-> {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
