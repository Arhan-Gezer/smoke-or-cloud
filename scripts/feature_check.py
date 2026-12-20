"""Visual check of one feature module on real images (needs the data, so run it on Colab).

    python scripts/feature_check.py --module sky --n 20

Picks the same images on every run (RANDOM_SEED): 60 % with smoke and 40 % smoke-free,
from lgbm_train. For each one it calls the module's debug_image(img_bgr, boxes), where
boxes are the ground-truth smoke boxes of the image (empty list if there are none), and
writes the result to <outputs>/figures/check_<module>/NN_<image name>.jpg.

Look at the pictures before trusting a feature: a sky mask that swallows the smoke or a
horizon in the middle of the sky does not show up in a unit test.
"""
import argparse
import importlib
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from boxes import load_gt_boxes  # noqa: E402
from config import DATA_DIR, FIGURES_DIR, RANDOM_SEED  # noqa: E402
from yolo_detector import load_manifest  # noqa: E402

SMOKE_SHARE = 0.6  # 12 of the default 20 images contain smoke


def select_images(images, n=20, seed=RANDOM_SEED):
    """Fixed sample of n rows: SMOKE_SHARE with smoke, the rest smoke-free."""
    images = images.sort_values("image_name")
    smoke, free = images[images["has_smoke"]], images[~images["has_smoke"]]
    n_smoke = min(len(smoke), int(round(SMOKE_SHARE * n)))
    n_free = min(len(free), n - n_smoke)
    picked = [smoke.sample(n=n_smoke, random_state=seed), free.sample(n=n_free, random_state=seed)]
    return pd.concat(picked).reset_index(drop=True)


def write_check_images(mod, images, out_dir, data_dir=DATA_DIR):
    """Call mod.debug_image on every row and save the pictures. Returns (written, unreadable)."""
    if not hasattr(mod, "debug_image"):
        raise AttributeError(f"{mod.__name__} must define debug_image(img_bgr, boxes)")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = unreadable = 0
    for i, row in enumerate(images.itertuples(index=False), start=1):
        img = cv2.imread(str(Path(data_dir) / row.rel_path))
        if img is None:
            unreadable += 1
            continue
        img_h, img_w = img.shape[:2]
        boxes = load_gt_boxes(Path(data_dir) / row.label_rel_path, img_w, img_h) if row.has_boxes else []
        picture = mod.debug_image(img, boxes)
        if not isinstance(picture, np.ndarray) or picture.ndim != 3:
            raise TypeError(f"{mod.__name__}.debug_image must return a BGR image (H x W x 3 array)")
        out_path = out_dir / f"{i:02d}_{Path(row.image_name).stem}.jpg"
        if not cv2.imwrite(str(out_path), picture):
            raise OSError(f"could not write {out_path}")
        written += 1
    return written, unreadable


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--module", required=True, help="file name in src/features, e.g. sky")
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--split", default="lgbm_train")
    args = parser.parse_args()

    module = importlib.import_module(f"features.{args.module}")
    sample = select_images(load_manifest(args.split), n=args.n)
    target = FIGURES_DIR / f"check_{args.module}"
    done, missing = write_check_images(module, sample, target)
    print(f"[check {args.module}] {done} pictures -> {target}")
    if missing:
        print(f"[check {args.module}] WARNING: {missing} of {len(sample)} images could not be read "
              f"under {DATA_DIR}. Run the Settings and Data cells first.")
    if done == 0:
        sys.exit(1)
