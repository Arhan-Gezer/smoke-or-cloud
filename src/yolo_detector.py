"""Stage 1: train YOLO on smoke and collect low-confidence candidate boxes.

Images and their split come from splits/manifest.csv (see scripts/make_splits.py).
Paths in the manifest are relative to SOC_DATA_DIR.
"""
import argparse
import json
import shutil

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from boxes import compute_iou, load_gt_boxes
from config import (CANDIDATES_DIR, DATA_DIR, IOU_MATCH_THRESHOLD, MANIFEST_PATH, MODELS_DIR,
                    OUTPUT_DIR, RANDOM_SEED, YOLO_CONF_THRESHOLD, YOLO_IMG_SIZE,
                    YOLO_INCLUDE_NEGATIVES, YOLO_IOU_NMS, YOLO_MODEL_WEIGHTS)

YOLO_WORK_DIR = OUTPUT_DIR / "yolo"
BEST_WEIGHTS = MODELS_DIR / "yolo_best.pt"


def load_manifest(split=None):
    df = pd.read_csv(MANIFEST_PATH, keep_default_na=False)
    for col in ("has_boxes", "has_smoke"):
        df[col] = df[col].astype(str).str.lower().isin(["1", "true"])
    return df if split is None else df[df["split"] == split].reset_index(drop=True)


def write_yolo_dataset():
    """Ultralytics data.yaml pointing at text files of absolute image paths (no copying)."""
    YOLO_WORK_DIR.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest()
    for split in ("yolo_train", "yolo_val"):
        part = manifest[manifest["split"] == split]
        if not YOLO_INCLUDE_NEGATIVES:
            part = part[part["has_smoke"] & part["has_boxes"]]
        paths = [str((DATA_DIR / p).resolve()) for p in part["rel_path"]]
        (YOLO_WORK_DIR / f"{split}.txt").write_text("\n".join(paths) + "\n")
        print(f"{split}: {len(paths)} images")
    yaml_path = YOLO_WORK_DIR / "data.yaml"
    yaml_path.write_text(
        f"train: {YOLO_WORK_DIR / 'yolo_train.txt'}\n"
        f"val: {YOLO_WORK_DIR / 'yolo_val.txt'}\n"
        "nc: 1\n"
        "names: ['smoke']\n"
    )
    return yaml_path


def train_yolo(epochs=25, batch=32, patience=7):
    from ultralytics import YOLO

    yaml_path = write_yolo_dataset()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model = YOLO(YOLO_MODEL_WEIGHTS)
    model.train(data=str(yaml_path), epochs=epochs, imgsz=YOLO_IMG_SIZE, batch=batch,
                seed=RANDOM_SEED, project=str(YOLO_WORK_DIR / "runs"), name="smoke",
                exist_ok=True, patience=patience, workers=2, verbose=True)
    best = YOLO_WORK_DIR / "runs" / "smoke" / "weights" / "best.pt"
    shutil.copy2(best, BEST_WEIGHTS)
    print(f"Best weights -> {BEST_WEIGHTS}")
    return BEST_WEIGHTS


def candidate_target(max_iou, has_boxes, has_smoke):
    """1 = true smoke, 0 = false alarm, NaN = smoke scene without boxes (cannot be labelled)."""
    if has_boxes:
        return 1.0 if max_iou >= IOU_MATCH_THRESHOLD else 0.0
    if not has_smoke:
        return 0.0
    return np.nan


def generate_candidates(split):
    """Run YOLO at a low threshold and label every proposed box against the ground truth."""
    from ultralytics import YOLO

    model = YOLO(str(BEST_WEIGHTS))
    images = load_manifest(split)
    records, total_gt = [], 0
    for row in tqdm(images.itertuples(index=False), total=len(images), desc=f"Candidates ({split})"):
        img = cv2.imread(str(DATA_DIR / row.rel_path))
        if img is None:
            continue
        img_h, img_w = img.shape[:2]
        gt = load_gt_boxes(DATA_DIR / row.label_rel_path, img_w, img_h) if row.has_boxes else []
        total_gt += len(gt)
        pred = model.predict(source=img, conf=YOLO_CONF_THRESHOLD, iou=YOLO_IOU_NMS,
                             imgsz=YOLO_IMG_SIZE, verbose=False)[0]
        if pred.boxes is None or len(pred.boxes) == 0:
            continue
        for box, conf in zip(pred.boxes.xyxy.cpu().numpy(), pred.boxes.conf.cpu().numpy()):
            box = box.tolist()
            max_iou = max((compute_iou(box, g) for g in gt), default=0.0)
            records.append({
                "image_name": row.image_name, "rel_path": row.rel_path,
                "label_rel_path": row.label_rel_path, "source": row.source, "group": row.group,
                "has_boxes": row.has_boxes, "has_smoke": row.has_smoke,
                "img_w": img_w, "img_h": img_h,
                "x1": box[0], "y1": box[1], "x2": box[2], "y2": box[3],
                "yolo_conf": float(conf), "max_gt_iou": float(max_iou),
                "target": candidate_target(max_iou, row.has_boxes, row.has_smoke),
            })

    CANDIDATES_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(records)
    df.to_csv(CANDIDATES_DIR / f"{split}_candidates.csv", index=False)
    meta = {"images": int(len(images)), "gt_boxes": int(total_gt)}
    (CANDIDATES_DIR / f"{split}_meta.json").write_text(json.dumps(meta, indent=2))
    labelled = df["target"].dropna() if not df.empty else pd.Series(dtype=float)
    print(f"[{split}] {len(df)} candidates | true smoke {int((labelled == 1).sum())} | "
          f"false alarm {int((labelled == 0).sum())} | unlabelled {int(df['target'].isna().sum()) if not df.empty else 0}")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train", action="store_true", help="train YOLO before extracting candidates")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--splits", nargs="+", default=["lgbm_train", "test"])
    args = parser.parse_args()
    if args.train:
        train_yolo(epochs=args.epochs, batch=args.batch)
    for name in args.splits:
        generate_candidates(name)
