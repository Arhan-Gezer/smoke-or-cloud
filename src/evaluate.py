"""Final evaluation on the test split.

Compared methods (all start from the same YOLO candidates):
  yolo_low     every candidate with conf >= 0.15 (Stage 1 alone)
  yolo_tuned   YOLO with its confidence threshold tuned on lgbm_train (the real baseline
               the verifier has to beat; the first notebook skipped this)
  verifier_*   LightGBM verifier(s) found in outputs/models

Reported per method:
  * detection metrics on labelled images (box images + smoke-free images):
    TP, FP, FN, precision, recall, F1. Boxes are matched one-to-one, greedily by score.
  * false-alarm rate: share of smoke-free images with at least one kept box, per source.
  * detection rate on smoke frames that have no boxes (FIgLib after ignition).
  * a threshold sweep per method (PR curve data) in metrics/pr_sweep.csv.
"""
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from boxes import compute_iou, load_gt_boxes
from config import CANDIDATES_DIR, DATA_DIR, FEATURES_DIR, IOU_MATCH_THRESHOLD, METRICS_DIR, MODELS_DIR
from yolo_detector import load_manifest


def detection_counts(kept, total_gt):
    """TP/FP/FN over labelled images. `kept` holds the boxes a method keeps, with a `score`."""
    tp = fp = 0
    for rel_path, group in kept.groupby("rel_path"):
        first = group.iloc[0]
        if bool(first["has_boxes"]):
            gt = load_gt_boxes(DATA_DIR / first["label_rel_path"], int(first["img_w"]), int(first["img_h"]))
        elif not bool(first["has_smoke"]):
            gt = []
        else:
            continue  # smoke frame without boxes: handled by the image-level detection rate
        matched = set()
        for _, row in group.sort_values("score", ascending=False).iterrows():
            box = [row["x1"], row["y1"], row["x2"], row["y2"]]
            best_iou, best_idx = 0.0, -1
            for idx, g in enumerate(gt):
                if idx in matched:
                    continue
                iou = compute_iou(box, g)
                if iou > best_iou:
                    best_iou, best_idx = iou, idx
            if best_idx >= 0 and best_iou >= IOU_MATCH_THRESHOLD:
                tp += 1
                matched.add(best_idx)
            else:
                fp += 1
    fn = max(0, total_gt - tp)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"TP": tp, "FP": fp, "FN": fn, "precision": round(precision, 4),
            "recall": round(recall, 4), "F1": round(f1, 4)}


def image_level_rates(kept, images):
    """False-alarm rate on smoke-free images and detection rate on unboxed smoke frames."""
    alarmed = set(kept["rel_path"])
    out = {}
    negatives = images[~images["has_smoke"]]
    for source, part in negatives.groupby("source"):
        n = len(part)
        hits = int(part["rel_path"].isin(alarmed).sum())
        out[f"false_alarm_rate_{source}"] = round(hits / n, 4) if n else None
        out[f"negative_images_{source}"] = n
    unboxed = images[images["has_smoke"] & ~images["has_boxes"]]
    if len(unboxed):
        out["detection_rate_unboxed_smoke"] = round(float(unboxed["rel_path"].isin(alarmed).mean()), 4)
        out["unboxed_smoke_images"] = int(len(unboxed))
    return out


def tune_yolo_threshold(train_feats, train_gt, grid=np.arange(0.15, 0.91, 0.01)):
    best = (-1.0, 0.5)
    for t in grid:
        kept = train_feats[train_feats["yolo_conf"] >= t].assign(score=lambda d: d["yolo_conf"])
        best = max(best, (detection_counts(kept, train_gt)["F1"], float(round(t, 2))))
    return best[1]


def load_verifiers():
    verifiers = []
    for meta_path in sorted(MODELS_DIR.glob("lgbm_*_meta.json")):
        meta = json.loads(meta_path.read_text())
        with open(MODELS_DIR / f"lgbm_{meta['tag']}.pkl", "rb") as f:
            verifiers.append((meta, pickle.load(f)))
    return verifiers


def run_evaluation():
    test = pd.read_csv(FEATURES_DIR / "test_features.csv")
    train = pd.read_csv(FEATURES_DIR / "lgbm_train_features.csv")
    test_gt = json.loads((CANDIDATES_DIR / "test_meta.json").read_text())["gt_boxes"]
    train_gt = json.loads((CANDIDATES_DIR / "lgbm_train_meta.json").read_text())["gt_boxes"]
    images = load_manifest("test")

    t_yolo = tune_yolo_threshold(train, train_gt)
    methods = {
        "yolo_low (conf>=0.15)": (test["yolo_conf"].to_numpy(), 0.0),
        f"yolo_tuned (conf>={t_yolo:.2f})": (test["yolo_conf"].to_numpy(), t_yolo),
    }
    for meta, model in load_verifiers():
        probs = model.predict_proba(test[meta["feature_cols"]])[:, 1]
        test[f"prob_{meta['tag']}"] = probs
        methods[f"verifier_{meta['tag']} (p>={meta['threshold']:.2f})"] = (probs, meta["threshold"])

    rows, sweep = [], []
    for name, (scores, threshold) in methods.items():
        scored = test.assign(score=scores)
        kept = scored[scored["score"] >= threshold]
        rows.append({"method": name, **detection_counts(kept, test_gt), **image_level_rates(kept, images)})
        for t in np.arange(0.05, 1.0, 0.05):
            k = scored[scored["score"] >= t]
            sweep.append({"method": name.split(" ")[0], "threshold": round(float(t), 2),
                          **detection_counts(k, test_gt), **image_level_rates(k, images)})

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(METRICS_DIR / "comparison_table.csv", index=False)
    pd.DataFrame(sweep).to_csv(METRICS_DIR / "pr_sweep.csv", index=False)
    test.to_csv(METRICS_DIR / "test_predictions.csv", index=False)
    report = {
        "test_images": int(len(images)),
        "test_gt_boxes": int(test_gt),
        "test_images_by_source": images["source"].value_counts().to_dict(),
        "yolo_threshold_tuned_on_lgbm_train": t_yolo,
        "methods": rows,
    }
    (METRICS_DIR / "evaluation_report.json").write_text(json.dumps(report, indent=2))

    print(f"TEST: {len(images)} images | {test_gt} ground-truth smoke boxes | "
          f"by source: {report['test_images_by_source']}")
    print(table.to_string(index=False))
    return table


if __name__ == "__main__":
    run_evaluation()
