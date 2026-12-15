"""Stage 2b: LightGBM verifier that keeps true smoke and rejects cloud/fog false alarms.

Changes from the first notebook version:
  * Cross-validation folds are grouped (StratifiedGroupKFold by camera or FIgLib
    sequence). Boxes from the same scene no longer sit on both sides of a fold.
  * class_weight="balanced", because false alarms are rare compared to true smoke.
  * --no-yolo-conf trains on the classical features only, to measure how much
    the image-processing features contribute on their own.
"""
import argparse
import json
import pickle

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from config import FEATURES_DIR, METRICS_DIR, MODELS_DIR, RANDOM_SEED
from dip_features import FEATURE_NAMES

LGBM_PARAMS = {
    "objective": "binary",
    "n_estimators": 150,
    "learning_rate": 0.04,
    "num_leaves": 15,
    "max_depth": 4,
    "min_child_samples": 10,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.5,
    "reg_lambda": 1.0,
    "class_weight": "balanced",
    "random_state": RANDOM_SEED,
    "verbose": -1,
}


def feature_columns(use_yolo_conf=True):
    return (["yolo_conf"] if use_yolo_conf else []) + list(FEATURE_NAMES)


def best_f1_threshold(y_true, probs, grid=np.arange(0.05, 0.96, 0.01)):
    scores = [(f1_score(y_true, (probs >= t).astype(int), zero_division=0), t) for t in grid]
    best_f1, best_t = max(scores)
    return float(round(best_t, 2)), float(best_f1)


def train_verifier(use_yolo_conf=True, n_splits=5, tag=None):
    tag = tag or ("with_conf" if use_yolo_conf else "dip_only")
    df = pd.read_csv(FEATURES_DIR / "lgbm_train_features.csv")
    df = df[df["target"].notna()].reset_index(drop=True)  # drop unlabelled smoke frames
    cols = feature_columns(use_yolo_conf)
    X, y, groups = df[cols], df["target"].astype(int).to_numpy(), df["group"].astype(str).to_numpy()

    n_neg_groups = df.loc[y == 0, "group"].nunique()
    folds = max(2, min(n_splits, n_neg_groups))
    if folds < n_splits:
        print(f"Only {n_neg_groups} groups contain false alarms -> using {folds} folds")
    cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=RANDOM_SEED)

    oof = np.zeros(len(df))
    for tr, va in cv.split(X, y, groups):
        clf = lgb.LGBMClassifier(**LGBM_PARAMS).fit(X.iloc[tr], y[tr])
        oof[va] = clf.predict_proba(X.iloc[va])[:, 1]

    threshold, oof_f1 = best_f1_threshold(y, oof)
    oof_pred = (oof >= threshold).astype(int)
    model = lgb.LGBMClassifier(**LGBM_PARAMS).fit(X, y)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    with open(MODELS_DIR / f"lgbm_{tag}.pkl", "wb") as f:
        pickle.dump(model, f)
    meta = {
        "tag": tag, "feature_cols": cols, "threshold": threshold, "folds": folds,
        "train_candidates": int(len(df)), "train_false_alarms": int((y == 0).sum()),
        "oof_roc_auc": round(float(roc_auc_score(y, oof)), 4),
        "oof_f1": round(oof_f1, 4),
        "oof_precision": round(float(precision_score(y, oof_pred, zero_division=0)), 4),
        "oof_recall": round(float(recall_score(y, oof_pred, zero_division=0)), 4),
    }
    (MODELS_DIR / f"lgbm_{tag}_meta.json").write_text(json.dumps(meta, indent=2))

    importance = pd.DataFrame({
        "feature": cols,
        "gain": model.booster_.feature_importance(importance_type="gain"),
        "split": model.booster_.feature_importance(importance_type="split"),
    }).sort_values("gain", ascending=False)
    importance.to_csv(METRICS_DIR / f"feature_importance_{tag}.csv", index=False)

    print(json.dumps(meta, indent=2))
    print(importance.head(10).to_string(index=False))
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-yolo-conf", action="store_true",
                        help="train on classical features only (ablation)")
    args = parser.parse_args()
    train_verifier(use_yolo_conf=not args.no_yolo_conf)
