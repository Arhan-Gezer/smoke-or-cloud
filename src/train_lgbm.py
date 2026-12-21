"""Stage 2b: LightGBM verifier that keeps true smoke and rejects cloud/fog false alarms.

Changes from the first notebook version:
  * Cross-validation folds are grouped (StratifiedGroupKFold by camera or FIgLib
    sequence). Boxes from the same scene no longer sit on both sides of a fold.
  * class_weight="balanced", because false alarms are rare compared to true smoke.
  * --no-yolo-conf trains on the classical features only, to measure how much
    the image-processing features contribute on their own.
  * Ablation over the feature groups of dip_features.FEATURE_GROUPS:
      --drop-group G   YOLO confidence + every feature outside group G   (tag drop_G)
      --only-group G   the features of group G alone, no YOLO confidence  (tag only_G)
      --ablation       with_conf, dip_only, and drop_G and only_G for every group;
                       the feature table is read once. evaluate.py then writes
                       metrics/ablation_table.csv.
"""
import argparse
import json
import pickle

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from config import CANDIDATES_DIR, FEATURES_DIR, METRICS_DIR, MODELS_DIR, RANDOM_SEED
from dip_features import FEATURE_GROUPS, FEATURE_NAMES
from evaluate import best_box_f1_threshold

THRESHOLD_GRID = np.arange(0.01, 1.0, 0.01)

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


def feature_columns(use_yolo_conf=True, drop_groups=(), only_groups=()):
    """Model inputs: optional yolo_conf, then the classical features in FEATURE_NAMES order.

    drop_groups removes the named groups; only_groups keeps the named groups alone.
    """
    drop_groups, only_groups = tuple(drop_groups), tuple(only_groups)
    unknown = sorted(set(drop_groups + only_groups) - set(FEATURE_GROUPS))
    if unknown:
        raise ValueError(f"unknown feature group(s) {unknown}; valid groups: {sorted(FEATURE_GROUPS)}")
    if drop_groups and only_groups:
        raise ValueError("give either drop_groups or only_groups, not both")
    if only_groups:
        keep = {name for g in only_groups for name in FEATURE_GROUPS[g]}
    else:
        keep = set(FEATURE_NAMES) - {name for g in drop_groups for name in FEATURE_GROUPS[g]}
    cols = [name for name in FEATURE_NAMES if name in keep]
    if not cols:
        raise ValueError("no classical feature left after dropping " + ", ".join(drop_groups))
    return (["yolo_conf"] if use_yolo_conf else []) + cols


def default_tag(use_yolo_conf=True, drop_groups=(), only_groups=()):
    if only_groups:
        return "only_" + "+".join(only_groups) + ("_with_conf" if use_yolo_conf else "")
    if drop_groups:
        return "drop_" + "+".join(drop_groups) + ("" if use_yolo_conf else "_dip_only")
    return "with_conf" if use_yolo_conf else "dip_only"


def load_training_table():
    df = pd.read_csv(FEATURES_DIR / "lgbm_train_features.csv")
    return df[df["target"].notna()].reset_index(drop=True)  # drop unlabelled smoke frames


def load_train_gt_boxes():
    """Number of ground-truth boxes in lgbm_train images (written by yolo_detector.py)."""
    return json.loads((CANDIDATES_DIR / "lgbm_train_meta.json").read_text())["gt_boxes"]


def train_verifier(use_yolo_conf=True, n_splits=5, tag=None, drop_groups=(), only_groups=(),
                   data=None, train_gt=None, verbose=True):
    """Train one verifier, pick its threshold on out-of-fold predictions, save model and meta.

    Threshold rule: the out-of-fold probability threshold with the best box-level F1 on
    lgbm_train, the rule that also sets the yolo_tuned baseline (evaluate.py). The earlier
    rule, F1 over candidates, kept every candidate: about 70 % of the candidates are true
    smoke, so "keep all" already scores F1 ~0.83 (docs/deneyler.md, 21.12.2026).

    data: the labelled training table, if already loaded (the ablation reads it once).
    train_gt: ground-truth boxes in lgbm_train, if already loaded.
    """
    tag = tag or default_tag(use_yolo_conf, drop_groups, only_groups)
    cols = feature_columns(use_yolo_conf, drop_groups, only_groups)   # checks group names first
    df = load_training_table() if data is None else data
    train_gt = load_train_gt_boxes() if train_gt is None else train_gt
    X, y, groups = df[cols], df["target"].astype(int).to_numpy(), df["group"].astype(str).to_numpy()

    n_neg_groups = df.loc[y == 0, "group"].nunique()
    folds = max(2, min(n_splits, n_neg_groups))
    if folds < n_splits and verbose:
        print(f"Only {n_neg_groups} groups contain false alarms -> using {folds} folds")
    cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=RANDOM_SEED)

    oof = np.zeros(len(df))
    for tr, va in cv.split(X, y, groups):
        clf = lgb.LGBMClassifier(**LGBM_PARAMS).fit(X.iloc[tr], y[tr])
        oof[va] = clf.predict_proba(X.iloc[va])[:, 1]

    threshold, box = best_box_f1_threshold(df, oof, train_gt, THRESHOLD_GRID)
    oof_pred = (oof >= threshold).astype(int)
    model = lgb.LGBMClassifier(**LGBM_PARAMS).fit(X, y)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    with open(MODELS_DIR / f"lgbm_{tag}.pkl", "wb") as f:
        pickle.dump(model, f)
    meta = {
        "tag": tag, "feature_cols": cols, "n_features": len(cols), "folds": folds,
        "threshold": threshold, "threshold_rule": "box-level F1 on lgbm_train, out-of-fold",
        "train_candidates": int(len(df)), "train_false_alarms": int((y == 0).sum()),
        "train_gt_boxes": int(train_gt),
        # how well the probabilities rank true smoke above false alarms; yolo_conf_auc is the
        # same measure for the raw YOLO confidence, the number the verifier has to beat
        "oof_roc_auc": round(float(roc_auc_score(y, oof)), 4),
        "yolo_conf_auc": round(float(roc_auc_score(y, df["yolo_conf"])), 4),
        # box level at the chosen threshold (same yardstick as evaluate.py)
        "oof_box_precision": box["precision"], "oof_box_recall": box["recall"], "oof_box_f1": box["F1"],
        # candidate level at the chosen threshold
        "oof_candidate_precision": round(float(precision_score(y, oof_pred, zero_division=0)), 4),
        "oof_candidate_recall": round(float(recall_score(y, oof_pred, zero_division=0)), 4),
        "oof_candidate_f1": round(float(f1_score(y, oof_pred, zero_division=0)), 4),
    }
    (MODELS_DIR / f"lgbm_{tag}_meta.json").write_text(json.dumps(meta, indent=2))

    importance = pd.DataFrame({
        "feature": cols,
        "gain": model.booster_.feature_importance(importance_type="gain"),
        "split": model.booster_.feature_importance(importance_type="split"),
    }).sort_values("gain", ascending=False)
    importance.to_csv(METRICS_DIR / f"feature_importance_{tag}.csv", index=False)

    if verbose:
        print(json.dumps(meta, indent=2))
        print(importance.head(10).to_string(index=False))
    return meta


def ablation_specs(groups=None):
    """with_conf, dip_only, then drop_G and only_G for every feature group."""
    specs = [{"use_yolo_conf": True}, {"use_yolo_conf": False}]
    for g in (groups or list(FEATURE_GROUPS)):
        specs.append({"use_yolo_conf": True, "drop_groups": (g,)})
        specs.append({"use_yolo_conf": False, "only_groups": (g,)})
    return specs


def run_ablation(n_splits=5):
    df, train_gt = load_training_table(), load_train_gt_boxes()
    print(f"Ablation: {len(FEATURE_GROUPS)} feature groups "
          f"({', '.join(f'{g} {len(n)}' for g, n in FEATURE_GROUPS.items())}), {len(df)} labelled candidates")
    metas = [train_verifier(n_splits=n_splits, data=df, train_gt=train_gt, verbose=False, **spec)
             for spec in ablation_specs()]
    summary = pd.DataFrame(metas)[["tag", "n_features", "folds", "threshold", "oof_roc_auc", "oof_box_f1",
                                   "oof_box_precision", "oof_box_recall"]]
    print(summary.to_string(index=False))
    return metas


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-yolo-conf", action="store_true",
                        help="train on classical features only (ablation)")
    parser.add_argument("--drop-group", nargs="+", default=[], metavar="G",
                        help=f"leave these feature groups out; groups: {', '.join(FEATURE_GROUPS)}")
    parser.add_argument("--only-group", nargs="+", default=[], metavar="G",
                        help="train on these feature groups alone (no YOLO confidence)")
    parser.add_argument("--tag", help="name of the saved model (default: from the options)")
    parser.add_argument("--ablation", action="store_true",
                        help="train with_conf, dip_only and drop_G / only_G for every group")
    args = parser.parse_args()
    if args.ablation:
        if args.drop_group or args.only_group or args.tag or args.no_yolo_conf:
            parser.error("--ablation takes no other option")
        run_ablation()
    else:
        try:
            train_verifier(use_yolo_conf=not (args.no_yolo_conf or args.only_group), tag=args.tag,
                           drop_groups=args.drop_group, only_groups=args.only_group)
        except ValueError as err:
            parser.error(str(err))
