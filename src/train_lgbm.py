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
  * The ablation also picks the main verifier and tunes the cascade (DESIGN.md K22, K23),
    both on lgbm_train out-of-fold predictions only, and writes models/main_verifier.json:
      main verifier: among with_conf and drop_G, the best out-of-fold box-level F1
                     (ties: higher AUC).
      cascade:       a candidate is kept when YOLO is sure (yolo_conf >= t_conf) or, below
                     that, when the main verifier says smoke (prob >= t_prob). t_conf and
                     t_prob maximise box-level F1. t_prob = 1.01 means "verifier rejects all",
                     i.e. plain YOLO at t_conf, so the search can fall back to the baseline.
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
from evaluate import BoxCounter, best_box_f1_threshold, cascade_keep, check_label_files

THRESHOLD_GRID = np.arange(0.01, 1.0, 0.01)
CASCADE_CONF_GRID = np.arange(0.15, 0.91, 0.01)            # same grid as the yolo_tuned search
CASCADE_PROB_GRID = np.r_[np.arange(0.0, 1.0, 0.02), 1.01]  # 1.01 = verifier rejects everything
MAIN_VERIFIER_FILE = "main_verifier.json"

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
                   data=None, train_gt=None, verbose=True, return_oof=False):
    """Train one verifier, pick its threshold on out-of-fold predictions, save model and meta.

    Threshold rule: the out-of-fold probability threshold with the best box-level F1 on
    lgbm_train, the rule that also sets the yolo_tuned baseline (evaluate.py). The earlier
    rule, F1 over candidates, kept every candidate: about 70 % of the candidates are true
    smoke, so "keep all" already scores F1 ~0.83 (docs/deneyler.md, 21.12.2026).

    data: the labelled training table, if already loaded (the ablation reads it once).
    train_gt: ground-truth boxes in lgbm_train, if already loaded.
    return_oof: also return the out-of-fold probabilities, as (meta, oof).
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
    return (meta, oof) if return_oof else meta


def select_main(metas):
    """The main verifier: best out-of-fold box F1 among with_conf and drop_<group> (ties: AUC).

    Models without YOLO confidence (dip_only, only_<group>) are analysis rows, not candidates.
    """
    pool = [m for m in metas if m["tag"] == "with_conf"
            or (m["tag"].startswith("drop_") and "yolo_conf" in m["feature_cols"])]
    if not pool:
        raise ValueError("no with_conf or drop_<group> model to choose the main verifier from")
    return max(pool, key=lambda m: (m["oof_box_f1"], m["oof_roc_auc"]))


def cascade_search(df, oof, train_gt, conf_grid=None, prob_grid=None):
    """Best (t_conf, t_prob) for the cascade by box-level F1 on lgbm_train.

    Within an image, kept boxes are matched in YOLO-confidence order (as in evaluate.py).
    Ties go to the higher t_conf, then the higher t_prob (fewer alarms).
    """
    conf_grid = CASCADE_CONF_GRID if conf_grid is None else conf_grid
    prob_grid = CASCADE_PROB_GRID if prob_grid is None else prob_grid
    check_label_files(df)
    conf, prob = df["yolo_conf"].to_numpy(dtype=float), np.asarray(oof, dtype=float)
    counter = BoxCounter(df, conf, train_gt)
    best = None
    for t_conf in conf_grid:
        for t_prob in prob_grid:
            t_conf_r, t_prob_r = float(round(t_conf, 2)), float(round(t_prob, 2))
            counts = counter.counts(cascade_keep(conf, prob, t_conf_r, t_prob_r))
            key = (counts["F1"], t_conf_r, t_prob_r)
            if best is None or key > best[0]:
                best = (key, counts)
    (_, t_conf, t_prob), counts = best
    return t_conf, t_prob, counts


def equal_recall_threshold(df, oof, train_gt):
    """Verifier threshold that finds as much smoke as the tuned YOLO, chosen on lgbm_train (K27).

    The highest threshold whose out-of-fold box recall is still at least the recall of yolo_tuned
    there. The cascade keeps every box YOLO is sure about, so it can only add boxes; this setting
    may also reject them, which is what "fewer false alarms at the same recall" asks for.
    Returns (threshold, counts, yolo_threshold, yolo_counts).
    """
    t_yolo, yolo = best_box_f1_threshold(df, df["yolo_conf"], train_gt, CASCADE_CONF_GRID)
    prob = np.asarray(oof, dtype=float)
    counter = BoxCounter(df, prob, train_gt)
    best = (0.0, counter.counts(prob >= 0.0))   # keeping everything always reaches YOLO's recall
    for t in THRESHOLD_GRID:
        t = float(round(t, 2))
        counts = counter.counts(prob >= t)
        if counts["recall"] >= yolo["recall"]:
            best = (t, counts)
    return (*best, t_yolo, yolo)


def write_main_verifier(main, oof, df, train_gt, candidates):
    """Tune the cascade on the main verifier's out-of-fold probabilities and save the choice."""
    t_conf, t_prob, counts = cascade_search(df, oof, train_gt)
    t_equal, equal, t_yolo, yolo = equal_recall_threshold(df, oof, train_gt)
    info = {
        "tag": main["tag"],
        "rule": "best out-of-fold box-level F1 on lgbm_train among with_conf and drop_<group> (ties: AUC)",
        "candidates": {m["tag"]: {"oof_box_f1": m["oof_box_f1"], "oof_roc_auc": m["oof_roc_auc"]}
                       for m in candidates},
        # copied from the model's meta so evaluate.py can tell a stale file from a fresh one
        "model_threshold": main["threshold"], "model_oof_box_f1": main["oof_box_f1"],
        "cascade": {"t_conf": t_conf, "t_prob": t_prob, "rule": "keep if yolo_conf >= t_conf or prob >= t_prob",
                    "oof_box_precision": counts["precision"], "oof_box_recall": counts["recall"],
                    "oof_box_f1": counts["F1"]},
        "equal_recall": {"threshold": t_equal, "rule": "highest threshold with the out-of-fold box recall of yolo_tuned",
                         "yolo_threshold": t_yolo, "yolo_recall": yolo["recall"], "yolo_precision": yolo["precision"],
                         "oof_box_precision": equal["precision"], "oof_box_recall": equal["recall"],
                         "oof_box_f1": equal["F1"]},
    }
    (MODELS_DIR / MAIN_VERIFIER_FILE).write_text(json.dumps(info, indent=2))
    return info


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
    metas, oofs = [], {}
    for spec in ablation_specs():
        meta, oof = train_verifier(n_splits=n_splits, data=df, train_gt=train_gt, verbose=False,
                                   return_oof=True, **spec)
        metas.append(meta)
        oofs[meta["tag"]] = oof
    summary = pd.DataFrame(metas)[["tag", "n_features", "folds", "threshold", "oof_roc_auc", "yolo_conf_auc",
                                   "oof_box_f1", "oof_box_precision", "oof_box_recall"]]
    print(summary.to_string(index=False))

    main = select_main(metas)
    pool = [m for m in metas if m["tag"] == "with_conf" or m["tag"].startswith("drop_")]
    info = write_main_verifier(main, oofs[main["tag"]], df, train_gt, pool)
    c = info["cascade"]
    print(f"\nMain verifier: {main['tag']} (out-of-fold box F1 {main['oof_box_f1']}, AUC {main['oof_roc_auc']})")
    print(f"Cascade: keep if yolo_conf >= {c['t_conf']} or prob >= {c['t_prob']} | out-of-fold box "
          f"P {c['oof_box_precision']} R {c['oof_box_recall']} F1 {c['oof_box_f1']}")
    e = info["equal_recall"]
    print(f"Equal recall: keep if prob >= {e['threshold']} | out-of-fold box P {e['oof_box_precision']} "
          f"R {e['oof_box_recall']} F1 {e['oof_box_f1']} (yolo_tuned at {e['yolo_threshold']}: "
          f"P {e['yolo_precision']} R {e['yolo_recall']})")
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
