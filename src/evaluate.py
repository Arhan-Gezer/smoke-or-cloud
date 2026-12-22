"""Final evaluation on the test split.

Compared methods (all start from the same YOLO candidates):
  yolo_low     every candidate with conf >= 0.15 (Stage 1 alone)
  yolo_tuned   YOLO with its confidence threshold tuned on lgbm_train (the real baseline
               the verifier has to beat; the first notebook skipped this)
  rule_horizon yolo_tuned plus one hand-written rule and no learning: a box that ends above
               the horizon is a cloud. Shows what the learned verifier adds to a simple rule.
  verifier_*   LightGBM verifier(s) found in outputs/models

Reported per method:
  * detection metrics on labelled images (box images + smoke-free images):
    TP, FP, FN, precision, recall, F1. Boxes are matched one-to-one, greedily by score.
  * false-alarm rate: share of smoke-free images with at least one kept box, per source.
  * detection rate on smoke frames that have no boxes (FIgLib after ignition).
  * a threshold sweep per method (PR curve data) in metrics/pr_sweep.csv.
  * an image-level confusion matrix per source (metrics/image_confusion.csv), with
    figures for yolo_tuned and verifier_with_conf (figures/confusion_<method>.png).
  * FIgLib alarm rate by time since ignition (metrics/figlib_detection_by_time.csv).
  * ablation table over every verifier found (metrics/ablation_table.csv).

Two levels of measurement, and why both are reported:
  * Box level (TP/FP/FN, precision, recall, F1) measures Pyro-SDIS only, because FIgLib
    frames have no boxes. A smoke-free FIgLib frame still adds false positives there.
  * Image level (confusion matrix, false-alarm and detection rates) covers both sources.
    It is lenient: on a smoke image, an alarm counts as a detection even if the kept
    box sits on a cloud next to the smoke. Box-level recall is the strict number.

Every threshold (the YOLO baseline and each verifier) is chosen by box-level F1 on
lgbm_train; the test split is never used to choose anything.
"""
import json
import pickle
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from boxes import load_gt_boxes
from config import (CANDIDATES_DIR, DATA_DIR, FEATURES_DIR, FIGURES_DIR, IOU_MATCH_THRESHOLD, METRICS_DIR,
                    MODELS_DIR)
from yolo_detector import load_manifest

SOURCE_ORDER = ("pyro_sdis", "figlib")
SOURCE_LABELS = {"pyro_sdis": "Pyro-SDIS", "figlib": "FIgLib", "all": "All test images"}
CONFUSION_FIGURE_METHODS = ("yolo_tuned", "verifier_main", "cascade")
MAIN_VERIFIER_FILE = "main_verifier.json"
# FIgLib windows after ignition, in minutes, closed on the right: (0, 5], (5, 10], ...
FIGLIB_WINDOWS_MIN = (0, 5, 10, 20, 40)
FIGLIB_OFFSET = re.compile(r"_([mp])(\d+)\.[A-Za-z]+$")   # _m00120 = 120 s before, _p00120 = after


@lru_cache(maxsize=None)
def _gt_boxes_cached(label_path, img_w, img_h):
    return tuple(tuple(b) for b in load_gt_boxes(label_path, img_w, img_h))


def gt_boxes(label_rel_path, img_w, img_h):
    """Ground-truth boxes of one image. Each label file is read once per run: the threshold
    sweep and the ablation models ask for the same files again and again."""
    return [list(b) for b in _gt_boxes_cached(str(DATA_DIR / label_rel_path), int(img_w), int(img_h))]


def prf(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return round(float(precision), 4), round(float(recall), 4), round(float(f1), 4)


def iou_matrix(boxes, gt):
    """IoU of every box against every ground-truth box; same arithmetic as boxes.compute_iou."""
    x_a = np.maximum(boxes[:, None, 0], gt[None, :, 0])
    y_a = np.maximum(boxes[:, None, 1], gt[None, :, 1])
    x_b = np.minimum(boxes[:, None, 2], gt[None, :, 2])
    y_b = np.minimum(boxes[:, None, 3], gt[None, :, 3])
    inter = np.maximum(0.0, x_b - x_a) * np.maximum(0.0, y_b - y_a)
    area_a = (np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1]))[:, None]
    area_b = (np.maximum(0.0, gt[:, 2] - gt[:, 0]) * np.maximum(0.0, gt[:, 3] - gt[:, 1]))[None, :]
    union = area_a + area_b - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def detection_counts(kept, total_gt):
    """TP/FP/FN over labelled images. `kept` holds the boxes a method keeps, with a `score`.

    Within an image, boxes are taken by descending score (ties keep table order) and each
    one is matched to the unmatched ground-truth box it overlaps most; IoU >= 0.30 is a TP.
    """
    tp = fp = 0
    if len(kept):
        k = kept.sort_values(["rel_path", "score"], ascending=[True, False], kind="mergesort")
        paths = k["rel_path"].to_numpy()
        boxes = k[["x1", "y1", "x2", "y2"]].to_numpy(dtype=float)
        has_boxes = k["has_boxes"].astype(bool).to_numpy()
        has_smoke = k["has_smoke"].astype(bool).to_numpy()
        labels, widths, heights = k["label_rel_path"].to_numpy(), k["img_w"].to_numpy(), k["img_h"].to_numpy()
        starts = np.flatnonzero(np.r_[True, paths[1:] != paths[:-1]])
        for start, end in zip(starts, np.r_[starts[1:], len(paths)]):
            if has_boxes[start]:
                gt = gt_boxes(labels[start], widths[start], heights[start])
            elif not has_smoke[start]:
                gt = []
            else:
                continue  # smoke frame without boxes: handled by the image-level detection rate
            if not gt:
                fp += int(end - start)
                continue
            ious = iou_matrix(boxes[start:end], np.asarray(gt, dtype=float))
            matched = np.zeros(len(gt), dtype=bool)
            for row in ious:
                free = np.where(matched, -1.0, row)
                best = int(np.argmax(free))
                if free[best] > 0 and free[best] >= IOU_MATCH_THRESHOLD:
                    tp += 1
                    matched[best] = True
                else:
                    fp += 1
    tp, fp = int(tp), int(fp)
    fn = max(0, int(total_gt) - tp)
    precision, recall, f1 = prf(tp, fp, fn)
    return {"TP": tp, "FP": fp, "FN": fn, "precision": precision, "recall": recall, "F1": f1}


class BoxCounter:
    """detection_counts() for many subsets of one table, without redoing the matching work.

    Boxes of an image are taken in descending `order` (ties: table order), as detection_counts
    does with its `score` column. Images with one ground-truth box need no greedy loop: the
    image gives a TP exactly when some kept box overlaps the box enough. Threshold searches
    call counts() thousands of times, so this is what keeps them fast.
    """

    def __init__(self, table, order, total_gt):
        t = table.reset_index(drop=True).assign(_order=np.asarray(order, dtype=float), _row=np.arange(len(table)))
        t = t.sort_values(["rel_path", "_order"], ascending=[True, False], kind="mergesort")
        self.perm = t["_row"].to_numpy()
        self.total_gt = int(total_gt)
        n = len(t)
        self.labelled = np.zeros(n, dtype=bool)
        self.single_hit = np.zeros(n, dtype=bool)
        self.image = np.full(n, -1)
        self.multi = []
        if n == 0:
            return
        paths = t["rel_path"].to_numpy()
        boxes = t[["x1", "y1", "x2", "y2"]].to_numpy(dtype=float)
        has_boxes = t["has_boxes"].astype(bool).to_numpy()
        has_smoke = t["has_smoke"].astype(bool).to_numpy()
        labels, widths, heights = t["label_rel_path"].to_numpy(), t["img_w"].to_numpy(), t["img_h"].to_numpy()
        starts = np.flatnonzero(np.r_[True, paths[1:] != paths[:-1]])
        for i, (start, end) in enumerate(zip(starts, np.r_[starts[1:], n])):
            if has_boxes[start]:
                gt = gt_boxes(labels[start], widths[start], heights[start])
            elif not has_smoke[start]:
                gt = []
            else:
                continue
            self.labelled[start:end] = True
            self.image[start:end] = i
            if len(gt) == 1:
                iou = iou_matrix(boxes[start:end], np.asarray(gt, dtype=float))[:, 0]
                self.single_hit[start:end] = (iou > 0) & (iou >= IOU_MATCH_THRESHOLD)
            elif len(gt) > 1:
                self.multi.append((start, end, iou_matrix(boxes[start:end], np.asarray(gt, dtype=float))))

    def counts(self, keep):
        """Counts for the boxes where keep (aligned with the original table rows) is True."""
        kept = np.asarray(keep, dtype=bool)[self.perm]
        kept_labelled = kept & self.labelled
        tp = int(np.unique(self.image[kept & self.single_hit]).size)
        for start, end, ious in self.multi:
            matched = np.zeros(ious.shape[1], dtype=bool)
            for row in ious[kept[start:end]]:
                free = np.where(matched, -1.0, row)
                best = int(np.argmax(free))
                if free[best] > 0 and free[best] >= IOU_MATCH_THRESHOLD:
                    tp += 1
                    matched[best] = True
        fp = int(kept_labelled.sum()) - tp
        fn = max(0, self.total_gt - tp)
        precision, recall, f1 = prf(tp, fp, fn)
        return {"TP": tp, "FP": fp, "FN": fn, "precision": precision, "recall": recall, "F1": f1}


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


def ordered_sources(images):
    present = set(images["source"])
    return [s for s in SOURCE_ORDER if s in present] + sorted(present - set(SOURCE_ORDER))


def image_confusion(kept, images):
    """Image-level confusion matrix per source and over all test images.

    Positive image: has_smoke. Alarm: the method keeps at least one box on the image.
    Returns one dict per source plus "all": TP, FN, FP, TN, precision, recall, F1.
    """
    alarm = images["rel_path"].isin(set(kept["rel_path"])).to_numpy()
    smoke = images["has_smoke"].astype(bool).to_numpy()
    rows = []
    for source in ordered_sources(images) + ["all"]:
        part = np.ones(len(images), bool) if source == "all" else (images["source"] == source).to_numpy()
        tp = int((part & smoke & alarm).sum())
        fn = int((part & smoke & ~alarm).sum())
        fp = int((part & ~smoke & alarm).sum())
        tn = int((part & ~smoke & ~alarm).sum())
        precision, recall, f1 = prf(tp, fp, fn)
        rows.append({"source": source, "TP": tp, "FN": fn, "FP": fp, "TN": tn,
                     "precision": precision, "recall": recall, "F1": f1})
    return rows


def seconds_from_ignition(image_name):
    """FIgLib frame name -> seconds relative to ignition (negative = before). None if unknown."""
    match = FIGLIB_OFFSET.search(str(image_name))
    if not match:
        return None
    seconds = int(match.group(2))
    return seconds if match.group(1) == "p" else -seconds


def figlib_detection_by_time(kept, images, windows=FIGLIB_WINDOWS_MIN):
    """Share of FIgLib frames with an alarm, before ignition and per window after it.

    Before ignition every alarm is false; after ignition an alarm counts as a detection
    (image level, see the module docstring). Windows are closed on the right, so a frame
    exactly 5 minutes after ignition falls in "0-5 min".
    """
    fig = images[images["source"] == "figlib"]
    if fig.empty:
        return []
    offset = fig["image_name"].map(seconds_from_ignition).astype(float).to_numpy()
    alarm = fig["rel_path"].isin(set(kept["rel_path"])).to_numpy()
    masks = [("before_ignition", offset < 0)]
    for lo, hi in zip(windows[:-1], windows[1:]):
        masks.append((f"{lo}-{hi} min", (offset > lo * 60) & (offset <= hi * 60)))
    late = offset > windows[-1] * 60
    if late.any():
        masks.append((f">{windows[-1]} min", late))
    rows = []
    for window, mask in masks:
        n = int(mask.sum())
        hits = int((mask & alarm).sum())
        rows.append({"window": window, "frames": n, "alarmed": hits,
                     "alarm_rate": round(hits / n, 4) if n else None})
    return rows


def contrast_with_white(rgba):
    """WCAG contrast ratio of white text on a fill colour (r, g, b in 0..1)."""
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgba[:3]]
    luminance = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    return 1.05 / (luminance + 0.05)


def plot_confusion(rows, method, path):
    """2x2 confusion matrix per source (rows: actual, columns: predicted), saved as PNG.

    Cell shade = share of the actual class (row), so the diagonal reads as recall and
    specificity whatever the class sizes are; cells show the count and that share.
    """
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.figure import Figure
    from matplotlib.patches import Rectangle

    ink, ink_secondary = "#191919", "#666666"
    blues = LinearSegmentedColormap.from_list(
        "seq_blue", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
    fig = Figure(figsize=(3.4 * len(rows), 3.6), facecolor="#ffffff")
    axes = np.atleast_1d(fig.subplots(1, len(rows)))
    for ax, row in zip(axes, rows):
        counts = np.array([[row["TP"], row["FN"]], [row["FP"], row["TN"]]])
        totals = counts.sum(axis=1, keepdims=True)
        share = np.divide(counts, totals, out=np.zeros_like(counts, float), where=totals > 0)
        for (i, j), value in np.ndenumerate(counts):
            fill = blues(share[i, j])
            ax.add_patch(Rectangle((j, i), 1, 1, facecolor=fill, edgecolor="#ffffff", linewidth=2))
            text = "#ffffff" if contrast_with_white(fill) >= 4.5 else ink
            ax.text(j + 0.5, i + 0.45, f"{value}", ha="center", va="center", fontsize=13, color=text)
            ax.text(j + 0.5, i + 0.68, f"{share[i, j]:.0%}", ha="center", va="center", fontsize=9, color=text)
        ax.set_xlim(0, 2)
        ax.set_ylim(2, 0)
        ax.set_aspect("equal")
        ax.set_xticks([0.5, 1.5], ["alarm", "no alarm"], color=ink_secondary)
        ax.set_yticks([0.5, 1.5], ["smoke", "no smoke"], color=ink_secondary)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xlabel("predicted", color=ink_secondary)
        ax.set_title(f"{SOURCE_LABELS.get(row['source'], row['source'])} (n={int(counts.sum())})\n"
                     f"precision {row['precision']:.2f} · recall {row['recall']:.2f}", fontsize=10, color=ink)
    axes[0].set_ylabel("actual", color=ink_secondary)
    fig.suptitle(f"Image-level confusion matrix: {method}", color=ink, fontsize=12)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)


def ablation_table(rows, metas):
    """One row per verifier, with the change against verifier_with_conf.

    rows: comparison-table rows keyed by method key; metas: verifier meta by method key.
    """
    out = []
    for key, meta in metas.items():
        row = rows[key]
        out.append({"method": meta["tag"], "n_features": len(meta["feature_cols"]),
                    "precision": row["precision"], "recall": row["recall"], "F1": row["F1"],
                    "false_alarm_rate_pyro_sdis": row.get("false_alarm_rate_pyro_sdis"),
                    "false_alarm_rate_figlib": row.get("false_alarm_rate_figlib"),
                    "detection_rate_unboxed_smoke": row.get("detection_rate_unboxed_smoke")})
    table = pd.DataFrame(out)
    if table.empty:
        return table
    order = {"with_conf": 0, "dip_only": 1}
    table = (table.assign(_o=table["method"].map(lambda m: order.get(m, 2 if m.startswith("drop_") else 3)))
             .sort_values(["_o", "method"]).drop(columns="_o").reset_index(drop=True))
    ref = table[table["method"] == "with_conf"]
    if len(ref):
        table["delta_F1"] = (table["F1"] - ref["F1"].iloc[0]).round(4)
        table["delta_far_pyro"] = (table["false_alarm_rate_pyro_sdis"].astype(float)
                                   - float(ref["false_alarm_rate_pyro_sdis"].iloc[0])).round(4)
    else:
        table["delta_F1"] = np.nan
        table["delta_far_pyro"] = np.nan
    return table


def candidate_report():
    """Recall ceiling set by Stage 1 and the candidates lost before Stage 2."""
    meta = json.loads((CANDIDATES_DIR / "test_meta.json").read_text())
    coverage = {"covered": meta.get("covered"), "gt_boxes": meta.get("gt_boxes"),
                "small_covered": meta.get("small_covered"), "small": meta.get("small")}
    for name, num, den in (("coverage", "covered", "gt_boxes"), ("small_coverage", "small_covered", "small")):
        coverage[name] = round(coverage[num] / coverage[den], 4) if coverage[num] is not None and coverage[den] else None
    n_candidates = len(pd.read_csv(CANDIDATES_DIR / "test_candidates.csv", usecols=["rel_path"]))
    n_features = len(pd.read_csv(FEATURES_DIR / "test_features.csv", usecols=["rel_path"]))
    return coverage, n_candidates - n_features, n_candidates


def check_label_files(table):
    """Fail loudly when label files are missing: load_gt_boxes would read them as "no smoke"
    and every threshold chosen on this table would be wrong."""
    paths = table.loc[table["has_boxes"].astype(bool), "label_rel_path"].dropna().unique()
    missing = [p for p in paths if not (DATA_DIR / p).exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} of {len(paths)} label files are missing under {DATA_DIR} "
                                f"(e.g. {missing[0]}). Run the Data cell first.")


def best_box_f1_threshold(table, scores, total_gt, grid):
    """Threshold on `scores` that maximises box-level F1 on `table` (ties: the higher threshold).

    The same rule picks the YOLO baseline threshold and the verifier thresholds, both on
    lgbm_train, so the methods are compared on one yardstick. Returns (threshold, counts).
    """
    check_label_files(table)
    scores = np.asarray(scores, dtype=float)
    counter = BoxCounter(table, scores, total_gt)
    best = None
    for t in grid:
        t = float(round(t, 2))
        counts = counter.counts(scores >= t)
        if best is None or (counts["F1"], t) > (best[1]["F1"], best[0]):
            best = (t, counts)
    return best


def cascade_keep(yolo_conf, prob, t_conf, t_prob):
    """Cascade decision: YOLO-sure boxes pass, the verifier decides the rest (K23)."""
    yolo_conf, prob = np.asarray(yolo_conf, dtype=float), np.asarray(prob, dtype=float)
    return (yolo_conf >= t_conf) | (prob >= t_prob)


def load_main_verifier(metas_by_tag):
    """models/main_verifier.json if it matches the verifier on disk, else None (with a note)."""
    path = MODELS_DIR / MAIN_VERIFIER_FILE
    if not path.exists():
        print("No main_verifier.json (run train_lgbm.py --ablation): cascade skipped")
        return None
    info = json.loads(path.read_text())
    meta = metas_by_tag.get(info["tag"])
    if meta is None or meta["threshold"] != info["model_threshold"] or meta["oof_box_f1"] != info["model_oof_box_f1"]:
        print(f"main_verifier.json does not match lgbm_{info['tag']} on disk (stale): cascade skipped. "
              "Run train_lgbm.py --ablation again.")
        return None
    return info


def horizon_rule_keep(touches_ground):
    """Rule baseline (#35): keep a box unless it ends clearly above the horizon.

    NaN (no horizon found: night, full fog) keeps the box, so the rule falls back to YOLO.
    """
    touches = np.asarray(touches_ground, dtype=float)
    return np.isnan(touches) | (touches == 1.0)


def sweep_thresholds(scores):
    """Thresholds for the curves: a 0.02 grid plus the 1 % quantiles of the method's own scores.

    A plain grid is too coarse where many candidates share similar scores: neighbouring
    points then jump in recall, and "false alarms at the same recall" compares unequal points.
    """
    scores = np.asarray(scores, dtype=float)
    quantiles = np.quantile(scores, np.linspace(0, 1, 101)) if len(scores) else []
    return np.unique(np.round(np.r_[np.arange(0.05, 1.0, 0.02), quantiles], 4))


def threshold_sweep(test, scores, total_gt, images):
    """Metrics at every threshold of sweep_thresholds: same numbers as detection_counts and
    image_level_rates on the kept boxes, without rebuilding the kept table each time."""
    scores = np.asarray(scores, dtype=float)
    counter = BoxCounter(test, scores, total_gt)
    # an image raises an alarm at threshold t if its best-scored box reaches t
    best = pd.Series(scores).groupby(test["rel_path"].to_numpy()).max()
    image_best = images["rel_path"].map(best).fillna(-1.0).to_numpy()
    subsets = {f"false_alarm_rate_{source}": (~images["has_smoke"] & (images["source"] == source)).to_numpy()
               for source in images.loc[~images["has_smoke"], "source"].unique()}
    unboxed = (images["has_smoke"] & ~images["has_boxes"]).to_numpy()
    if unboxed.any():
        subsets["detection_rate_unboxed_smoke"] = unboxed
    rows = []
    for t in sweep_thresholds(scores[scores > 0]):
        alarmed = image_best >= t
        rows.append({"threshold": float(t), **counter.counts(scores >= t),
                     **{name: round(float(alarmed[mask].mean()), 4) for name, mask in subsets.items()}})
    return rows


def tune_yolo_threshold(train_feats, train_gt, grid=np.arange(0.15, 0.91, 0.01)):
    return best_box_f1_threshold(train_feats, train_feats["yolo_conf"], train_gt, grid)[0]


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
    # (key, label, scores, threshold); key is the short name used in every CSV
    methods = [
        ("yolo_low", "yolo_low (conf>=0.15)", test["yolo_conf"].to_numpy(), 0.0),
        ("yolo_tuned", f"yolo_tuned (conf>={t_yolo:.2f})", test["yolo_conf"].to_numpy(), t_yolo),
    ]
    if "touches_ground" in test:
        # boxes the rule rejects get score 0, below every threshold of the sweep
        rule_score = np.where(horizon_rule_keep(test["touches_ground"]), test["yolo_conf"], 0.0)
        methods.append(("rule_horizon", f"rule_horizon (conf>={t_yolo:.2f} and not above the horizon)",
                        rule_score, t_yolo))
    verifier_meta = {}
    for meta, model in load_verifiers():
        key = f"verifier_{meta['tag']}"
        probs = model.predict_proba(test[meta["feature_cols"]])[:, 1]
        test[f"prob_{meta['tag']}"] = probs
        methods.append((key, f"{key} (p>={meta['threshold']:.2f})", probs, meta["threshold"]))
        verifier_meta[key] = meta
    main = load_main_verifier({m["tag"]: m for m in verifier_meta.values()})
    if main:
        tag, c = main["tag"], main["cascade"]
        probs = test[f"prob_{tag}"].to_numpy()
        main_meta = verifier_meta[f"verifier_{tag}"]
        methods.append(("verifier_main", f"verifier_main = {tag} (p>={main_meta['threshold']:.2f})",
                        probs, main_meta["threshold"]))
        keep = cascade_keep(test["yolo_conf"], probs, c["t_conf"], c["t_prob"])
        # kept boxes score 1 + yolo_conf, so within an image they are matched in YOLO order
        score = np.where(keep, 1.0 + test["yolo_conf"].to_numpy(), 0.0)
        methods.append(("cascade", f"cascade ({tag}: conf>={c['t_conf']:.2f} or p>={c['t_prob']:.2f})",
                        score, 1.0))
        if "equal_recall" in main:
            t_equal = main["equal_recall"]["threshold"]
            methods.append(("verifier_equal_recall", f"verifier_equal_recall ({tag}: p>={t_equal:.2f}, "
                            "recall of yolo_tuned on lgbm_train)", probs, t_equal))

    rows, rows_by_key, sweep, confusion, by_time = [], {}, [], [], []
    for key, label, scores, threshold in methods:
        scored = test.assign(score=scores)
        kept = scored[scored["score"] >= threshold]
        row = {"method": label, **detection_counts(kept, test_gt), **image_level_rates(kept, images)}
        rows.append(row)
        rows_by_key[key] = row
        confusion += [{"method": key, **r} for r in image_confusion(kept, images)]
        by_time += [{"method": key, **r} for r in figlib_detection_by_time(kept, images)]
        if key in ("cascade", "verifier_equal_recall"):
            continue  # a 0/1 decision, and a point on the curve of verifier_main: no sweep of their own
        sweep += [{"method": key, **r} for r in threshold_sweep(test, scores, test_gt, images)]

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.insert(1, "key", list(rows_by_key))
    table.to_csv(METRICS_DIR / "comparison_table.csv", index=False)
    pd.DataFrame(sweep).to_csv(METRICS_DIR / "pr_sweep.csv", index=False)
    pd.DataFrame(confusion).to_csv(METRICS_DIR / "image_confusion.csv", index=False)
    pd.DataFrame(by_time).to_csv(METRICS_DIR / "figlib_detection_by_time.csv", index=False)
    ablation = ablation_table(rows_by_key, verifier_meta)
    if not ablation.empty:
        ablation.to_csv(METRICS_DIR / "ablation_table.csv", index=False)
    test.to_csv(METRICS_DIR / "test_predictions.csv", index=False)
    try:
        import matplotlib  # noqa: F401  (Colab has it; the light test install may not)
        for key in CONFUSION_FIGURE_METHODS:
            method_rows = [r for r in confusion if r["method"] == key]
            if method_rows:
                plot_confusion(method_rows, key, FIGURES_DIR / f"confusion_{key}.png")
    except ImportError:
        print("matplotlib not installed: confusion figures skipped")

    coverage, dropped, n_candidates = candidate_report()
    report = {
        "test_images": int(len(images)),
        "test_gt_boxes": int(test_gt),
        "test_images_by_source": images["source"].value_counts().to_dict(),
        "yolo_threshold_tuned_on_lgbm_train": t_yolo,
        "main_verifier": main,
        "candidate_coverage": coverage,
        "dropped_tiny_candidates": int(dropped),
        "methods": rows,
        "image_confusion": confusion,
        "figlib_detection_by_time": by_time,
    }
    (METRICS_DIR / "evaluation_report.json").write_text(json.dumps(report, indent=2))

    base = [key for key, *_ in methods if not key.startswith(("verifier_drop_", "verifier_only_"))]
    if main:
        print(f"Main verifier (chosen on lgbm_train): {main['tag']} | cascade: keep if yolo_conf >= "
              f"{main['cascade']['t_conf']} or prob >= {main['cascade']['t_prob']}")
    print(f"TEST: {len(images)} images | {test_gt} ground-truth smoke boxes | "
          f"by source: {report['test_images_by_source']}")
    print(f"Candidate coverage (recall ceiling): {coverage['covered']}/{coverage['gt_boxes']} = "
          f"{coverage['coverage']} | small boxes {coverage['small_covered']}/{coverage['small']} = "
          f"{coverage['small_coverage']}")
    print(f"Candidates dropped before Stage 2 (box under 4 px or unreadable image): "
          f"{dropped} of {n_candidates}")
    print(table[table["method"].isin([r["method"] for k, r in rows_by_key.items() if k in base])]
          .to_string(index=False))
    conf = pd.DataFrame(confusion)
    print("\nImage-level confusion (rows: method, source):")
    print(conf[conf["method"].isin(base)].to_string(index=False))
    if by_time:
        pivot = (pd.DataFrame(by_time).query("method in @base")
                 .pivot(index="method", columns="window", values="alarm_rate"))
        windows = [w for w in dict.fromkeys(r["window"] for r in by_time)]
        print("\nFIgLib alarm rate by time since ignition (before_ignition = false alarms):")
        print(pivot[windows].reindex(base).to_string())
        print("frames per window:", {r["window"]: r["frames"] for r in by_time if r["method"] == base[0]})
    if len(ablation) > 2:
        print("\nAblation (delta vs with_conf):")
        print(ablation[["method", "n_features", "F1", "recall", "false_alarm_rate_pyro_sdis",
                        "false_alarm_rate_figlib", "delta_F1", "delta_far_pyro"]].to_string(index=False))
    return table


if __name__ == "__main__":
    run_evaluation()
