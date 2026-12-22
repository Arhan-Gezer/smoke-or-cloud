"""How sure are we about the test numbers? Confidence intervals by tower, not by image.

    python src/uncertainty.py
    python src/uncertainty.py --draws 5000

Images of one tower share the same background and weather, so they are not independent, and
resampling single images would give intervals that are far too narrow. Here whole towers
(Pyro-SDIS) and whole sites (FIgLib) are drawn with replacement, the metrics are recomputed on
every draw, and the 2.5 % and 97.5 % points give the interval (cluster bootstrap). The same draws
are used for every method, so differences against the tuned YOLO baseline are paired.

Two more rows compare YOLO and the main verifier at the same recall (0.50 by default, --recall).
Their thresholds are read from metrics/pr_sweep.csv, so from the test curve itself: this compares
the two curves, it is not a setting we could have chosen in advance.

There are only 8 Pyro-SDIS test towers and two of them hold most images. With so few clusters
the intervals are approximate and usually still too narrow: read them as "at least this uncertain".

Writes metrics/bootstrap_ci.csv and metrics/per_tower.csv.
"""
import argparse
import json

import numpy as np
import pandas as pd

from boxes import load_gt_boxes
from config import DATA_DIR, METRICS_DIR, MODELS_DIR, RANDOM_SEED
from evaluate import horizon_rule_keep
from failures import box_outcomes
from visualize import decide, load_bundle
from yolo_detector import load_manifest

METRICS = ("precision", "recall", "F1", "far_pyro_sdis", "far_figlib", "detection_figlib")
BASELINE = "yolo_tuned"
SAME_RECALL = ("yolo_same_recall", "verifier_same_recall")   # (baseline, compared with it)
COUNTS = ("TP", "FP", "GT", "neg_pyro", "alarm_pyro", "neg_fig", "alarm_fig", "smoke_fig", "found_fig")


def method_masks(preds, bundle, t_yolo):
    """{method: (kept, score)} for the baseline, the rule, the main verifier and the final decision."""
    conf = preds["yolo_conf"].to_numpy(dtype=float)
    prob = preds[f"prob_{bundle['tag']}"].to_numpy(dtype=float)
    out = {BASELINE: (conf >= t_yolo, conf)}
    if "touches_ground" in preds:
        out["rule_horizon"] = ((conf >= t_yolo) & horizon_rule_keep(preds["touches_ground"]), conf)
    out["verifier_main"] = (prob >= bundle["threshold"], prob)
    if bundle.get("cascade"):
        out["cascade"] = (decide(conf, prob, bundle), conf)
    if bundle.get("equal_recall"):
        out["verifier_equal_recall"] = (prob >= bundle["equal_recall"]["threshold"], prob)
    return out


def same_recall_masks(preds, bundle, sweep, target=0.50):
    """YOLO and the main verifier, each at its highest threshold with recall >= target (as plots.py)."""
    scores = {"yolo_low": preds["yolo_conf"].to_numpy(dtype=float),
              "verifier_main": preds[f"prob_{bundle['tag']}"].to_numpy(dtype=float)}
    out = {}
    for name, key in zip(SAME_RECALL, scores):
        part = sweep[(sweep["method"] == key) & (sweep["recall"] >= target - 1e-9)]
        if part.empty:
            return {}
        out[name] = (scores[key] >= part["threshold"].max(), scores[key])
    return out


def counts_by_group(preds, kept, score, images, gt_per_image):
    """One row per tower or site with the counts every metric is built from."""
    kinds, _ = box_outcomes(preds.assign(score=score, prob=score), kept)
    boxes = pd.DataFrame({"rel_path": preds["rel_path"].to_numpy(), "TP": kinds == "tp",
                          "FP": ~np.isin(kinds, ("tp", "rejected", "unlabelled")), "kept": np.asarray(kept, dtype=bool)})
    per_image = boxes.groupby("rel_path").agg({"TP": "sum", "FP": "sum", "kept": "any"})
    t = images[["rel_path", "group", "source", "has_smoke"]].merge(per_image, how="left", left_on="rel_path", right_index=True)
    alarm, free = t["kept"].eq(True), ~t["has_smoke"].astype(bool)
    pyro = t["source"].eq("pyro_sdis")
    t = t.assign(TP=t["TP"].fillna(0).astype(int), FP=t["FP"].fillna(0).astype(int), GT=gt_per_image,
                 neg_pyro=free & pyro, alarm_pyro=free & pyro & alarm, neg_fig=free & ~pyro, alarm_fig=free & ~pyro & alarm,
                 smoke_fig=~free & ~pyro, found_fig=~free & ~pyro & alarm)
    return t.groupby(["source", "group"])[list(COUNTS)].sum().astype(int)


def metrics_from(c):
    """Metrics from counts; c is a dict or DataFrame with the COUNTS columns (works on many draws at once)."""
    def ratio(a, b):
        return np.divide(a, b, out=np.full(np.shape(a), np.nan, dtype=float), where=np.asarray(b) > 0)
    c = {k: np.asarray(c[k], dtype=float) for k in COUNTS}
    return {"precision": ratio(c["TP"], c["TP"] + c["FP"]), "recall": ratio(c["TP"], c["GT"]),
            "F1": ratio(2 * c["TP"], c["TP"] + c["FP"] + c["GT"]),
            "far_pyro_sdis": ratio(c["alarm_pyro"], c["neg_pyro"]), "far_figlib": ratio(c["alarm_fig"], c["neg_fig"]),
            "detection_figlib": ratio(c["found_fig"], c["smoke_fig"])}


def draw_weights(index, draws, seed=RANDOM_SEED):
    """How often each group is drawn; groups are resampled within their own source."""
    rng = np.random.default_rng(seed)
    sources = index.get_level_values("source")
    weights = np.zeros((draws, len(index)))
    for source in dict.fromkeys(sources):
        cols = np.flatnonzero(sources == source)
        weights[:, cols] = rng.multinomial(len(cols), np.full(len(cols), 1 / len(cols)), size=draws)
    return weights


def bootstrap(tables, draws=2000, seed=RANDOM_SEED):
    """Values, 95 % intervals and paired differences, one row per method and metric.

    Differences are against yolo_tuned; the verifier at the same recall is compared with YOLO there.
    """
    baseline = {m: SAME_RECALL[0] if m == SAME_RECALL[1] else None if m in (BASELINE, SAME_RECALL[0]) else BASELINE
                for m in tables}
    weights = draw_weights(tables[BASELINE].index, draws, seed)
    point = {m: metrics_from(t.sum()) for m, t in tables.items()}
    drawn = {m: metrics_from({c: weights @ t[c].to_numpy(dtype=float) for c in COUNTS}) for m, t in tables.items()}
    rows = []
    for method in tables:
        for metric in METRICS:
            low, high = np.nanpercentile(drawn[method][metric], [2.5, 97.5])
            row = {"method": method, "metric": metric, "value": float(point[method][metric]), "low": low, "high": high}
            base = baseline[method]
            if base:
                diff = drawn[method][metric] - drawn[base][metric]
                d_low, d_high = np.nanpercentile(diff, [2.5, 97.5])
                row.update(against=base, diff=float(point[method][metric] - point[base][metric]), diff_low=d_low, diff_high=d_high,
                           clear=bool(d_low > 0 or d_high < 0))
            rows.append(row)
    return pd.DataFrame(rows)


def per_tower_table(tables, methods):
    """F1 and false-alarm rate of each Pyro-SDIS tower, methods side by side."""
    parts = []
    for m in methods:
        t = tables[m].loc["pyro_sdis"]
        v = metrics_from(t)
        parts.append(pd.DataFrame({f"F1_{m}": v["F1"], f"far_{m}": v["far_pyro_sdis"]}, index=t.index))
    base = tables[methods[0]].loc["pyro_sdis"][["GT", "neg_pyro"]].rename(columns={"GT": "smoke_boxes", "neg_pyro": "smoke_free_images"})
    return pd.concat([base] + parts, axis=1).sort_values("smoke_boxes", ascending=False)


def verdict(row, name):
    """One line: the difference, its interval and whether zero is inside it."""
    end = "the interval excludes zero" if row["clear"] else "zero is inside the interval: no clear difference"
    return f"{name}: {row['diff']:+.3f}, 95 % interval [{row['diff_low']:+.3f}, {row['diff_high']:+.3f}] -> {end}."


def main(draws=2000, recall=0.50):
    preds = pd.read_csv(METRICS_DIR / "test_predictions.csv")
    images = load_manifest("test").reset_index(drop=True)
    t_yolo = json.loads((METRICS_DIR / "evaluation_report.json").read_text())["yolo_threshold_tuned_on_lgbm_train"]
    bundle = load_bundle(MODELS_DIR)
    gt = np.array([len(load_gt_boxes(DATA_DIR / r.label_rel_path, 1, 1)) if r.has_boxes else 0
                   for r in images.itertuples(index=False)])
    masks = method_masks(preds, bundle, t_yolo)
    sweep_path = METRICS_DIR / "pr_sweep.csv"
    if sweep_path.exists():
        masks.update(same_recall_masks(preds, bundle, pd.read_csv(sweep_path), recall))
    tables = {name: counts_by_group(preds, kept, score, images, gt) for name, (kept, score) in masks.items()}
    result = bootstrap(tables, draws)
    result.round(4).to_csv(METRICS_DIR / "bootstrap_ci.csv", index=False)
    print(f"95 % intervals from {draws} draws of whole towers and sites "
          f"({sum(tables[BASELINE].index.get_level_values('source') == 'pyro_sdis')} Pyro-SDIS towers, "
          f"{sum(tables[BASELINE].index.get_level_values('source') == 'figlib')} FIgLib sites):")
    print(result.round(3).to_string(index=False))
    final = "cascade" if "cascade" in tables else "verifier_main"
    towers = per_tower_table(tables, [BASELINE, final])
    towers.round(4).to_csv(METRICS_DIR / "per_tower.csv")
    print(f"\nPer Pyro-SDIS tower, {BASELINE} against {final}:")
    print(towers.round(3).to_string())
    at = result.set_index(["method", "metric"]).loc
    better = int((towers[f"F1_{final}"] > towers[f"F1_{BASELINE}"]).sum())
    print("\n" + verdict(at[(final, "F1")], f"F1 of the {final} minus {BASELINE}")
          + f" F1 is higher on {better} of {len(towers)} towers.")
    if "verifier_equal_recall" in tables:
        print("Verifier with the threshold chosen on lgbm_train for YOLO's recall, minus yolo_tuned:")
        for metric in ("recall", "far_pyro_sdis", "far_figlib", "detection_figlib"):
            print(verdict(at[("verifier_equal_recall", metric)], f"  {metric}"))
    if SAME_RECALL[1] in tables:
        print(f"On the test curves at a recall of {recall:.2f}, verifier minus YOLO:")
        for metric, name in (("far_pyro_sdis", "  false alarms, Pyro-SDIS"), ("far_figlib", "  false alarms, FIgLib"),
                             ("detection_figlib", "  detection, FIgLib")):
            print(verdict(at[(SAME_RECALL[1], metric)], name))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--recall", type=float, default=0.50, help="recall of the same-recall comparison")
    args = parser.parse_args()
    main(args.draws, args.recall)
