"""Result figures from the files evaluate.py and train_lgbm.py write (issues #20, #21).

    python src/plots.py                    # every figure and table below
    python src/plots.py --targets 0.4 0.5  # other recall targets for operating_points.csv

Curves (#20), from metrics/pr_sweep.csv and metrics/comparison_table.csv:
  figures/pr_curve.png            precision against recall, Pyro-SDIS boxes
  figures/far_vs_recall.png       false-alarm rate on smoke-free images against recall
  metrics/operating_points.csv    every method at the same recall
Feature attribution (#21), for the main verifier, with_conf and dip_only:
  figures/importance_gain_<tag>.png, figures/shap_mean_abs_<tag>.png, figures/shap_groups_<tag>.png
  metrics/shap_mean_abs_<tag>.csv

Why these plots:
  * Object detection has no true negatives, so a ROC curve is not defined for boxes. The
    second figure uses what an operator feels instead: the share of smoke-free images that
    raise an alarm, at a given recall (the idea of a free-response ROC curve).
  * Precision-recall points must not be joined by straight interpolation (Davis & Goadrich,
    2006). The lines only connect densely measured thresholds, and every number in
    operating_points.csv is a measured threshold, never an interpolated one.
  * Gain importance can rank features inconsistently; SHAP values do not (Lundberg et al.,
    2018). Both are shown. LightGBM computes SHAP itself (pred_contrib), no extra package.
Targets are for comparing methods. Nothing is tuned here: the thresholds the system uses are
chosen on lgbm_train.
"""
import argparse
import json
import pickle

import numpy as np
import pandas as pd

from config import FEATURES_DIR, FIGURES_DIR, METRICS_DIR, MODELS_DIR
from dip_features import FEATURE_GROUPS

INK, INK_2, GRID = "#191919", "#666666", "#e4e4e4"
# (key in pr_sweep.csv, label, colour, line style, key of its chosen operating point)
CURVES = (
    ("yolo_low", "YOLO alone", "#257de0", "-", "yolo_tuned"),
    ("verifier_main", "YOLO + verifier (main)", "#f47230", "--", "verifier_main"),
    ("verifier_dip_only", "DIP features only", "#00b894", ":", "verifier_dip_only"),
    ("rule_horizon", "YOLO + horizon rule", "#6a4ce2", "-.", "rule_horizon"),
)
SOURCES = (("false_alarm_rate_pyro_sdis", "Pyro-SDIS (unseen towers)"), ("false_alarm_rate_figlib", "FIgLib (before ignition)"))
DEFAULT_TARGETS = (0.40, 0.50, 0.60)  # below the candidate coverage of 0.634, the recall ceiling
DIP_COLOUR, YOLO_COLOUR = "#257de0", "#f47230"
LEGEND = {"fontsize": 9, "labelcolor": INK, "facecolor": "#ffffff", "edgecolor": "none", "framealpha": 1.0}


# --- data ------------------------------------------------------------------------------------------

def load_curves():
    """(sweep, table): the threshold sweep and the comparison table indexed by method key."""
    sweep = pd.read_csv(METRICS_DIR / "pr_sweep.csv")
    table = pd.read_csv(METRICS_DIR / "comparison_table.csv")
    if "key" not in table:
        raise SystemExit("comparison_table.csv is from an older evaluate.py: run python src/evaluate.py again")
    return sweep, table.set_index("key")


def operating_points(sweep, table, targets=DEFAULT_TARGETS):
    """Each method at the highest measured threshold whose recall is still >= the target.

    When the cascade is in the table, its own recall is added as a target, so every other
    method is compared with it at the same recall.
    """
    named = [(f"{t:.2f}", float(t)) for t in targets]
    if "cascade" in table.index:
        named.append(("cascade_recall", float(table.loc["cascade", "recall"])))
    cols = {"precision": "precision", "recall": "recall", "F1": "F1", "false_alarm_rate_pyro_sdis": "far_pyro_sdis",
            "false_alarm_rate_figlib": "far_figlib", "detection_rate_unboxed_smoke": "figlib_detection"}
    rows = []
    for name, target in named:
        for key, label, *_ in CURVES:
            part = sweep[(sweep["method"] == key) & (sweep["recall"] >= target - 1e-9)]
            if part.empty:
                continue  # this method cannot reach the target at any threshold
            best = part.loc[part["threshold"].idxmax()]
            rows.append({"target": name, "target_recall": round(target, 4), "method": key,
                         "threshold": best["threshold"], **{new: best.get(old) for old, new in cols.items()}})
        if name == "cascade_recall":
            c = table.loc["cascade"]
            rows.append({"target": name, "target_recall": round(target, 4), "method": "cascade", "threshold": np.nan,
                         **{new: c.get(old) for old, new in cols.items()}})
    return pd.DataFrame(rows)


def headline(points):
    """The main sentence for the talk: the cascade against YOLO at the same recall."""
    part = points[points["target"] == "cascade_recall"].set_index("method")
    if not {"cascade", "yolo_low"} <= set(part.index):
        return None
    c, y = part.loc["cascade"], part.loc["yolo_low"]
    def change(col):
        word = "lower" if c[col] < y[col] else "higher" if c[col] > y[col] else "unchanged"
        return f"from {y[col]:.1%} to {c[col]:.1%} ({word})"
    return (f"At the same recall (cascade {c['recall']:.3f}, YOLO alone {y['recall']:.3f}), the share of smoke-free "
            f"images with a false alarm goes {change('far_pyro_sdis')} on unseen Pyro-SDIS towers and "
            f"{change('far_figlib')} on FIgLib.")


# --- drawing ----------------------------------------------------------------------------------------

def _figure(width, height, columns=1):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(width, height), facecolor="#ffffff")
    axes = np.atleast_1d(fig.subplots(1, columns))
    for ax in axes:
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=INK_2, length=0)
        for side, spine in ax.spines.items():
            spine.set_visible(side in ("left", "bottom"))
            spine.set_color(GRID)
    return fig, axes


def _save(fig, name):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / name
    fig.savefig(path, dpi=200)
    print(f"figure -> {path}")
    return path


def _draw_curves(ax, sweep, table, column):
    """One line per method over its measured thresholds, a dot at the threshold it really uses."""
    for key, label, colour, style, point_key in CURVES:
        part = sweep[(sweep["method"] == key) & (sweep["TP"] > 0)].sort_values("threshold")
        if part.empty:
            continue
        ax.plot(part["recall"], part[column], style, color=colour, linewidth=2, label=label)
        if point_key in table.index:
            p = table.loc[point_key]
            ax.plot([p["recall"]], [p[column]], "o", color=colour, markersize=9, markeredgecolor="#ffffff",
                    markeredgewidth=1.5, zorder=5)
    if "cascade" in table.index:
        c = table.loc["cascade"]
        ax.plot([c["recall"]], [c[column]], "D", color=INK, markersize=9, markeredgecolor="#ffffff",
                markeredgewidth=1.5, zorder=6, label="Cascade")
    if "verifier_equal_recall" in table.index:
        e = table.loc["verifier_equal_recall"]
        ax.plot([e["recall"]], [e[column]], "s", color="#f47230", markersize=9, markeredgecolor=INK,
                markeredgewidth=1.5, zorder=6, label="Verifier at YOLO's recall")
    ax.set_xlim(left=0)
    ax.set_ylim(0, 1)


def plot_pr_curves(sweep, table):
    fig, (ax,) = _figure(6.4, 4.6)
    _draw_curves(ax, sweep, table, "precision")
    ax.set_xlabel("Recall (share of ground-truth boxes found)", color=INK_2)
    ax.set_ylabel("Precision (share of kept boxes that are smoke)", color=INK_2)
    ax.set_title("Precision and recall on the test towers", color=INK, fontsize=12, loc="left")
    ax.legend(**LEGEND)
    fig.text(0.99, 0.01, "Dots: thresholds chosen on lgbm_train", ha="right", fontsize=8, color=INK_2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return _save(fig, "pr_curve.png")


def plot_far_vs_recall(sweep, table):
    fig, axes = _figure(10.5, 4.6, columns=2)
    for ax, (column, title) in zip(axes, SOURCES):
        _draw_curves(ax, sweep, table, column)
        ax.set_title(title, color=INK, fontsize=11, loc="left")
        ax.set_xlabel("Recall on Pyro-SDIS boxes", color=INK_2)
    axes[0].set_ylabel("Share of smoke-free images with a false alarm", color=INK_2)
    axes[0].legend(**LEGEND, loc="upper left")
    fig.text(0.99, 0.01, "Lower and further right is better. Dots: thresholds chosen on lgbm_train", ha="right",
             fontsize=8, color=INK_2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return _save(fig, "far_vs_recall.png")


def group_of(feature):
    return next((g for g, names in FEATURE_GROUPS.items() if feature in names), "yolo_conf")


def _bars(names, values, groups, title, xlabel, file_name):
    """Horizontal bars, largest on top. Two colours only (YOLO confidence, DIP); the group is in the label."""
    from matplotlib.patches import Patch
    fig, (ax,) = _figure(7.2, 0.34 * len(names) + 1.5)
    y = np.arange(len(names))[::-1]
    is_yolo = [g == "yolo_conf" for g in groups]
    ax.barh(y, values, height=0.68, color=[YOLO_COLOUR if q else DIP_COLOUR for q in is_yolo])
    ax.set_yticks(y, [n if n == g or g == "yolo_conf" else f"{n}  ({g})" for n, g in zip(names, groups)], color=INK, fontsize=9)
    ax.grid(False, axis="y")
    ax.set_xlabel(xlabel, color=INK_2)
    ax.set_title(title, color=INK, fontsize=12, loc="left")
    top = max(values) if len(values) and max(values) > 0 else 1.0
    for yy, v in zip(y, values):
        ax.text(v + 0.01 * top, yy, f"{v:.3f}" if top < 10 else f"{v:.0f}", va="center", fontsize=8, color=INK_2)
    ax.set_xlim(0, 1.12 * top)
    if any(is_yolo) and not all(is_yolo):
        ax.legend(handles=[Patch(color=DIP_COLOUR, label="DIP feature"), Patch(color=YOLO_COLOUR, label="YOLO confidence")],
                  **LEGEND, loc="lower right")
    fig.tight_layout()
    return _save(fig, file_name)


# --- feature attribution ------------------------------------------------------------------------------

def plot_importance(tag, top=15):
    """Total gain of the splits on each feature (training view)."""
    imp = pd.read_csv(METRICS_DIR / f"feature_importance_{tag}.csv").sort_values("gain", ascending=False).head(top)
    return _bars(imp["feature"].tolist(), imp["gain"].tolist(), [group_of(f) for f in imp["feature"]],
                 f"Gain importance, verifier {tag}", "Total gain of the splits", f"importance_gain_{tag}.png")


def shap_values(model, X):
    """SHAP value per row and feature in log-odds; LightGBM's last column (base value) is dropped."""
    contrib = np.asarray(model.booster_.predict(X, pred_contrib=True))
    return contrib[:, :-1]


def rank_correlation(a, b):
    """Spearman correlation without scipy; NaN when one side is constant or there are under 3 rows."""
    ok = ~(np.isnan(a) | np.isnan(b))
    if ok.sum() < 3 or np.ptp(a[ok]) == 0 or np.ptp(b[ok]) == 0:
        return np.nan
    return float(np.corrcoef(pd.Series(a[ok]).rank(), pd.Series(b[ok]).rank())[0, 1])


def shap_summary(tag, split="test", top=15):
    """Mean |SHAP| per feature and per group on one split, with two figures and a CSV.

    direction: rank correlation between a feature's value and its SHAP value. Near +1, high
    values push the decision towards smoke; near -1, towards false alarm; near 0, no simple rule.
    """
    meta = json.loads((MODELS_DIR / f"lgbm_{tag}_meta.json").read_text())
    with open(MODELS_DIR / f"lgbm_{tag}.pkl", "rb") as f:
        model = pickle.load(f)
    X = pd.read_csv(FEATURES_DIR / f"{split}_features.csv")[meta["feature_cols"]]
    values = shap_values(model, X)
    out = pd.DataFrame({
        "feature": meta["feature_cols"],
        "group": [group_of(c) for c in meta["feature_cols"]],
        "mean_abs_shap": np.abs(values).mean(axis=0),
        "direction": [rank_correlation(X[c].to_numpy(dtype=float), values[:, i]) for i, c in enumerate(meta["feature_cols"])],
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    out["share"] = out["mean_abs_shap"] / max(out["mean_abs_shap"].sum(), 1e-12)
    out.round(4).to_csv(METRICS_DIR / f"shap_mean_abs_{tag}.csv", index=False)
    head = out.head(top)
    _bars(head["feature"].tolist(), head["mean_abs_shap"].tolist(), head["group"].tolist(),
          f"SHAP, verifier {tag} ({split} candidates)", "Mean |SHAP value| (log-odds)", f"shap_mean_abs_{tag}.png")
    groups = out.groupby("group")["mean_abs_shap"].sum().sort_values(ascending=False)
    _bars(groups.index.tolist(), groups.tolist(), groups.index.tolist(), f"SHAP by feature group, verifier {tag}",
          "Sum of mean |SHAP value| (log-odds)", f"shap_groups_{tag}.png")
    return out


def attribution_tags():
    """Main verifier first, then with_conf and dip_only, whatever exists on disk."""
    main = MODELS_DIR / "main_verifier.json"
    tags = ([json.loads(main.read_text())["tag"]] if main.exists() else []) + ["with_conf", "dip_only"]
    return [t for t in dict.fromkeys(tags) if (MODELS_DIR / f"lgbm_{t}_meta.json").exists()]


def main(targets=DEFAULT_TARGETS):
    sweep, table = load_curves()
    plot_pr_curves(sweep, table)
    plot_far_vs_recall(sweep, table)
    points = operating_points(sweep, table, targets)
    points.round(4).to_csv(METRICS_DIR / "operating_points.csv", index=False)
    print("\nSame recall, every method (highest threshold that still reaches the target):")
    print(points.round(4).to_string(index=False))
    sentence = headline(points)
    if sentence:
        print(f"\n{sentence}")
    for tag in attribution_tags():
        plot_importance(tag)
        out = shap_summary(tag)
        print(f"\nSHAP, verifier {tag} (direction +: high value -> smoke, -: high value -> false alarm):")
        print(out.head(10).round(3).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--targets", type=float, nargs="+", default=list(DEFAULT_TARGETS), help="recall targets")
    main(parser.parse_args().targets)
