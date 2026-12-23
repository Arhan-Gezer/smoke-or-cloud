"""Camera memory: a fixed camera should not raise an alarm for something it has already seen.

    python src/memory.py --collect    # once per YOLO model: weak boxes and pixel change (needs the frames)
    python src/memory.py              # tuning, tables, figures

YOLO looks at every frame alone, so a hill or a haze bank that resembles smoke raises the same
false alarm again and again. A watchtower camera does not move: it can compare a new box with
what stood at the same place a few minutes earlier. Smoke is new there, a hill is not.

The rule, for each candidate box (YOLO confidence >= 0.15):
  memory   the highest confidence of any candidate that overlaps the box in the previous
           MEMORY_FRAMES frames of the same camera (0 if there was none)
  novelty  confidence - memory
  start    an alarm starts when novelty >= threshold
  hold     a running alarm stays on while YOLO still sees something at that place, so growing
           smoke is not silenced by its own memory
Two additions (K29), both chosen on the tuning sites:
  weak boxes    boxes under 0.15 never start an alarm, but they are remembered (from WEAK_MEMORY)
                and they keep a running alarm on (from WEAK_HOLD)
  pixel change  an alarm starts only when the inside of the box changed at least PIXEL_RATIO times
                as much as its surroundings since the last frames (src/motion.py)
The first MEMORY_FRAMES frames only fill the memory. They are left out for every method.

FIgLib has no boxes, so after ignition any alarm counts as a detection, also one on a hill. A
stricter count checks how much that matters (new_places): there only alarms at places where YOLO
had reported nothing before the fire count.

Measured on FIgLib only: its 40 minutes before and after ignition are the only real sequences
in our data. The smoke-free Pyro-SDIS images are single frames, there is nothing to remember.

Tuning: the FIgLib sites are split into two halves (sorted by name, every second one). Every
threshold is chosen on the tuning half and the result is read on the other half. The rule was
added after the first test results were known; the report has to say so. Two settings:
  as_yolo   as many sequences with a false alarm as the tuned YOLO has on the tuning sites
  budget    at most BUDGET of the sequences with a false alarm; YOLO gets its own threshold for
            this too, so the methods are compared at the same number of false alarms

Compared methods:
  yolo_tuned   an alarm on every box with confidence >= the threshold tuned on lgbm_train
  yolo_hold    the same, and a running alarm is held (what holding alone does)
  memory       the novelty rule without holding
  memory_hold  novelty and holding: the final system (FINAL, DESIGN.md K32)
  memory_weak  the same with weak boxes
  memory_full  weak boxes and pixel change; helped the first YOLO, no clear gain with the 1024 px one

Writes metrics/memory_table.csv, metrics/memory_ci.csv, metrics/memory_new_places.csv,
metrics/memory_curve.csv, metrics/memory.json, figures/memory_curve.png and figures/memory_timeline.png.
"""
import argparse
import json

import cv2
import numpy as np
import pandas as pd

from config import (DATA_DIR, FEATURES_DIR, FIGURES_DIR, METRICS_DIR, RANDOM_SEED, YOLO_CONF_THRESHOLD, YOLO_IMG_SIZE,
                    YOLO_IOU_NMS)
from evaluate import seconds_from_ignition
from motion import pixel_change, registration_gray, shift_between
from yolo_detector import BEST_WEIGHTS, load_manifest

MEMORY_FRAMES = 3      # FIgLib frames are about 4 minutes apart, so the memory is about 12 minutes
THRESHOLD_GRID = np.round(np.arange(0.01, 0.81, 0.01), 2)
WITHIN_MIN = (5, 10, 20, 40)
TUNING, HELD_OUT = "tuning", "held_out"
METHODS = ("yolo_tuned", "yolo_hold", "memory", "memory_hold", "memory_weak", "memory_full")
WEAK_METHODS = ("memory_weak", "memory_full")      # these read the table with the weak boxes
FINAL = "memory_hold"
WEAK_CONF, WEAK_MEMORY, WEAK_HOLD = 0.05, 0.05, 0.10
PIXEL_RATIO = 1.2
BUDGET = 0.10
WEAK_FILE = "figlib_memory.csv"
METRICS = ("false_frames", "false_sequences", "smoke_frames") + tuple(f"found_{m}min" for m in WITHIN_MIN)


# --- sequences -------------------------------------------------------------------------------------

def figlib_frames(images):
    """FIgLib frames in time order: sequence, minute from ignition, position and site half."""
    f = images[images["source"] == "figlib"].copy()
    f["sequence"] = f["image_name"].str.split("/").str[0]
    f["minute"] = f["image_name"].map(seconds_from_ignition).astype(float) / 60
    f = f.sort_values(["sequence", "minute"], kind="mergesort").reset_index(drop=True)
    f["position"] = f.groupby("sequence").cumcount()
    f["half"] = f["group"].map(site_halves(f["group"]))
    return f[["rel_path", "group", "half", "sequence", "minute", "position", "has_smoke"]]


def site_halves(groups):
    """{site: half}. Sites are sorted by name and take turns, so the split needs no random draw."""
    return {site: TUNING if i % 2 == 0 else HELD_OUT for i, site in enumerate(sorted(set(groups)))}


def overlapping(box, boxes):
    """True for every box that shares any area with `box`."""
    return ((boxes[:, 0] < box[2]) & (boxes[:, 2] > box[0]) & (boxes[:, 1] < box[3]) & (boxes[:, 3] > box[1]))


def add_memory(candidates, frames, score="yolo_conf", n_frames=MEMORY_FRAMES, hold_from=0.0):
    """Candidates of the sequences with `memory`, `novelty` and `before` (row numbers of the
    candidates at the same place in the previous frame, needed for holding an alarm; empty for a
    box weaker than hold_from, which cannot keep an alarm on)."""
    keep = ["rel_path", "x1", "y1", "x2", "y2", score] + [c for c in ("pixel_change",) if c in candidates]
    t = candidates[keep].merge(frames[["rel_path", "sequence", "position"]], on="rel_path")
    t = t.sort_values(["sequence", "position"], kind="mergesort").reset_index(drop=True)
    boxes, scores = t[["x1", "y1", "x2", "y2"]].to_numpy(dtype=float), t[score].to_numpy(dtype=float)
    memory, before = np.zeros(len(t)), [np.zeros(0, dtype=int)] * len(t)
    for _, rows in t.groupby("sequence").indices.items():
        position = t["position"].to_numpy()[rows]
        for i, p in zip(rows, position):
            old = rows[(position < p) & (position >= p - n_frames)]
            old = old[overlapping(boxes[i], boxes[old])]
            if len(old):
                memory[i] = scores[old].max()
            if scores[i] >= hold_from:
                before[i] = old[t["position"].to_numpy()[old] == p - 1]
    return t.assign(memory=memory, novelty=scores - memory, before=before)


def hold_alarms(start, before):
    """An alarm that is on at a place stays on while a candidate is still there.

    Rows are in time order, so every row in `before` has already been decided.
    """
    on = np.array(start, dtype=bool)
    for i in range(len(on)):
        if not on[i] and len(before[i]):
            on[i] = on[before[i]].any()
    return on


def decide(table, method, threshold, score="yolo_conf", n_frames=MEMORY_FRAMES):
    """True for the candidates that are an alarm under `method`; none during the first frames."""
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}")
    value = table["novelty"] if method.startswith("memory") else table[score]
    start = (value >= threshold).to_numpy() & (table["position"] >= n_frames).to_numpy()
    if method in WEAK_METHODS:
        start &= (table[score] >= YOLO_CONF_THRESHOLD).to_numpy()
    if method == "memory_full":
        start &= (table["pixel_change"] >= PIXEL_RATIO).to_numpy()
    return start if method in ("yolo_tuned", "memory") else hold_alarms(start, table["before"].tolist())


# --- weak boxes and pixel change (needs the frames and the YOLO weights) ------------------------------

def boxes_with_change(frames, model):
    """One list of box rows per frame of a single sequence, in time order.

    frames yields (rel_path, image). Boxes that may start an alarm (confidence >= 0.15) get their
    pixel change against the last MEMORY_FRAMES frames. The demo uses this generator as well.
    """
    past = []        # (frame, registration image) of the last MEMORY_FRAMES frames
    for rel_path, img in frames:
        boxes = model.predict(source=img, conf=WEAK_CONF, iou=YOLO_IOU_NMS, imgsz=YOLO_IMG_SIZE, verbose=False)[0].boxes
        gray, usable = registration_gray(img), [(o, g) for o, g in past if o.shape == img.shape]
        shifts, rows = None, []
        for box, conf in zip(boxes.xyxy.cpu().numpy().tolist(), boxes.conf.cpu().numpy().tolist()):
            change = np.nan
            if conf >= YOLO_CONF_THRESHOLD and usable:
                shifts = shifts or [shift_between(gray, g, img.shape) for _, g in usable]
                change = pixel_change(img, [o for o, _ in usable], box, shifts)
            rows.append({"rel_path": rel_path, "x1": box[0], "y1": box[1], "x2": box[2], "y2": box[3],
                         "yolo_conf": float(conf), "pixel_change": change})
        past = (past + [(img, gray)])[-MEMORY_FRAMES:]
        yield rows


def read_frame(rel_path):
    img = cv2.imread(str(DATA_DIR / rel_path))
    if img is None:
        raise FileNotFoundError(f"cannot read {DATA_DIR / rel_path}")
    return img


def collect(model=None):
    """Run YOLO at WEAK_CONF on the FIgLib frames and measure the pixel change of every box that
    may start an alarm. Writes features/figlib_memory.csv."""
    from tqdm import tqdm
    if model is None:
        from ultralytics import YOLO
        model = YOLO(str(BEST_WEIGHTS))
    frames, rows = figlib_frames(load_manifest("test")), []
    for _, sequence in tqdm(frames.groupby("sequence"), desc="Weak boxes and pixel change"):
        for found in boxes_with_change(((p, read_frame(p)) for p in sequence["rel_path"]), model):
            rows += found
    out = pd.DataFrame(rows, columns=["rel_path", "x1", "y1", "x2", "y2", "yolo_conf", "pixel_change"])
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(FEATURES_DIR / WEAK_FILE, index=False)
    print(f"{len(out)} boxes, {int((out['yolo_conf'] >= YOLO_CONF_THRESHOLD).sum())} of them can start an alarm -> {FEATURES_DIR / WEAK_FILE}")
    return out


def build_tables(frames, candidates, weak=None):
    """{"strong": boxes from 0.15 on, "weak": all boxes with their pixel change} with their memory."""
    tables = {"strong": add_memory(candidates, frames)}
    if weak is not None:
        tables["weak"] = add_memory(weak[weak["yolo_conf"] >= WEAK_MEMORY], frames, hold_from=WEAK_HOLD)
    return tables


def table_for(tables, method):
    return tables["weak" if method in WEAK_METHODS else "strong"]


# --- measuring -------------------------------------------------------------------------------------

def per_sequence(frames, table, on, n_frames=MEMORY_FRAMES):
    """One row per sequence with the counts behind every metric."""
    f = frames.assign(alarm=frames["rel_path"].isin(set(table.loc[on, "rel_path"])))
    f = f[f["position"] >= n_frames]
    smoke = f["has_smoke"].astype(bool)
    quiet, after = f[~smoke], f[smoke]
    out = pd.DataFrame(index=pd.Index(sorted(frames["sequence"].unique()), name="sequence"))
    out["group"] = frames.groupby("sequence")["group"].first()
    out["quiet_frames"] = quiet.groupby("sequence").size()
    out["false_frames"] = quiet.groupby("sequence")["alarm"].sum()
    out["after_frames"] = after.groupby("sequence").size()
    out["smoke_frames"] = after.groupby("sequence")["alarm"].sum()
    out["first_alarm"] = after[after["alarm"]].groupby("sequence")["minute"].min()
    counts = [c for c in out if c not in ("group", "first_alarm")]
    out[counts] = out[counts].fillna(0).astype(int)
    out["quiet"] = (out["quiet_frames"] > 0).astype(int)
    out["false_sequences"] = (out["false_frames"] > 0).astype(int)
    for m in WITHIN_MIN:
        out[f"found_{m}min"] = (out["first_alarm"] <= m).astype(int)
    out["fires"] = (out["after_frames"] > 0).astype(int)
    return out


SHARE_OF = {"false_frames": "quiet_frames", "false_sequences": "quiet", "smoke_frames": "after_frames",
            **{f"found_{m}min": "fires" for m in WITHIN_MIN}}


def shares(counts):
    """Metrics from summed counts (a Series, or a dict of arrays with one value per draw)."""
    return {m: np.asarray(counts[m], dtype=float) / np.maximum(np.asarray(counts[SHARE_OF[m]], dtype=float), 1)
            for m in METRICS}


def measure(frames, table, method, threshold, half=None, **kw):
    f = frames if half is None else frames[frames["half"] == half]
    t = per_sequence(f, table, decide(table, method, threshold, **kw))
    return {k: float(v) for k, v in shares(t.drop(columns="group").sum()).items()}


def new_places(frames, table):
    """False for a box after ignition at a place where the same camera had a candidate before it.

    Such an alarm may point at a hill, so the strict count leaves it out. It can only lose real
    smoke in front of an old false place; every method is counted in the same way.
    """
    minute = table["rel_path"].map(frames.set_index("rel_path")["minute"]).to_numpy()
    boxes, new = table[["x1", "y1", "x2", "y2"]].to_numpy(dtype=float), np.ones(len(table), dtype=bool)
    for rows in table.groupby("sequence").indices.values():
        quiet = boxes[rows[minute[rows] < 0]]
        for i in rows[minute[rows] >= 0]:
            new[i] = not overlapping(boxes[i], quiet).any()
    return new


def choose_threshold(frames, table, method, limit, grid=THRESHOLD_GRID, **kw):
    """Lowest threshold whose share of sequences with a false alarm before ignition, on
    the tuning half, is not above `limit` (that of the tuned YOLO there): as many disturbed cameras as
    YOLO at most, and as much smoke as possible."""
    for t in grid:
        if measure(frames, table, method, float(t), TUNING, **kw)["false_sequences"] <= limit + 1e-9:
            return float(t)
    raise ValueError("no threshold in the grid keeps the false alarms under the limit")


def site_intervals(tables, baseline="yolo_tuned", draws=2000, seed=RANDOM_SEED):
    """95 % intervals of each metric and of its paired difference to the baseline; whole sites
    are drawn with replacement (the cluster bootstrap of uncertainty.py)."""
    cols = sorted(set(METRICS) | set(SHARE_OF.values()))
    by_site = {m: t.groupby("group")[cols].sum() for m, t in tables.items()}
    n = len(by_site[baseline])
    weights = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=draws)
    drawn = {m: shares({c: weights @ t[c].to_numpy(dtype=float) for c in cols}) for m, t in by_site.items()}
    point = {m: shares(t.sum()) for m, t in by_site.items()}
    rows = []
    for m in tables:
        for k in METRICS:
            low, high = np.percentile(drawn[m][k], [2.5, 97.5])
            row = {"method": m, "metric": k, "value": float(point[m][k]), "low": low, "high": high}
            if m != baseline:
                d_low, d_high = np.percentile(drawn[m][k] - drawn[baseline][k], [2.5, 97.5])
                row.update(diff=float(point[m][k] - point[baseline][k]), diff_low=d_low, diff_high=d_high,
                           clear=bool(d_low > 0 or d_high < 0))
            rows.append(row)
    return pd.DataFrame(rows)


# --- figures ---------------------------------------------------------------------------------------

CURVES = (("yolo_tuned", "YOLO alone", "#257de0", "-"), ("memory_hold", "YOLO + camera memory", "#6a4ce2", "-."),
          ("memory_full", "+ weak boxes and pixel change", "#f47230", "-"))


def plot_curve(curve, chosen, path):
    """Fires found within 10 minutes against the two false-alarm rates, held-out sites."""
    from plots import LEGEND, INK, _figure
    fig, axes = _figure(9.6, 4.2, 2)
    for ax, (column, label) in zip(axes, (("false_frames", "Frames before ignition with a false alarm"),
                                          ("false_sequences", "Sequences with a false alarm before ignition"))):
        for method, name, colour, style in CURVES:
            c = curve[curve["method"] == method].sort_values("threshold")
            if c.empty:
                continue
            ax.plot(c[column], c["found_10min"], style, color=colour, linewidth=2, label=name)
            if method in chosen:
                ax.plot(chosen[method][column], chosen[method]["found_10min"], "o", color=colour, markersize=9,
                        markeredgecolor="#ffffff", markeredgewidth=2)
        ax.set_xlim(0, 0.45)
        ax.set_ylim(0, 1)
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        ax.set_xlabel(label)
    axes[0].set_ylabel("Fires found within 10 minutes")
    axes[0].legend(loc="lower right", **LEGEND)
    fig.suptitle("FIgLib, held-out sites. Dots: thresholds fixed before looking at these sites", fontsize=11, color=INK)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    print(f"figure -> {path}")


def plot_timeline(frames, decisions, path):
    """decisions: {title: paths of the frames with an alarm}. Every held-out sequence as one row, every frame with an alarm as one mark. Red marks (before
    ignition) are all false. Rows are ordered by the false alarms of the first method."""
    from plots import INK, INK_2, _figure
    f = frames[(frames["half"] == HELD_OUT) & (frames["position"] >= MEMORY_FRAMES)]
    alarms = {name: set(paths) for name, paths in decisions.items()}
    first = next(iter(alarms))
    order = (f.assign(a=f["rel_path"].isin(alarms[first]) & ~f["has_smoke"].astype(bool))
             .groupby("sequence")["a"].sum().sort_values(kind="mergesort").index)
    row_of = {s: i for i, s in enumerate(order)}
    fig, axes = _figure(max(9.6, 4.4 * len(alarms)), 5.4, len(alarms))
    for ax, (name, kept) in zip(axes, alarms.items()):
        a = f[f["rel_path"].isin(kept)]
        smoke = a["has_smoke"].astype(bool)
        for part, colour in ((a[~smoke], "#e5484d"), (a[smoke], "#257de0")):
            ax.scatter(part["minute"], part["sequence"].map(row_of), s=9, marker="s", color=colour, linewidths=0)
        ax.axvline(0, color=INK, linewidth=1)
        ax.set_title(f"{name}\n{a.loc[~smoke, 'rel_path'].nunique()} false alarms, {a.loc[smoke, 'rel_path'].nunique()} alarms after ignition",
                     fontsize=10, color=INK)
        ax.set_xlabel("Minutes from ignition")
        ax.set_xlim(-42, 42)
        ax.set_ylim(-1, len(order))
        ax.set_yticks([])
        ax.grid(False)
    axes[0].set_ylabel(f"{len(order)} fires, one row each", color=INK_2)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    print(f"figure -> {path}")


# --- run -------------------------------------------------------------------------------------------

def main(draws=2000):
    preds = pd.read_csv(METRICS_DIR / "test_predictions.csv")
    t_yolo = float(json.loads((METRICS_DIR / "evaluation_report.json").read_text())["yolo_threshold_tuned_on_lgbm_train"])
    frames = figlib_frames(load_manifest("test"))
    weak_path = FEATURES_DIR / WEAK_FILE
    if not weak_path.exists():
        print(f"{weak_path} is missing: run python src/memory.py --collect for the weak boxes and the pixel change")
    tables = build_tables(frames, preds[preds["source"] == "figlib"], pd.read_csv(weak_path) if weak_path.exists() else None)
    methods = [m for m in METHODS if "weak" in tables or m not in WEAK_METHODS]

    limit = measure(frames, tables["strong"], "yolo_tuned", t_yolo, TUNING)["false_sequences"]
    settings = {"as_yolo": {"yolo_tuned": t_yolo}, "budget": {}}
    for m in methods:
        for name, share in (("as_yolo", limit), ("budget", BUDGET)):
            if m not in settings[name]:
                settings[name][m] = choose_threshold(frames, table_for(tables, m), m, share)
    result = pd.DataFrame([{"half": half, "setting": name, "method": m, "threshold": t,
                            **measure(frames, table_for(tables, m), m, t, half)}
                           for half in (TUNING, HELD_OUT) for name, chosen in settings.items() for m, t in chosen.items()])
    held = frames[frames["half"] == HELD_OUT]
    parts = []
    for name, chosen in settings.items():
        counts = {m: per_sequence(held, table_for(tables, m), decide(table_for(tables, m), m, t)) for m, t in chosen.items()}
        parts.append(site_intervals(counts, draws=draws).assign(setting=name))
    ci = pd.concat(parts, ignore_index=True)
    new = {k: new_places(frames, t) for k, t in tables.items()}
    strict = []
    for name, chosen in settings.items():
        counts = {}
        for m, t in chosen.items():
            table, key = table_for(tables, m), "weak" if m in WEAK_METHODS else "strong"
            counts[m] = per_sequence(held, table, decide(table, m, t) & new[key])
        strict.append(site_intervals(counts, draws=draws).assign(setting=name))
    strict = pd.concat(strict, ignore_index=True)
    strict = strict[strict["metric"].str.startswith("found")]
    curve = pd.DataFrame([{"method": m, "threshold": float(t), **measure(frames, table_for(tables, m), m, float(t), HELD_OUT)}
                          for m, *_ in CURVES if m in methods for t in THRESHOLD_GRID])

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    result.round(4).to_csv(METRICS_DIR / "memory_table.csv", index=False)
    ci.round(4).to_csv(METRICS_DIR / "memory_ci.csv", index=False)
    strict.round(4).to_csv(METRICS_DIR / "memory_new_places.csv", index=False)
    curve.round(4).to_csv(METRICS_DIR / "memory_curve.csv", index=False)
    info = {"memory_frames": MEMORY_FRAMES, "final": FINAL, "thresholds": settings, "budget": BUDGET,
            "weak": {"conf": WEAK_CONF, "memory_from": WEAK_MEMORY, "hold_from": WEAK_HOLD}, "pixel_ratio": PIXEL_RATIO,
            "rule": "lowest threshold on the tuning sites whose share of sequences with a false alarm stays within "
                    "that of yolo_tuned (as_yolo) or within the budget",
            "sites": frames.groupby("half")["group"].nunique().to_dict(),
            "sequences": frames.groupby("half")["sequence"].nunique().to_dict(),
            "quiet_frames": {h: int(((g["position"] >= MEMORY_FRAMES) & ~g["has_smoke"].astype(bool)).sum())
                             for h, g in frames.groupby("half")}}
    (METRICS_DIR / "memory.json").write_text(json.dumps(info, indent=2))
    print(f"FIgLib sites {info['sites']}, sequences {info['sequences']}; the first {MEMORY_FRAMES} frames of each only fill the memory")
    print(result.round(3).to_string(index=False))
    print("\nHeld-out sites, difference to YOLO in the same setting, 95 % intervals over whole sites:")
    print(ci[ci["method"] != "yolo_tuned"][["setting", "method", "metric", "value", "diff", "diff_low", "diff_high", "clear"]]
          .round(3).to_string(index=False))

    print("\nStrict count: only alarms at places without any candidate before the fire:")
    print(strict[strict["method"].isin(["yolo_tuned", FINAL])][["setting", "method", "metric", "value", "diff", "diff_low", "diff_high", "clear"]]
          .round(3).to_string(index=False))

    at = result[result["half"] == HELD_OUT].set_index(["setting", "method"]).to_dict("index")
    plot_curve(curve, {m: at[("budget", m)] for m, *_ in CURVES if m in methods}, FIGURES_DIR / "memory_curve.png")

    def alarms(name, m):
        t = table_for(tables, m)
        return t.loc[decide(t, m, settings[name][m]), "rel_path"]
    plot_timeline(frames, {f"YOLO alone, confidence >= {t_yolo:.2f}": alarms("as_yolo", "yolo_tuned"),
                           f"YOLO alone, confidence >= {settings['budget']['yolo_tuned']:.2f}": alarms("budget", "yolo_tuned"),
                           "Our system, same false-alarm budget": alarms("budget", FINAL)}, FIGURES_DIR / "memory_timeline.png")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--collect", action="store_true", help="run YOLO on the FIgLib frames first (weak boxes, pixel change)")
    parser.add_argument("--draws", type=int, default=2000, help="bootstrap draws for the intervals")
    args = parser.parse_args()
    if args.collect:
        collect()
    else:
        main(args.draws)
