"""Where the final system fails on the test split (issue #23, report section 6.2).

    python src/failures.py          # 12 false alarms, 6 + 6 missed plumes
    python src/failures.py --n 12

Uses the final decision (the cascade, or the fallback of visualize.load_bundle) on
metrics/test_predictions.csv. Writes:
  figures/failures_false_alarms.png, figures/failures_missed.png
  metrics/failure_cases.csv      one row per picture; `category` and `note` are filled in BY HAND
                                 and survive a rerun as long as the case is picked again
  metrics/failure_summary.json   how many errors of each kind there are in the whole test split

Two questions the summary answers:
  * Missed plumes: did YOLO never propose the box (Stage 1), or did we reject it (Stage 2)?
  * False positives: is the box on a smoke-free image, elsewhere on a smoke image, loosely on
    the real plume (0 < IoU < 0.30), or a second box on a plume already found? The last two are
    localisation errors, not clouds taken for smoke.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from boxes import load_gt_boxes
from config import (DATA_DIR, FIGURES_DIR, IOU_MATCH_THRESHOLD, METRICS_DIR, RANDOM_SEED, SMALL_BOX_AREA_FRAC)
from evaluate import gt_boxes, iou_matrix
from visualize import FONT, GREY, RED, WHITE, YELLOW, _tile, context_window, decide, draw_boxes, load_bundle
from yolo_detector import load_manifest

CATEGORIES = ("low_cloud", "fog_haze", "dust", "sun_glare", "small_distant", "low_light", "label_issue", "other")
FALSE_POSITIVE_KINDS = ("smoke_free_image", "elsewhere_on_smoke_image", "loose_on_smoke", "duplicate")
MISSED_KINDS = ("missed_yolo", "missed_verifier", "missed_merged")
CASE_KEY = ["type", "rel_path", "x1", "y1"]


# --- counting ------------------------------------------------------------------------------------

def load_decisions(bundle=None):
    """test_predictions.csv with the final decision: columns prob, accepted, score."""
    preds = pd.read_csv(METRICS_DIR / "test_predictions.csv")
    bundle = bundle or load_bundle()
    prob = preds[f"prob_{bundle['tag']}"].to_numpy(dtype=float)
    preds = preds.assign(prob=prob, accepted=decide(preds["yolo_conf"], prob, bundle))
    # the order used for matching: YOLO confidence for the cascade, probability otherwise (as evaluate.py)
    return preds.assign(score=preds["yolo_conf"] if bundle.get("cascade") else prob), bundle


def box_outcomes(preds, keep):
    """Outcome of every candidate and every ground-truth box when the boxes in `keep` are kept.

    Matching is the one of evaluate.detection_counts: per image, by descending `score`, one to
    one, IoU >= 0.30. Returns (kinds, gt_rows): kinds has one string per row of preds ("tp", one
    of FALSE_POSITIVE_KINDS, "rejected", or "unlabelled" for smoke frames without boxes); gt_rows
    lists the ground-truth boxes of the images that have candidates, with their fate.
    """
    keep = np.asarray(keep, dtype=bool)
    kinds = np.where(keep, "", "rejected").astype(object)
    order = preds.reset_index(drop=True).sort_values(["rel_path", "score"], ascending=[True, False], kind="mergesort")
    gt_rows = []
    for rel_path, part in order.groupby("rel_path", sort=False):
        idx, first = part.index.to_numpy(), part.iloc[0]
        if not first["has_boxes"]:
            kinds[idx[keep[idx]]] = "unlabelled" if first["has_smoke"] else "smoke_free_image"
            continue
        gt = gt_boxes(first["label_rel_path"], first["img_w"], first["img_h"])
        if not gt:
            kinds[idx[keep[idx]]] = "smoke_free_image"
            continue
        ious = iou_matrix(part[["x1", "y1", "x2", "y2"]].to_numpy(dtype=float), np.asarray(gt, dtype=float))
        matched = np.zeros(len(gt), dtype=bool)
        for i, row in zip(idx, ious):
            if not keep[i]:
                continue
            free = np.where(matched, -1.0, row)
            best = int(np.argmax(free))
            if free[best] > 0 and free[best] >= IOU_MATCH_THRESHOLD:
                matched[best] = True
                kinds[i] = "tp"
            elif row.max() >= IOU_MATCH_THRESHOLD:
                kinds[i] = "duplicate"
            else:
                kinds[i] = "loose_on_smoke" if row.max() > 0 else "elsewhere_on_smoke_image"
        kept_here = keep[idx]
        for j, box in enumerate(gt):
            proposed = ious[:, j] >= IOU_MATCH_THRESHOLD
            fate = ("found" if matched[j] else "missed_yolo" if not proposed.any()
                    else "missed_merged" if (proposed & kept_here).any() else "missed_verifier")
            gt_rows.append({"rel_path": rel_path, "group": first["group"], "fate": fate, "x1": box[0], "y1": box[1],
                            "x2": box[2], "y2": box[3], "img_w": first["img_w"], "img_h": first["img_h"],
                            "best_prob": float(part["prob"].to_numpy()[proposed].max()) if proposed.any() else np.nan,
                            "best_conf": float(part["yolo_conf"].to_numpy()[proposed].max()) if proposed.any() else np.nan})
    return kinds, pd.DataFrame(gt_rows)


def ground_truth_fates(preds, keep, images):
    """Every ground-truth box of the test split; images YOLO proposed nothing for are added as missed_yolo.

    Those images have no size in the predictions, so their boxes come in relative units (img_w = img_h = 1).
    """
    _, rows = box_outcomes(preds, keep)
    silent = images[images["has_boxes"] & ~images["rel_path"].isin(preds["rel_path"])]
    extra = [{"rel_path": r.rel_path, "group": r.group, "fate": "missed_yolo", "x1": b[0], "y1": b[1], "x2": b[2],
              "y2": b[3], "img_w": 1, "img_h": 1, "best_prob": np.nan, "best_conf": np.nan}
             for r in silent.itertuples(index=False) for b in load_gt_boxes(DATA_DIR / r.label_rel_path, 1, 1)]
    out = pd.concat([rows, pd.DataFrame(extra, columns=rows.columns if len(rows) else None)], ignore_index=True)
    out["area_frac"] = (out["x2"] - out["x1"]) * (out["y2"] - out["y1"]) / (out["img_w"] * out["img_h"])
    return out


def summarize(kinds, fates):
    kinds = pd.Series(kinds)
    fp = {k: int((kinds == k).sum()) for k in FALSE_POSITIVE_KINDS}
    missed = {k: int((fates["fate"] == k).sum()) for k in MISSED_KINDS}
    small = fates["area_frac"] < SMALL_BOX_AREA_FRAC
    return {"TP": int((kinds == "tp").sum()), "FP": sum(fp.values()), "FN": sum(missed.values()),
            "false_positives": fp, "missed": missed,
            "missed_yolo_small": int((small & (fates["fate"] == "missed_yolo")).sum()),
            "small_boxes": int(small.sum()), "gt_boxes": int(len(fates))}


# --- picking cases ----------------------------------------------------------------------------------

def take_diverse(table, n, per_group=2):
    """First n rows with one row per image and at most per_group per tower or site; if that is
    not enough, the tower limit is dropped (one per image stays)."""
    once = table.drop_duplicates("rel_path")
    spread = once[once.groupby("group").cumcount() < per_group]
    rest = once.drop(spread.index)
    return pd.concat([spread, rest]).head(n)


def pick_cases(preds, kinds, fates, n=12, seed=RANDOM_SEED):
    """n false alarms (most certain first), n/2 plumes we rejected (closest calls last), n/2 YOLO never proposed."""
    kinds = np.asarray(kinds)
    fp = preds[np.isin(kinds, ("smoke_free_image", "elsewhere_on_smoke_image"))]
    fp = fp.assign(certainty=np.fmax(fp["yolo_conf"], fp["prob"])).sort_values("certainty", ascending=False, kind="mergesort")
    cols = ["rel_path", "group", "x1", "y1", "x2", "y2", "yolo_conf", "prob", "img_w", "img_h"]
    fates = fates.rename(columns={"best_conf": "yolo_conf", "best_prob": "prob"})
    rejected = fates[fates["fate"] == "missed_verifier"].sort_values("prob", kind="mergesort")
    unseen = fates[fates["fate"] == "missed_yolo"].sort_values(["rel_path", "x1"])
    unseen = unseen.iloc[np.random.default_rng(seed).permutation(len(unseen))]
    parts = [take_diverse(fp, n)[cols].assign(type="false_alarm"),
             take_diverse(rejected, n // 2)[cols].assign(type="missed_verifier"),
             take_diverse(unseen, n - n // 2)[cols].assign(type="missed_yolo")]
    return pd.concat(parts, ignore_index=True)


def keep_hand_labels(cases, path):
    """Carry `category` and `note` over from an earlier failure_cases.csv for cases picked again."""
    cases = cases.assign(category="", note="")
    if not Path(path).exists():
        return cases
    old = pd.read_csv(path, keep_default_na=False).set_index(CASE_KEY)
    for i, row in cases.iterrows():
        key = (row["type"], row["rel_path"], round(row["x1"], 1), round(row["y1"], 1))
        if key in old.index:
            cases.loc[i, ["category", "note"]] = old.loc[[key]].iloc[0][["category", "note"]].astype(str).to_numpy()
    return cases


# --- pictures -----------------------------------------------------------------------------------------

def case_tile(img, case, number, size=(420, 300)):
    """The box in its surroundings, with the camera, date and scores."""
    sx, sy = (img.shape[1] / case["img_w"], img.shape[0] / case["img_h"])
    box = (case["x1"] * sx, case["y1"] * sy, case["x2"] * sx, case["y2"] * sy)
    wx1, wy1, wx2, wy2 = context_window(img.shape, box, pad=1.5, min_size=220)
    colour = RED if case["type"] == "false_alarm" else YELLOW
    crop = draw_boxes(img[wy1:wy2, wx1:wx2], [(box[0] - wx1, box[1] - wy1, box[2] - wx1, box[3] - wy1)], colour, thickness=2)
    parts = Path(case["rel_path"]).parts
    name = parts[-2] if "figlib" in case["rel_path"] else Path(parts[-1]).stem
    tile = _tile(crop, size, f"{number}  {name}"[:46])
    scores = "never proposed by YOLO" if case["type"] == "missed_yolo" else (
        f"YOLO {case['yolo_conf']:.2f}" + ("" if np.isnan(case["prob"]) else f"   verifier {case['prob']:.2f}"))
    bar = np.full((28, size[0], 3), GREY, dtype=np.uint8)
    cv2.putText(bar, scores, (8, 20), FONT, 0.55, WHITE, 1, cv2.LINE_AA)
    return np.vstack([tile, bar])


def gallery(cases, columns=4):
    tiles = []
    for number, case in zip(cases["number"], cases.to_dict("records")):
        img = cv2.imread(str(DATA_DIR / case["rel_path"]))
        if img is None:
            print(f"unreadable: {case['rel_path']}")
            continue
        tiles.append(case_tile(img, case, number))
    if not tiles:
        return None
    while len(tiles) % columns:
        tiles.append(np.full_like(tiles[0], 255))
    gap = np.full((tiles[0].shape[0], 6, 3), 255, dtype=np.uint8)
    rows = []
    for i in range(0, len(tiles), columns):
        row = [t for tile in tiles[i:i + columns] for t in (tile, gap)][:-1]
        rows += [np.hstack(row), np.full((6, sum(t.shape[1] for t in row), 3), 255, dtype=np.uint8)]
    return np.vstack(rows[:-1])


def main(n=12):
    preds, bundle = load_decisions()
    kinds, _ = box_outcomes(preds, preds["accepted"])
    fates = ground_truth_fates(preds, preds["accepted"], load_manifest("test"))
    summary = summarize(kinds, fates)
    summary["decision"] = {"verifier": bundle["tag"], "cascade": bundle.get("cascade")}
    (METRICS_DIR / "failure_summary.json").write_text(json.dumps(summary, indent=2))

    csv_path = METRICS_DIR / "failure_cases.csv"
    cases = keep_hand_labels(pick_cases(preds, kinds, fates, n), csv_path)
    cases.insert(0, "number", range(1, len(cases) + 1))
    cases[["x1", "y1", "x2", "y2"]] = cases[["x1", "y1", "x2", "y2"]].astype(float)
    out = cases.copy()
    out[["x1", "y1"]] = out[["x1", "y1"]].round(1)
    out.to_csv(csv_path, index=False)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for name, part in (("false_alarms", cases[cases["type"] == "false_alarm"]), ("missed", cases[cases["type"] != "false_alarm"])):
        picture = gallery(part)
        if picture is not None:
            path = FIGURES_DIR / f"failures_{name}.png"
            cv2.imwrite(str(path), picture)
            print(f"figure -> {path}")

    fp, missed = summary["false_positives"], summary["missed"]
    print(f"\nMissed plumes: {summary['FN']} of {summary['gt_boxes']}")
    print(f"  never proposed by YOLO (Stage 1): {missed['missed_yolo']}, of which small boxes: {summary['missed_yolo_small']}")
    print(f"  proposed, then rejected (Stage 2): {missed['missed_verifier']}")
    if missed["missed_merged"]:
        print(f"  covered by a box already matched to another plume: {missed['missed_merged']}")
    print(f"False positives: {summary['FP']}")
    print(f"  on smoke-free images: {fp['smoke_free_image']}")
    print(f"  elsewhere on a smoke image: {fp['elsewhere_on_smoke_image']}")
    print(f"  loosely on the real plume (0 < IoU < {IOU_MATCH_THRESHOLD}): {fp['loose_on_smoke']}")
    print(f"  second box on a plume already found: {fp['duplicate']}")
    empty = int((cases["category"] == "").sum())
    print(f"\n{csv_path}: {empty} of {len(cases)} cases still need a category by hand. Options: {', '.join(CATEGORIES)}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=12, help="false alarms to show; the same number of missed plumes")
    main(parser.parse_args().n)
