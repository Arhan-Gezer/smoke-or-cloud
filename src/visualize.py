"""Figures for the report (section 6.2) and the functions the live demo uses (issue #22).

    python src/visualize.py --predictions 12        # test images, YOLO vs YOLO + verifier
    python src/visualize.py --dip-panel-auto 4      # DIP steps for smoke and false-alarm boxes
    python src/visualize.py --dip-panel <rel_path> --box x1 y1 x2 y2

Colours (BGR): ground truth yellow, accepted as smoke green, rejected red, YOLO alarm blue.
The verifier side uses the main verifier and the cascade from models/main_verifier.json
(train_lgbm.py --ablation); without that file it falls back to lgbm_with_conf and its threshold.
ultralytics is imported inside functions, so this module and its tests run without YOLO.
"""
import argparse
import importlib
import json
import pickle
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from boxes import load_gt_boxes
from config import (DATA_DIR, FIGURES_DIR, METRICS_DIR, MODELS_DIR, RANDOM_SEED, YOLO_CONF_THRESHOLD,
                    YOLO_IMG_SIZE, YOLO_IOU_NMS)
from dip_features import extract_roi_dip_features
from evaluate import cascade_keep
from features.common import dark_channel
from preprocess import apply_clahe

YELLOW, GREEN, RED, BLUE = (0, 215, 255), (60, 180, 75), (40, 40, 220), (230, 140, 40)
WHITE, BLACK, GREY = (255, 255, 255), (20, 20, 20), (60, 60, 60)
FONT = cv2.FONT_HERSHEY_SIMPLEX
MAIN_VERIFIER_FILE = "main_verifier.json"


# --- drawing ---------------------------------------------------------------------------------

def _text_scale(width):
    """Font scale so that text is about 20 px tall on a 1280 px wide image."""
    return 0.75 * max(width, 320) / 1280


def put_label(img, text, x, y, color):
    """Text on a filled box whose bottom-left corner is (x, y); drawn in place."""
    scale = _text_scale(img.shape[1])
    thick = max(1, int(round(scale * 2)))
    (tw, th), base = cv2.getTextSize(text, FONT, scale, thick)
    x = int(np.clip(x, 0, max(0, img.shape[1] - tw - 6)))
    y = int(max(th + base + 4, y))
    cv2.rectangle(img, (x, y - th - base - 4), (x + tw + 6, y), color, -1)
    ink = BLACK if sum(color) > 450 else WHITE
    cv2.putText(img, text, (x + 3, y - base - 2), FONT, scale, ink, thick, cv2.LINE_AA)


def draw_boxes(img_bgr, boxes, color, labels=None, thickness=None):
    """Copy of the image with the boxes drawn; line width grows with the image width."""
    out = img_bgr.copy()
    thick = thickness or max(2, int(round(img_bgr.shape[1] / 450)))
    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = (int(round(v)) for v in box[:4])
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thick)
        if labels is not None and labels[i]:
            put_label(out, labels[i], x1, y1 - thick, color)
    return out


def title_bar(img_bgr, text, color=GREY):
    """The image with a bar on top carrying a title."""
    scale = _text_scale(img_bgr.shape[1])
    height = int(round(46 * scale / 0.75))
    bar = np.full((height, img_bgr.shape[1], 3), color, dtype=np.uint8)
    cv2.putText(bar, text, (12, int(height * 0.7)), FONT, scale * 1.1, WHITE, max(1, int(round(scale * 2))),
                cv2.LINE_AA)
    return np.vstack([bar, img_bgr])


def legend_bar(width, items, text_width=None):
    """A strip with coloured squares and their meaning: items = [(color, text), ...].

    text_width: the image width the text size follows (default: the strip width).
    """
    scale = _text_scale(text_width or width)
    height = int(round(40 * scale / 0.75))
    bar = np.full((height, width, 3), 250, dtype=np.uint8)
    x = 12
    for color, text in items:
        cv2.rectangle(bar, (x, height // 4), (x + height // 2, 3 * height // 4), color, -1)
        x += height // 2 + 8
        cv2.putText(bar, text, (x, int(height * 0.68)), FONT, scale * 0.9, BLACK, max(1, int(round(scale * 2))),
                    cv2.LINE_AA)
        x += cv2.getTextSize(text, FONT, scale * 0.9, 2)[0][0] + 28
    return bar


# --- verifier and decisions --------------------------------------------------------------------

DECISIONS = ("cascade", "equal_recall")


def load_bundle(models_dir=None, decision="cascade"):
    """The verifier the demo and the figures use: main verifier + cascade, or lgbm_with_conf.

    decision="equal_recall" drops the cascade and uses the main verifier at the threshold that
    matches the recall of the tuned YOLO on lgbm_train (K27); only this one can reject a box
    that YOLO alone would report.
    """
    models_dir = Path(models_dir or MODELS_DIR)
    main_path = models_dir / MAIN_VERIFIER_FILE
    info = json.loads(main_path.read_text()) if main_path.exists() else None
    tag = info["tag"] if info else "with_conf"
    meta = json.loads((models_dir / f"lgbm_{tag}_meta.json").read_text())
    with open(models_dir / f"lgbm_{tag}.pkl", "rb") as f:
        model = pickle.load(f)
    bundle = {"tag": tag, "model": model, "feature_cols": meta["feature_cols"], "threshold": meta["threshold"],
              "cascade": info["cascade"] if info else None, "equal_recall": info.get("equal_recall") if info else None}
    if decision == "equal_recall":
        if not bundle["equal_recall"]:
            raise ValueError("main_verifier.json has no equal_recall threshold: run python src/train_lgbm.py --ablation")
        bundle.update(cascade=None, threshold=bundle["equal_recall"]["threshold"])
    return bundle


def decide(yolo_conf, prob, bundle):
    """True where the box is accepted as smoke: the cascade if there is one, else prob >= threshold."""
    prob = np.asarray(prob, dtype=float)
    if bundle.get("cascade"):
        c = bundle["cascade"]
        return cascade_keep(yolo_conf, np.nan_to_num(prob, nan=0.0), c["t_conf"], c["t_prob"])
    return np.nan_to_num(prob, nan=0.0) >= bundle["threshold"]


def load_yolo(weights=None):
    from ultralytics import YOLO
    return YOLO(str(weights or MODELS_DIR / "yolo_best.pt"))


def predict_image(img_bgr, yolo_model, bundle):
    """The whole pipeline on one image: YOLO candidates, DIP features, verifier, decision.

    Returns one row per candidate: x1, y1, x2, y2, yolo_conf, prob, accepted. Boxes too small
    for features (under 4 px) get prob NaN and are decided on yolo_conf alone.
    """
    pred = yolo_model.predict(source=img_bgr, conf=YOLO_CONF_THRESHOLD, iou=YOLO_IOU_NMS,
                              imgsz=YOLO_IMG_SIZE, verbose=False)[0]
    if pred.boxes is None or len(pred.boxes) == 0:
        return pd.DataFrame(columns=["x1", "y1", "x2", "y2", "yolo_conf", "prob", "accepted"])
    boxes = np.asarray(pred.boxes.xyxy.cpu().numpy(), dtype=float)
    confs = np.asarray(pred.boxes.conf.cpu().numpy(), dtype=float)
    cache, rows, feats = {}, [], []
    for box, conf in zip(boxes, confs):
        f = extract_roi_dip_features(img_bgr, box.tolist(), cache)
        rows.append({"x1": box[0], "y1": box[1], "x2": box[2], "y2": box[3], "yolo_conf": float(conf)})
        feats.append(None if f is None else {**f, "yolo_conf": float(conf)})
    out = pd.DataFrame(rows)
    out["prob"] = np.nan
    ok = [i for i, f in enumerate(feats) if f is not None]
    if ok:
        X = pd.DataFrame([feats[i] for i in ok])[bundle["feature_cols"]]
        out.loc[ok, "prob"] = bundle["model"].predict_proba(X)[:, 1]
    out["accepted"] = decide(out["yolo_conf"], out["prob"], bundle)
    return out


# How each feature is named in the demo; the key is the feature name in dip_features.py
PLAIN_NAMES = {
    "yolo_conf": "YOLO confidence", "hsv_s_mean": "colour saturation", "hsv_v_mean": "brightness",
    "hsv_s_std": "saturation spread", "hsv_v_std": "brightness spread", "dark_channel_mean": "haze (dark channel)",
    "dark_channel_std": "haze variation", "trans_mean": "transmission (low = hazy)",
    "trans_std": "transmission variation", "trans_diff_ring": "transmission vs surroundings",
    "sobel_mag_mean": "edge strength", "sobel_mag_std": "edge variation",
    "laplacian_var": "sharpness (Laplacian)", "canny_density": "edge density", "glcm_contrast": "texture contrast",
    "glcm_homogeneity": "texture smoothness", "glcm_energy": "texture uniformity", "glcm_correlation": "texture correlation",
    "norm_yc": "height in the image", "aspect_ratio": "box shape", "rel_area": "box size",
    "surround_v_diff": "brightness vs surroundings", "sky_fraction": "share of sky in the box",
    "sky_fraction_ring": "share of sky around the box", "bottom_to_horizon": "distance below the horizon",
    "touches_ground": "touches the ground", "above_horizon_ratio": "share above the horizon",
    "hsv_h_cos": "hue (red-cyan)", "hsv_h_sin": "hue (yellow-blue)", "hsv_h_concentration": "how uniform the hue is",
    "lab_l_mean": "lightness", "lab_a_mean": "green-red tone", "lab_b_mean": "blue-yellow tone",
    "lab_b_std": "blue-yellow spread", "border_grad_ratio": "border sharpness", "shannon_entropy": "grey-level entropy",
    "fft_hf_ratio": "fine detail (FFT)",
    "hist_bhatta_hs": "colour difference from surroundings", "hist_chi2_gray": "brightness pattern vs surroundings",
}


def explain_candidate(img_bgr, box, yolo_conf, bundle, top=6):
    """Which features pushed the verifier's decision on one box: SHAP values in log-odds.

    Returns [(feature, value, contribution), ...], strongest first; contribution > 0 pushes
    towards smoke, < 0 towards false alarm. Empty when the box has no features or the model
    cannot explain itself.
    """
    feats = extract_roi_dip_features(img_bgr, list(box), {})
    booster = getattr(bundle["model"], "booster_", None)
    if feats is None or booster is None:
        return []
    X = pd.DataFrame([{**feats, "yolo_conf": float(yolo_conf)}])[bundle["feature_cols"]]
    contrib = np.asarray(booster.predict(X, pred_contrib=True))[0, :-1]  # last column is the base value
    order = np.argsort(-np.abs(contrib))[:top]
    return [(bundle["feature_cols"][i], float(X.iloc[0, i]), float(contrib[i])) for i in order]


# --- panels ----------------------------------------------------------------------------------------

def prediction_panel(img_bgr, cands, gt_boxes, yolo_threshold, accepted):
    """Left: tuned YOLO alone. Right: YOLO + verifier, accepted green and rejected red.

    cands: x1, y1, x2, y2, yolo_conf and prob (may be NaN); accepted: bool per candidate.
    Ground-truth boxes are yellow on both sides.
    """
    cands = cands.reset_index(drop=True)
    accepted = np.asarray(accepted, dtype=bool)
    boxes = cands[["x1", "y1", "x2", "y2"]].to_numpy(dtype=float)
    left = draw_boxes(img_bgr, gt_boxes, YELLOW)
    yolo = cands["yolo_conf"].to_numpy() >= yolo_threshold
    left = draw_boxes(left, boxes[yolo], BLUE, [f"{c:.2f}" for c in cands["yolo_conf"][yolo]])
    right = draw_boxes(img_bgr, gt_boxes, YELLOW)
    prob = cands["prob"].to_numpy(dtype=float) if "prob" in cands else np.full(len(cands), np.nan)
    text = ["smoke" if a else "rejected" for a in accepted]
    text = [t if np.isnan(p) else f"{t} {p:.2f}" for t, p in zip(text, prob)]
    right = draw_boxes(right, boxes[~accepted], RED, [t for t, a in zip(text, accepted) if not a])
    right = draw_boxes(right, boxes[accepted], GREEN, [t for t, a in zip(text, accepted) if a])
    n_alarms = int(yolo.sum())
    left = title_bar(left, f"YOLO alone (conf >= {yolo_threshold:.2f}): {n_alarms} alarm{'' if n_alarms == 1 else 's'}")
    right = title_bar(right, f"YOLO + verifier: {int(accepted.sum())} kept, {int((~accepted).sum())} rejected")
    gap = np.full((left.shape[0], max(8, img_bgr.shape[1] // 160), 3), 255, dtype=np.uint8)
    panel = np.hstack([left, gap, right])
    legend = legend_bar(panel.shape[1], [(YELLOW, "ground truth"), (BLUE, "YOLO alarm"),
                                          (GREEN, "accepted as smoke"), (RED, "rejected by verifier")],
                        text_width=img_bgr.shape[1])
    return np.vstack([panel, legend])


def context_window(img_shape, box, pad=0.75, min_size=96):
    """The box enlarged by `pad` of its size on every side (at least min_size), inside the image."""
    img_h, img_w = img_shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    px, py = max(pad * bw, (min_size - bw) / 2, 0), max(pad * bh, (min_size - bh) / 2, 0)
    wx1, wy1 = int(max(0, x1 - px)), int(max(0, y1 - py))
    wx2, wy2 = int(min(img_w, x2 + px)), int(min(img_h, y2 + py))
    return wx1, wy1, wx2, wy2


def _tile(img, size, title, box=None):
    """Resize an image (grey or colour) into a titled tile; box in the image's own pixels."""
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    w, h = size
    scale = min(w / img.shape[1], h / img.shape[0])
    resized = cv2.resize(img, (max(1, int(img.shape[1] * scale)), max(1, int(img.shape[0] * scale))),
                         interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_NEAREST)
    canvas = np.full((h, w, 3), 255, dtype=np.uint8)
    oy, ox = (h - resized.shape[0]) // 2, (w - resized.shape[1]) // 2
    canvas[oy:oy + resized.shape[0], ox:ox + resized.shape[1]] = resized
    if box is not None:
        x1, y1, x2, y2 = (int(round(v * scale)) for v in box)
        cv2.rectangle(canvas, (ox + x1, oy + y1), (ox + x2, oy + y2), YELLOW, 2)
    bar = np.full((30, w, 3), GREY, dtype=np.uint8)
    cv2.putText(bar, title, (8, 21), FONT, 0.55, WHITE, 1, cv2.LINE_AA)
    return np.vstack([bar, canvas])


def _gray_to_color(values, lo, hi):
    """A float map to an inferno-coloured uint8 image."""
    scaled = np.clip((np.asarray(values, dtype=float) - lo) / max(hi - lo, 1e-9), 0, 1)
    return cv2.applyColorMap((scaled * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)


def _optional(module_name):
    try:
        return importlib.import_module(f"features.{module_name}")
    except ImportError:
        return None


def histogram_tile(gray_box, gray_ring, size, title):
    """The two grey histograms (box filled green, ring as an orange line) behind hist_chi2_gray."""
    w, h = size
    canvas = np.full((h, w, 3), 255, dtype=np.uint8)
    box, ring = np.ravel(gray_box), np.ravel(gray_ring)
    top = max(float(box.max()), float(ring.max()), 1e-9)
    left, right, base, head = 14, w - 14, h - 30, 34
    xs = np.linspace(left, right, len(box) + 1).astype(int)
    ys = lambda hist: (base - (base - head) * hist / top).astype(int)  # noqa: E731
    for i, y in enumerate(ys(box)):
        cv2.rectangle(canvas, (xs[i], y), (xs[i + 1] - 1, base), (150, 215, 160), -1)
    line = np.repeat(ys(ring), 2)
    cv2.polylines(canvas, [np.stack([np.r_[xs[0], np.repeat(xs[1:-1], 2), xs[-1]], line], axis=1).astype(np.int32)],
                  False, (0, 110, 230), 2, cv2.LINE_AA)
    cv2.line(canvas, (left, base), (right, base), GREY, 1)
    cv2.putText(canvas, "dark", (left, h - 10), FONT, 0.45, GREY, 1, cv2.LINE_AA)
    cv2.putText(canvas, "bright", (right - 46, h - 10), FONT, 0.45, GREY, 1, cv2.LINE_AA)
    cv2.putText(canvas, "box", (left + 4, 22), FONT, 0.5, (60, 150, 80), 1, cv2.LINE_AA)
    cv2.putText(canvas, "ring around it", (left + 48, 22), FONT, 0.5, (0, 110, 230), 1, cv2.LINE_AA)
    return _tile(canvas, size, title)


def dip_panel(img_bgr, box, tile=(360, 260), columns=None):
    """Grid of the DIP steps behind the features of one candidate box.

    Tiles: input, candidate crop, HSV saturation, Sobel magnitude, dark channel, CLAHE, and,
    when their modules exist, the transmission map (features/haze.py), the sky mask with the
    horizon (features/sky.py, features/horizon.py) and the box-vs-ring grey histograms
    (features/histogram.py). Missing modules are simply skipped. By default the grid is 3 x 3
    with all nine tiles and four columns wide with fewer; the demo asks for five columns.
    """
    img_h, img_w = img_bgr.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(img_w, x2), min(img_h, y2)
    wx1, wy1, wx2, wy2 = context_window(img_bgr.shape, (x1, y1, x2, y2))
    window = img_bgr[wy1:wy2, wx1:wx2]
    inner = (x1 - wx1, y1 - wy1, x2 - wx1, y2 - wy1)
    gray = cv2.cvtColor(window, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    sobel = cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    sat = cv2.cvtColor(window, cv2.COLOR_BGR2HSV)[:, :, 1]
    tiles = [
        _tile(img_bgr, tile, "1 input + candidate", (x1, y1, x2, y2)),
        _tile(img_bgr[y1:y2, x1:x2], tile, "2 candidate crop"),
        _tile(_gray_to_color(sat, 0, 255), tile, "3 HSV saturation", inner),
        _tile(_gray_to_color(sobel, 0, float(np.percentile(sobel, 99)) or 1.0), tile, "4 Sobel magnitude", inner),
        _tile(_gray_to_color(dark_channel(window), 0, 255), tile, "5 dark channel", inner),
        _tile(apply_clahe(window), tile, "6 CLAHE (L channel)", inner),
    ]
    cache = {}
    haze = _optional("haze")
    if haze is not None and hasattr(haze, "transmission_map"):
        try:
            trans = haze.transmission_map(img_bgr)[wy1:wy2, wx1:wx2]
            tiles.append(_tile(_gray_to_color(trans, 0, 1), tile, f"{len(tiles) + 1} transmission map", inner))
        except Exception as err:  # a broken optional module must not break the figure
            print(f"transmission map skipped: {err}")
    sky, horizon = _optional("sky"), _optional("horizon")
    if sky is not None and hasattr(sky, "get_mask"):
        try:
            mask = sky.get_mask(img_bgr, cache)
            if mask is not None:
                view = img_bgr.copy()
                view[mask] = (0.55 * view[mask] + 0.45 * np.array(GREEN)).astype(np.uint8)
                profile = horizon.get_horizon(img_bgr, cache) if horizon is not None and hasattr(horizon, "get_horizon") else None
                if profile is not None:
                    pts = np.stack([np.arange(img_w), np.asarray(profile, dtype=float)], axis=1).astype(np.int32)
                    cv2.polylines(view, [pts], False, RED, max(2, img_w // 400))
                tiles.append(_tile(view, tile, f"{len(tiles) + 1} sky mask + horizon", (x1, y1, x2, y2)))
        except Exception as err:
            print(f"sky mask skipped: {err}")
    histogram = _optional("histogram")
    if histogram is not None and hasattr(histogram, "box_ring_histograms"):
        try:
            hists = histogram.box_ring_histograms(img_bgr, (x1, y1, x2, y2), cache)
            if hists is not None:
                tiles.append(histogram_tile(hists[2], hists[3], tile, f"{len(tiles) + 1} grey histogram: box vs ring"))
        except Exception as err:
            print(f"histogram tile skipped: {err}")
    columns = columns or (3 if len(tiles) == 9 else 4)
    while len(tiles) % columns:
        tiles.append(np.full_like(tiles[0], 255))
    rows = [np.hstack(tiles[i:i + columns]) for i in range(0, len(tiles), columns)]
    return np.vstack(rows)


# --- command line ------------------------------------------------------------------------------------

CATEGORIES = (  # (name, target, accepted, share of the figures)
    ("rejected_false_alarm", 0, False, 4 / 12),
    ("accepted_smoke", 1, True, 4 / 12),
    ("rejected_smoke", 1, False, 2 / 12),
    ("accepted_false_alarm", 0, True, 2 / 12),
)


def pick_examples(preds, accepted, n, seed=RANDOM_SEED, yolo_threshold=None):
    """Images for each category (by candidate target and decision), each image used once.

    With yolo_threshold, rejected false alarms are taken from the boxes the tuned YOLO reports,
    when there are any: those show what the verifier changes.
    """
    preds = preds.assign(accepted=np.asarray(accepted, dtype=bool))
    rng = np.random.default_rng(seed)
    used, picked = set(), []
    for name, target, acc, share in CATEGORIES:
        want = max(1, int(round(share * n)))
        hits = preds[(preds["target"] == target) & (preds["accepted"] == acc)]
        if name == "rejected_false_alarm" and yolo_threshold is not None and (hits["yolo_conf"] >= yolo_threshold).any():
            hits = hits[hits["yolo_conf"] >= yolo_threshold]
        paths = [p for p in sorted(hits["rel_path"].unique()) if p not in used]
        for p in rng.permutation(paths)[:want] if paths else []:
            picked.append((name, p))
            used.add(p)
    return picked


def write_prediction_figures(n, out_dir=None, decision="cascade"):
    preds = pd.read_csv(METRICS_DIR / "test_predictions.csv")
    report = json.loads((METRICS_DIR / "evaluation_report.json").read_text())
    bundle = load_bundle(decision=decision)
    prob = preds[f"prob_{bundle['tag']}"]
    accepted = decide(preds["yolo_conf"], prob, bundle)
    preds = preds.assign(prob=prob, accepted=accepted)
    out_dir = Path(out_dir or FIGURES_DIR / ("predictions" if decision == "cascade" else f"predictions_{decision}"))
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("[0-9][0-9]_*.jpg"):
        old.unlink()  # pictures of an earlier run would mix with the new ones
    written = 0
    t_yolo = report["yolo_threshold_tuned_on_lgbm_train"]
    for i, (name, rel_path) in enumerate(pick_examples(preds, accepted, n, yolo_threshold=t_yolo), start=1):
        img = cv2.imread(str(DATA_DIR / rel_path))
        if img is None:
            print(f"unreadable: {rel_path}")
            continue
        cands = preds[preds["rel_path"] == rel_path]
        first = cands.iloc[0]
        gt = load_gt_boxes(DATA_DIR / first["label_rel_path"], img.shape[1], img.shape[0]) if first["has_boxes"] else []
        panel = prediction_panel(img, cands, gt, t_yolo, cands["accepted"])
        cv2.imwrite(str(out_dir / f"{i:02d}_{name}_{Path(rel_path).stem}.jpg"), panel)
        written += 1
    print(f"{written} prediction figures -> {out_dir} (verifier: {bundle['tag']}"
          + (", cascade)" if bundle["cascade"] else f", prob >= {bundle['threshold']})"))
    return written


def write_dip_panels(boxes, out_dir=None):
    """boxes: [(rel_path, (x1, y1, x2, y2), name), ...]"""
    out_dir = Path(out_dir or FIGURES_DIR / "dip_panel")
    out_dir.mkdir(parents=True, exist_ok=True)
    for rel_path, box, name in boxes:
        img = cv2.imread(str(DATA_DIR / rel_path))
        if img is None:
            print(f"unreadable: {rel_path}")
            continue
        path = out_dir / f"{name}_{Path(rel_path).stem}_{int(box[0])}_{int(box[1])}.jpg"
        cv2.imwrite(str(path), dip_panel(img, box))
        print(f"DIP panel -> {path}")


def auto_dip_boxes(n, min_width=48, seed=RANDOM_SEED):
    """Half true smoke, half false alarms from the test candidates, boxes wide enough to see."""
    preds = pd.read_csv(METRICS_DIR / "test_predictions.csv")
    preds = preds[(preds["x2"] - preds["x1"]) >= min_width]
    rng = np.random.default_rng(seed)
    out = []
    for target, name in ((1, "smoke"), (0, "false_alarm")):
        part = preds[preds["target"] == target]
        if len(part):
            for _, r in part.iloc[rng.permutation(len(part))[: max(1, n // 2)]].iterrows():
                out.append((r["rel_path"], (r["x1"], r["y1"], r["x2"], r["y2"]), name))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--predictions", type=int, metavar="N", help="N prediction figures from the test split")
    parser.add_argument("--dip-panel", metavar="REL_PATH", help="image path relative to the data folder")
    parser.add_argument("--box", type=float, nargs=4, metavar=("X1", "Y1", "X2", "Y2"))
    parser.add_argument("--dip-panel-auto", type=int, metavar="N", help="N panels: half smoke, half false alarms")
    parser.add_argument("--decision", choices=DECISIONS, default="cascade", help="which rule the figures show")
    args = parser.parse_args()
    if not (args.predictions or args.dip_panel or args.dip_panel_auto):
        parser.error("give --predictions, --dip-panel or --dip-panel-auto")
    if args.dip_panel and not args.box:
        parser.error("--dip-panel needs --box x1 y1 x2 y2")
    if args.predictions:
        write_prediction_figures(args.predictions, decision=args.decision)
    if args.dip_panel:
        write_dip_panels([(args.dip_panel, tuple(args.box), "manual")])
    if args.dip_panel_auto:
        write_dip_panels(auto_dip_boxes(args.dip_panel_auto))
