"""Stage 1 labelling, Stage 2 training and the evaluation counts on tiny synthetic data."""
import math

import numpy as np
import pandas as pd

import evaluate
import train_lgbm
from dip_features import FEATURE_NAMES
from yolo_detector import candidate_target, coverage_counts, coverage_line


def test_candidate_target():
    assert candidate_target(0.5, has_boxes=True, has_smoke=True) == 1.0
    assert candidate_target(0.1, has_boxes=True, has_smoke=True) == 0.0
    assert candidate_target(0.0, has_boxes=False, has_smoke=False) == 0.0
    assert math.isnan(candidate_target(0.0, has_boxes=False, has_smoke=True))


def test_coverage_counts_hits_misses_and_small_boxes():
    w, h = 1280, 720
    big = [100, 100, 300, 300]       # 200x200: not small
    small = [600, 50, 615, 65]       # 15x15 = 225 px^2 < 0.05 % of 1280x720 (460.8)
    missed = [900, 400, 1000, 500]
    preds = [[105, 100, 305, 300],   # overlaps big
             [601, 50, 616, 65]]     # overlaps small
    assert coverage_counts([big, small, missed], preds, w, h) == (2, 1, 1)
    assert coverage_counts([big, small], [], w, h) == (0, 1, 0)    # no candidates at all
    assert coverage_counts([], preds, w, h) == (0, 0, 0)           # smoke-free image


def test_coverage_line_handles_empty_split():
    line = coverage_line({"gt_boxes": 0, "covered": 0, "small": 0, "small_covered": 0})
    assert "n/a" in line


def cand(rel, x1, score, has_boxes=True, has_smoke=True, label="lbl/a.txt"):
    return {"rel_path": rel, "label_rel_path": label, "has_boxes": has_boxes, "has_smoke": has_smoke,
            "img_w": 100, "img_h": 100, "x1": x1, "y1": 0, "x2": x1 + 20, "y2": 20, "score": score}


def test_detection_counts_greedy_one_to_one(tmp_path, monkeypatch):
    (tmp_path / "lbl").mkdir()
    (tmp_path / "lbl/a.txt").write_text("0 0.1 0.1 0.2 0.2\n")   # one box at [0,0,20,20]
    monkeypatch.setattr(evaluate, "DATA_DIR", tmp_path)
    kept = pd.DataFrame([
        cand("a.jpg", 0, 0.9),                     # matches the box -> TP
        cand("a.jpg", 1, 0.8),                     # same box again -> FP (one-to-one)
        cand("neg.jpg", 0, 0.7, has_boxes=False, has_smoke=False, label=""),   # smoke-free image -> FP
        cand("fig.jpg", 0, 0.7, has_boxes=False, has_smoke=True, label=""),    # unboxed smoke -> ignored
    ])
    counts = evaluate.detection_counts(kept, total_gt=2)
    assert (counts["TP"], counts["FP"], counts["FN"]) == (1, 2, 1)


def test_image_level_rates():
    images = pd.DataFrame({
        "rel_path": ["n1", "n2", "f1", "f2"],
        "source": ["pyro_sdis", "pyro_sdis", "figlib", "figlib"],
        "has_smoke": [False, False, False, True],
        "has_boxes": [False, False, False, False],
    })
    kept = pd.DataFrame({"rel_path": ["n1", "f2"]})
    rates = evaluate.image_level_rates(kept, images)
    assert rates["false_alarm_rate_pyro_sdis"] == 0.5
    assert rates["false_alarm_rate_figlib"] == 0.0
    assert rates["detection_rate_unboxed_smoke"] == 1.0


def test_train_verifier_with_grouped_folds(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    n = 400
    target = (rng.random(n) < 0.85).astype(float)
    df = pd.DataFrame(rng.normal(size=(n, len(FEATURE_NAMES))), columns=FEATURE_NAMES)
    df["hsv_s_mean"] += 2.0 * target                      # one informative feature
    df["yolo_conf"] = rng.random(n)
    df["target"] = target
    df.loc[:9, "target"] = np.nan                         # unlabelled rows must be dropped
    df["group"] = [f"cam{i % 12}" for i in range(n)]
    for d in ("features", "models", "metrics"):
        (tmp_path / d).mkdir()
    df.to_csv(tmp_path / "features/lgbm_train_features.csv", index=False)
    monkeypatch.setattr(train_lgbm, "FEATURES_DIR", tmp_path / "features")
    monkeypatch.setattr(train_lgbm, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(train_lgbm, "METRICS_DIR", tmp_path / "metrics")

    meta = train_lgbm.train_verifier(use_yolo_conf=False)
    assert meta["train_candidates"] == n - 10
    assert "yolo_conf" not in meta["feature_cols"]
    assert meta["oof_roc_auc"] > 0.8
    assert (tmp_path / "models/lgbm_dip_only.pkl").exists()
