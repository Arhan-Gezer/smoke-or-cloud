import json
import pickle
import types

import cv2
import numpy as np
import pandas as pd
import pytest

import visualize
from dip_features import FEATURE_NAMES
from preprocess import apply_clahe


def scene(h=360, w=640, seed=0):
    """Bright smooth sky on top, textured dark terrain below, a grey plume in the middle."""
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), np.uint8)
    img[: h // 2] = (215, 195, 170)
    img[h // 2:] = rng.integers(20, 110, (h - h // 2, w, 3), dtype=np.uint8)
    cv2.ellipse(img, (w // 2, h // 2 - 20), (40, 60), 0, 0, 360, (160, 160, 160), -1)
    return img


def test_clahe_keeps_size_and_raises_local_contrast():
    flat = np.full((120, 160, 3), 128, np.uint8)
    out = apply_clahe(flat)
    assert out.shape == flat.shape and out.dtype == np.uint8
    assert np.abs(out.astype(int) - flat).max() <= 6              # nothing to equalize in a flat image
    faint = (128 + np.random.default_rng(0).integers(-6, 7, (120, 160))).astype(np.uint8)
    faint = cv2.GaussianBlur(faint, (5, 5), 0)                    # a faint, hazy texture
    low = cv2.merge([faint, faint, faint])
    assert apply_clahe(low).std() > 1.5 * low.std()


def test_draw_boxes_changes_only_the_border():
    img = scene()
    out = visualize.draw_boxes(img, [(100, 100, 200, 200)], visualize.GREEN, ["smoke 0.91"])
    assert out.shape == img.shape and out.dtype == np.uint8
    assert tuple(out[150, 100]) == visualize.GREEN                 # left edge
    assert np.array_equal(out[150, 150], img[150, 150])            # inside untouched
    assert np.array_equal(img, scene())                            # input not modified


def test_prediction_panel_is_two_images_wide():
    img = scene()
    cands = pd.DataFrame({"x1": [270.0, 20.0], "y1": [80.0, 20.0], "x2": [370.0, 80.0], "y2": [200.0, 60.0],
                          "yolo_conf": [0.6, 0.3], "prob": [0.9, np.nan]})
    panel = visualize.prediction_panel(img, cands, [(275, 90, 365, 195)], 0.32, [True, False])
    assert panel.dtype == np.uint8 and panel.shape[1] >= 2 * img.shape[1]
    assert panel.shape[0] > img.shape[0]                           # title bars and legend


def test_dip_panel_without_optional_modules(monkeypatch):
    monkeypatch.setattr(visualize, "_optional", lambda name: None)
    panel = visualize.dip_panel(scene(), (280, 100, 360, 220))
    assert panel.dtype == np.uint8 and panel.ndim == 3
    assert panel.shape[1] == 4 * 360                               # four tiles per row, six tiles = 2 rows
    assert panel.shape[0] == 2 * (260 + 30)


def test_dip_panel_uses_sky_and_horizon_modules_when_present(monkeypatch):
    sky = types.SimpleNamespace(get_mask=lambda img, cache: np.r_[np.ones((180, 640)), np.zeros((180, 640))].astype(bool))
    horizon = types.SimpleNamespace(get_horizon=lambda img, cache: np.full(640, 180.0))
    haze = types.SimpleNamespace(transmission_map=lambda img: np.full(img.shape[:2], 0.5))
    mods = {"sky": sky, "horizon": horizon, "haze": haze}
    monkeypatch.setattr(visualize, "_optional", lambda name: mods.get(name))
    panel = visualize.dip_panel(scene(), (280, 100, 360, 220))
    assert panel.shape[0] == 2 * (260 + 30) and panel.shape[1] == 4 * 360   # 8 tiles


def test_dip_panel_survives_a_broken_module(monkeypatch, capsys):
    def boom(img, cache):
        raise RuntimeError("bad mask")
    monkeypatch.setattr(visualize, "_optional",
                        lambda name: types.SimpleNamespace(get_mask=boom) if name == "sky" else None)
    visualize.dip_panel(scene(), (280, 100, 360, 220))
    assert "sky mask skipped" in capsys.readouterr().out


class FakeBoxes:
    def __init__(self, xyxy, conf):
        self.xyxy = types.SimpleNamespace(cpu=lambda: types.SimpleNamespace(numpy=lambda: np.array(xyxy, float)))
        self.conf = types.SimpleNamespace(cpu=lambda: types.SimpleNamespace(numpy=lambda: np.array(conf, float)))

    def __len__(self):
        return len(self.conf.cpu().numpy())


class FakeYolo:
    def __init__(self, xyxy, conf):
        self.result = types.SimpleNamespace(boxes=FakeBoxes(xyxy, conf) if len(conf) else None)
        self.calls = []

    def predict(self, **kwargs):
        self.calls.append(kwargs)
        return [self.result]


class FakeModel:
    """Probability = the saturation feature scaled into 0..1 (enough to test the plumbing)."""
    def predict_proba(self, X):
        p = np.clip(X["hsv_s_mean"].to_numpy() / 255.0, 0, 1)
        return np.stack([1 - p, p], axis=1)


def test_predict_image_runs_the_pipeline():
    yolo = FakeYolo([[280, 100, 360, 220], [10, 10, 12, 12], [400, 250, 500, 330]], [0.7, 0.2, 0.25])
    bundle = {"tag": "with_conf", "model": FakeModel(), "feature_cols": ["yolo_conf"] + FEATURE_NAMES,
              "threshold": 0.5, "cascade": {"t_conf": 0.6, "t_prob": 0.2}}
    out = visualize.predict_image(scene(), yolo, bundle)
    assert list(out.columns) == ["x1", "y1", "x2", "y2", "yolo_conf", "prob", "accepted"]
    assert len(out) == 3 and np.isnan(out.loc[1, "prob"])           # 2 px box: no features
    assert yolo.calls[0]["conf"] == visualize.YOLO_CONF_THRESHOLD
    assert bool(out.loc[0, "accepted"])                             # yolo_conf 0.7 >= t_conf
    assert not bool(out.loc[1, "accepted"])                         # no prob, conf below t_conf
    expected = out.loc[2, "prob"] >= 0.2
    assert bool(out.loc[2, "accepted"]) == bool(expected)


def test_predict_image_without_detections():
    out = visualize.predict_image(scene(), FakeYolo([], []), {"feature_cols": [], "threshold": 0.5})
    assert out.empty and "accepted" in out.columns


def write_model(models_dir, tag, threshold):
    with open(models_dir / f"lgbm_{tag}.pkl", "wb") as f:
        pickle.dump(FakeModel(), f)
    (models_dir / f"lgbm_{tag}_meta.json").write_text(json.dumps(
        {"tag": tag, "feature_cols": ["yolo_conf", "hsv_s_mean"], "threshold": threshold}))


def test_load_bundle_prefers_the_main_verifier(tmp_path):
    write_model(tmp_path, "with_conf", 0.11)
    bundle = visualize.load_bundle(tmp_path)
    assert bundle["tag"] == "with_conf" and bundle["cascade"] is None and bundle["threshold"] == 0.11
    write_model(tmp_path, "drop_geometry", 0.2)
    (tmp_path / "main_verifier.json").write_text(json.dumps(
        {"tag": "drop_geometry", "cascade": {"t_conf": 0.5, "t_prob": 0.3}}))
    bundle = visualize.load_bundle(tmp_path)
    assert bundle["tag"] == "drop_geometry" and bundle["cascade"]["t_conf"] == 0.5


def test_load_bundle_equal_recall_lets_the_verifier_overrule_yolo(tmp_path):
    write_model(tmp_path, "drop_geometry", 0.2)
    path = tmp_path / "main_verifier.json"
    path.write_text(json.dumps({"tag": "drop_geometry", "cascade": {"t_conf": 0.5, "t_prob": 0.3}}))
    with pytest.raises(ValueError, match="--ablation"):
        visualize.load_bundle(tmp_path, decision="equal_recall")
    path.write_text(json.dumps({"tag": "drop_geometry", "cascade": {"t_conf": 0.5, "t_prob": 0.3},
                                "equal_recall": {"threshold": 0.4}}))
    sure_cloud = ([0.9], [0.1])
    assert visualize.decide(*sure_cloud, visualize.load_bundle(tmp_path)).tolist() == [True]
    bundle = visualize.load_bundle(tmp_path, decision="equal_recall")
    assert bundle["threshold"] == 0.4 and visualize.decide(*sure_cloud, bundle).tolist() == [False]


def test_decide_without_cascade_uses_the_threshold():
    acc = visualize.decide([0.9, 0.2, 0.2], [0.1, 0.6, np.nan], {"threshold": 0.5, "cascade": None})
    assert acc.tolist() == [False, True, False]


def test_prediction_figures_from_test_predictions(tmp_path, monkeypatch):
    for name in ("DATA_DIR", "METRICS_DIR", "MODELS_DIR", "FIGURES_DIR"):
        (tmp_path / name).mkdir()
        monkeypatch.setattr(visualize, name, tmp_path / name)
    write_model(tmp_path / "MODELS_DIR", "with_conf", 0.5)
    rows = []
    for i in range(16):
        rel = f"img{i}.jpg"
        cv2.imwrite(str(tmp_path / "DATA_DIR" / rel), scene(seed=i))
        smoke = i % 2 == 0
        if smoke:
            (tmp_path / "DATA_DIR" / f"img{i}.txt").write_text("0 0.5 0.4 0.15 0.3\n")
        rows.append({"rel_path": rel, "label_rel_path": f"img{i}.txt" if smoke else "", "has_boxes": smoke,
                     "x1": 280.0, "y1": 100.0, "x2": 360.0, "y2": 220.0, "yolo_conf": 0.5,
                     "target": 1.0 if smoke else 0.0, "prob_with_conf": 0.8 if i % 4 < 2 else 0.2})
    pd.DataFrame(rows).to_csv(tmp_path / "METRICS_DIR/test_predictions.csv", index=False)
    (tmp_path / "METRICS_DIR/evaluation_report.json").write_text('{"yolo_threshold_tuned_on_lgbm_train": 0.32}')
    stale = tmp_path / "FIGURES_DIR/predictions/01_rejected_smoke_old.jpg"
    stale.parent.mkdir()
    stale.write_bytes(b"old")
    assert visualize.write_prediction_figures(12) == 12
    assert not stale.exists()
    names = sorted(p.name for p in (tmp_path / "FIGURES_DIR/predictions").iterdir())
    assert sum(n.split("_", 1)[1].startswith("rejected_false_alarm") for n in names) == 4
    assert all(n.endswith(".jpg") for n in names)


def test_pick_examples_uses_each_image_once():
    preds = pd.DataFrame({"rel_path": ["a", "a", "b", "c"], "target": [0, 1, 1, 0]})
    picked = visualize.pick_examples(preds, [False, True, True, True], 12)
    assert len({p for _, p in picked}) == len(picked)


def test_pick_examples_prefers_alarms_the_verifier_removed():
    preds = pd.DataFrame({"rel_path": list("abcd"), "target": [0, 0, 0, 1], "yolo_conf": [0.2, 0.6, 0.2, 0.7]})
    picked = visualize.pick_examples(preds, [False, False, False, True], 12, yolo_threshold=0.32)
    assert [p for name, p in picked if name == "rejected_false_alarm"] == ["b"]
    picked = visualize.pick_examples(preds, [False, True, False, True], 12, yolo_threshold=0.32)
    assert len([p for name, p in picked if name == "rejected_false_alarm"]) == 2   # none above: use what there is


def test_every_feature_has_a_plain_name():
    assert set(visualize.PLAIN_NAMES) == {"yolo_conf", *FEATURE_NAMES}


def test_dip_panel_with_the_real_modules():
    panel = visualize.dip_panel(scene(), (280, 100, 360, 220))
    assert panel.shape == (3 * (260 + 30), 3 * 360, 3)     # 6 steps + transmission + sky/horizon + histogram
    wide = visualize.dip_panel(scene(), (280, 100, 360, 220), columns=5)
    assert wide.shape == (2 * (260 + 30), 5 * 360, 3)


def test_histogram_tile_draws_both_distributions():
    box, ring = np.zeros(32), np.zeros(32)
    box[25], ring[5] = 1.0, 1.0
    tile = visualize.histogram_tile(box, ring, (360, 260), "h")
    assert tile.shape == (290, 360, 3)
    assert (tile == (150, 215, 160)).all(axis=2).any() and (tile == (0, 110, 230)).all(axis=2).any()


def test_explain_candidate_orders_by_strength_and_matches_the_model():
    from lightgbm import LGBMClassifier
    rng = np.random.default_rng(0)
    cols = ["yolo_conf", "hsv_s_mean", "glcm_energy"]
    X = pd.DataFrame({"yolo_conf": rng.uniform(0.15, 0.9, 500), "hsv_s_mean": rng.uniform(0, 255, 500),
                      "glcm_energy": rng.uniform(0, 1, 500)})
    model = LGBMClassifier(n_estimators=40, verbose=-1).fit(X, (X["hsv_s_mean"] < 100).astype(int))
    bundle = {"model": model, "feature_cols": cols}
    reasons = visualize.explain_candidate(scene(), (280, 100, 360, 200), 0.4, bundle)
    assert reasons[0][0] == "hsv_s_mean" and reasons[0][2] > 0      # the grey plume has low saturation
    assert [abs(r[2]) for r in reasons] == sorted((abs(r[2]) for r in reasons), reverse=True)
    assert visualize.explain_candidate(scene(), (280, 100, 282, 102), 0.4, bundle) == []       # too small
    assert visualize.explain_candidate(scene(), (280, 100, 360, 200), 0.4, {**bundle, "model": FakeModel()}) == []
