import json
import pickle

import numpy as np
import pandas as pd
import pytest

import plots
from dip_features import FEATURE_NAMES

pytest.importorskip("matplotlib")


@pytest.fixture
def out(tmp_path, monkeypatch):
    for name in ("FEATURES_DIR", "FIGURES_DIR", "METRICS_DIR", "MODELS_DIR"):
        (tmp_path / name).mkdir()
        monkeypatch.setattr(plots, name, tmp_path / name)
    return tmp_path


def sweep_row(method, t, recall, precision, far_p, far_f):
    return {"method": method, "threshold": t, "TP": int(100 * recall), "FP": 10, "FN": 5, "precision": precision,
            "recall": recall, "F1": 0.5, "false_alarm_rate_pyro_sdis": far_p, "false_alarm_rate_figlib": far_f,
            "detection_rate_unboxed_smoke": 0.4}


def curves():
    sweep = pd.DataFrame(
        [sweep_row("yolo_low", t, r, 0.4 + t / 2, 0.6 - t / 2, 0.4 - t / 3)
         for t, r in ((0.2, 0.63), (0.3, 0.52), (0.4, 0.50), (0.5, 0.31))]
        + [sweep_row("verifier_main", t, r, 0.5 + t / 2, 0.5 - t / 2, 0.3 - t / 4)
           for t, r in ((0.1, 0.60), (0.5, 0.45))])
    table = pd.DataFrame([{"key": "yolo_tuned", **sweep_row("a", 0.3, 0.52, 0.55, 0.45, 0.30)},
                          {"key": "verifier_main", **sweep_row("b", 0.1, 0.60, 0.55, 0.45, 0.27)},
                          {"key": "cascade", **sweep_row("c", np.nan, 0.51, 0.62, 0.30, 0.35)}])
    return sweep, table.set_index("key")


def test_operating_points_take_the_highest_threshold_that_reaches_the_target():
    points = plots.operating_points(*curves(), targets=(0.50, 0.62))
    assert (points["recall"] >= points["target_recall"] - 1e-9).all()
    at_half = points[points["target"] == "0.50"].set_index("method")
    assert at_half.loc["yolo_low", "threshold"] == 0.4 and at_half.loc["verifier_main", "threshold"] == 0.1
    assert points[points["target"] == "0.62"]["method"].tolist() == ["yolo_low"]    # verifier cannot reach it
    matched = points[points["target"] == "cascade_recall"].set_index("method")
    assert set(matched.index) == {"yolo_low", "verifier_main", "cascade"}
    assert matched.loc["yolo_low", "threshold"] == 0.3


def test_headline_says_what_the_numbers_say():
    text = plots.headline(plots.operating_points(*curves()))
    assert "from 45.0% to 30.0% (lower) on unseen Pyro-SDIS" in text
    assert "from 30.0% to 35.0% (higher) on FIgLib" in text                      # a worse result is not hidden
    sweep, table = curves()
    assert plots.headline(plots.operating_points(sweep, table.drop("cascade"))) is None


def test_curve_figures_are_written(out):
    sweep, table = curves()
    assert plots.plot_pr_curves(sweep, table).stat().st_size > 5000
    assert plots.plot_far_vs_recall(sweep, table).stat().st_size > 5000


def test_old_comparison_table_gives_a_clear_message(out):
    curves()[0].to_csv(plots.METRICS_DIR / "pr_sweep.csv", index=False)
    pd.DataFrame({"method": ["yolo_low"]}).to_csv(plots.METRICS_DIR / "comparison_table.csv", index=False)
    with pytest.raises(SystemExit, match="evaluate.py again"):
        plots.load_curves()


def train_tiny_verifier(tag, cols, n=400):
    from lightgbm import LGBMClassifier
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(n, len(cols))), columns=cols)
    y = (X["hsv_s_mean"] - 0.5 * X["glcm_energy"] + rng.normal(0, 0.3, n) < 0).astype(int)
    model = LGBMClassifier(n_estimators=30, num_leaves=7, verbose=-1).fit(X, y)
    with open(plots.MODELS_DIR / f"lgbm_{tag}.pkl", "wb") as f:
        pickle.dump(model, f)
    (plots.MODELS_DIR / f"lgbm_{tag}_meta.json").write_text(json.dumps({"tag": tag, "feature_cols": cols}))
    pd.DataFrame({"feature": cols, "gain": model.booster_.feature_importance("gain"), "split": 1}).to_csv(
        plots.METRICS_DIR / f"feature_importance_{tag}.csv", index=False)
    X.to_csv(plots.FEATURES_DIR / "test_features.csv", index=False)
    return model, X


def test_shap_summary_and_importance(out):
    cols = ["yolo_conf"] + list(FEATURE_NAMES)
    model, X = train_tiny_verifier("with_conf", cols)
    table = plots.shap_summary("with_conf")
    saved = pd.read_csv(plots.METRICS_DIR / "shap_mean_abs_with_conf.csv")
    assert len(saved) == len(cols) and (saved["mean_abs_shap"] >= 0).all()
    assert table["feature"].iloc[0] == "hsv_s_mean" and table["direction"].iloc[0] < -0.8   # low saturation = smoke
    assert abs(table["share"].sum() - 1) < 1e-9
    # SHAP values and the base value add up to the model's raw score
    raw = np.asarray(model.booster_.predict(X, raw_score=True))
    base = np.asarray(model.booster_.predict(X, pred_contrib=True))[:, -1]
    assert np.allclose(plots.shap_values(model, X).sum(axis=1) + base, raw)
    assert plots.plot_importance("with_conf").exists()
    for name in ("shap_mean_abs_with_conf.png", "shap_groups_with_conf.png"):
        assert (plots.FIGURES_DIR / name).exists()


def test_attribution_tags_start_with_the_main_verifier(out):
    train_tiny_verifier("with_conf", ["hsv_s_mean", "glcm_energy"])
    train_tiny_verifier("drop_geometry", ["hsv_s_mean", "glcm_energy"])
    assert plots.attribution_tags() == ["with_conf"]
    (plots.MODELS_DIR / "main_verifier.json").write_text('{"tag": "drop_geometry"}')
    assert plots.attribution_tags() == ["drop_geometry", "with_conf"]


def test_rank_correlation_handles_nan_and_constant_columns():
    a = np.array([1.0, 2.0, np.nan, 4.0, 5.0])
    assert plots.rank_correlation(a, a ** 3) == pytest.approx(1.0)
    assert np.isnan(plots.rank_correlation(np.ones(5), a))
