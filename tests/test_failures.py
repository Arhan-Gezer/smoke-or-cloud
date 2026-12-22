import json

import cv2
import numpy as np
import pandas as pd
import pytest

import evaluate
import failures
import uncertainty

# two plumes per smoke image: [100, 100, 200, 200] and [500, 500, 540, 540] on 800 x 800 images
LABEL = "0 0.1875 0.1875 0.125 0.125\n0 0.65 0.65 0.05 0.05\n"
TRUE, FAR, LOOSE, SECOND = (100, 100, 200, 200), (600, 100, 700, 200), (160, 160, 260, 260), (105, 105, 205, 205)


@pytest.fixture
def world(tmp_path, monkeypatch):
    """8 smoke images and 4 smoke-free ones from 4 towers, plus 4 FIgLib frames from 2 sites."""
    for name in ("METRICS_DIR", "FIGURES_DIR", "MODELS_DIR"):
        (tmp_path / name).mkdir()
        for mod in (failures, uncertainty):
            if hasattr(mod, name):
                monkeypatch.setattr(mod, name, tmp_path / name)
    for mod in (evaluate, failures, uncertainty):
        monkeypatch.setattr(mod, "DATA_DIR", tmp_path)
    evaluate._gt_boxes_cached.cache_clear()
    images, cands = [], []

    def add(rel, source, group, smoke, boxed, boxes):
        cv2.imwrite(str(tmp_path / rel), np.full((800, 800, 3), 120, np.uint8))
        lbl = rel.replace(".jpg", ".txt") if boxed else ""
        if boxed:
            (tmp_path / lbl).write_text(LABEL)
        images.append({"rel_path": rel, "label_rel_path": lbl, "source": source, "group": group, "has_boxes": boxed, "has_smoke": smoke})
        for box, conf, prob in boxes:
            cands.append({**images[-1], "img_w": 800, "img_h": 800, "x1": box[0], "y1": box[1], "x2": box[2], "y2": box[3],
                          "yolo_conf": conf, "prob_main": prob, "touches_ground": 1.0})
    for i in range(7):
        add(f"s{i}.jpg", "pyro_sdis", f"tower{i % 4}", True, True,
            [(TRUE, 0.9 if i else 0.2, 0.9 if i else 0.1), (SECOND, 0.8, 0.2), (LOOSE, 0.5, 0.7), (FAR, 0.45, 0.1)])
    add("silent.jpg", "pyro_sdis", "tower3", True, True, [])
    for i in range(4):
        add(f"n{i}.jpg", "pyro_sdis", f"tower{i}", False, False, [(FAR, 0.6 if i < 2 else 0.2, 0.1)])
    for i in range(4):
        add(f"f{i}.jpg", "figlib", f"site{i % 2}", i > 1, False, [(FAR, 0.6, 0.3)])
    images, preds = pd.DataFrame(images), pd.DataFrame(cands)
    preds.to_csv(tmp_path / "METRICS_DIR/test_predictions.csv", index=False)
    (tmp_path / "METRICS_DIR/evaluation_report.json").write_text('{"yolo_threshold_tuned_on_lgbm_train": 0.4}')
    bundle = {"tag": "main", "threshold": 0.5, "cascade": {"t_conf": 0.45, "t_prob": 0.6}, "equal_recall": {"threshold": 0.15}, "model": None, "feature_cols": []}
    monkeypatch.setattr(failures, "load_bundle", lambda *a: bundle)
    monkeypatch.setattr(uncertainty, "load_bundle", lambda *a: bundle)
    monkeypatch.setattr(failures, "load_manifest", lambda split: images)
    monkeypatch.setattr(uncertainty, "load_manifest", lambda split: images)
    return tmp_path, images, bundle


def test_outcomes_agree_with_the_evaluation_and_explain_every_error(world):
    _, images, _ = world
    preds, _ = failures.load_decisions()
    kinds, _ = failures.box_outcomes(preds, preds["accepted"])
    fates = failures.ground_truth_fates(preds, preds["accepted"], images)
    s = failures.summarize(kinds, fates)
    direct = evaluate.detection_counts(preds[preds["accepted"]], 16)
    assert (s["TP"], s["FP"], s["FN"]) == (direct["TP"], direct["FP"], direct["FN"])
    assert s["gt_boxes"] == 16 and s["TP"] + s["FN"] == 16
    # s0: the good box is rejected but its twin finds the plume; elsewhere the twin is a duplicate
    assert s["false_positives"] == {"smoke_free_image": 4, "elsewhere_on_smoke_image": 7, "loose_on_smoke": 7, "duplicate": 6}
    assert s["missed"] == {"missed_yolo": 9, "missed_verifier": 0, "missed_merged": 0}   # 7 small plumes + 2 in silent.jpg


def test_rejecting_the_only_good_boxes_counts_as_a_verifier_miss(world):
    _, images, _ = world
    preds, _ = failures.load_decisions()
    keep = preds["accepted"].to_numpy() & ~((preds["rel_path"] == "s1.jpg") & (preds["x1"] < 110)).to_numpy()
    fates = failures.ground_truth_fates(preds, keep, images)
    assert (fates["fate"] == "missed_verifier").sum() == 1


def test_main_writes_pictures_and_keeps_hand_labels(world, capsys):
    root, _, _ = world
    failures.main(4)
    csv = root / "METRICS_DIR/failure_cases.csv"
    cases = pd.read_csv(csv, keep_default_na=False)
    assert (cases["type"] == "false_alarm").sum() == 4 and cases["rel_path"].is_unique
    assert (cases["category"] == "").all() and cases["number"].tolist() == list(range(1, len(cases) + 1))
    assert not cases[cases["type"] == "false_alarm"]["x1"].eq(LOOSE[0]).any()        # loose boxes are not "clouds"
    for name in ("failures_false_alarms.png", "failures_missed.png"):
        assert cv2.imread(str(root / "FIGURES_DIR" / name)) is not None
    cases.loc[0, ["category", "note"]] = ["low_cloud", "sis, vadide"]
    cases.to_csv(csv, index=False)
    failures.main(4)
    again = pd.read_csv(csv, keep_default_na=False)
    assert again.loc[0, "category"] == "low_cloud" and again.loc[0, "note"] == "sis, vadide"
    assert "still need a category" in capsys.readouterr().out
    assert json.loads((root / "METRICS_DIR/failure_summary.json").read_text())["gt_boxes"] == 16


def test_take_diverse_limits_towers_but_fills_up():
    t = pd.DataFrame({"rel_path": list("aabcdef"), "group": ["x"] * 6 + ["y"]})
    assert failures.take_diverse(t, 3)["rel_path"].tolist() == ["a", "b", "f"]
    assert len(failures.take_diverse(t, 6)) == 6


# --- uncertainty -----------------------------------------------------------------------------------

def tables_for(world):
    _, images, bundle = world
    preds = pd.read_csv(uncertainty.METRICS_DIR / "test_predictions.csv")
    gt = images["has_boxes"].to_numpy() * 2
    return preds, images, {m: uncertainty.counts_by_group(preds, k, s, images, gt)
                           for m, (k, s) in uncertainty.method_masks(preds, bundle, 0.4).items()}


def test_group_counts_add_up_to_the_evaluation(world):
    preds, images, tables = tables_for(world)
    assert set(tables) == {"yolo_tuned", "rule_horizon", "verifier_main", "cascade", "verifier_equal_recall"}
    kept = preds[preds["yolo_conf"] >= 0.4]
    direct = evaluate.detection_counts(kept.assign(score=kept["yolo_conf"]), 16)
    rates = evaluate.image_level_rates(kept, images)
    total = tables["yolo_tuned"].sum()
    assert (total["TP"], total["FP"], total["GT"]) == (direct["TP"], direct["FP"], 16)
    m = uncertainty.metrics_from(total)
    assert float(m["F1"]) == pytest.approx(direct["F1"], abs=1e-4)
    assert float(m["far_pyro_sdis"]) == pytest.approx(rates["false_alarm_rate_pyro_sdis"], abs=1e-4)
    assert float(m["far_figlib"]) == pytest.approx(rates["false_alarm_rate_figlib"], abs=1e-4)
    assert float(m["detection_figlib"]) == pytest.approx(rates["detection_rate_unboxed_smoke"], abs=1e-4)


def test_draws_resample_groups_within_each_source(world):
    _, _, tables = tables_for(world)
    index = tables["yolo_tuned"].index
    w = uncertainty.draw_weights(index, 500)
    pyro = index.get_level_values("source") == "pyro_sdis"
    assert (w[:, pyro].sum(axis=1) == 4).all() and (w[:, ~pyro].sum(axis=1) == 2).all()
    assert w.mean() == pytest.approx(1.0, abs=0.05)


def test_intervals_contain_the_value_and_identical_methods_do_not_differ(world):
    _, _, tables = tables_for(world)
    r = uncertainty.bootstrap({"yolo_tuned": tables["yolo_tuned"], "copy": tables["yolo_tuned"], "cascade": tables["cascade"]}, 400)
    ok = r.dropna(subset=["low"])
    assert (ok["low"] <= ok["value"] + 1e-9).all() and (ok["value"] <= ok["high"] + 1e-9).all()
    same = r[r["method"] == "copy"]
    assert (same["diff"] == 0).all() and not same["clear"].any()


def test_uncertainty_main_writes_both_tables(world, capsys):
    root, _, _ = world
    uncertainty.main(200)
    assert len(pd.read_csv(root / "METRICS_DIR/bootstrap_ci.csv")) == 5 * 6
    assert len(pd.read_csv(root / "METRICS_DIR/per_tower.csv")) == 4
    assert "F1 of the cascade minus yolo_tuned" in capsys.readouterr().out


def test_same_recall_uses_the_highest_threshold_that_reaches_the_target(world, capsys):
    root, images, bundle = world
    preds = pd.read_csv(root / "METRICS_DIR/test_predictions.csv")
    sweep = pd.DataFrame({"method": ["yolo_low"] * 3 + ["verifier_main"] * 3, "threshold": [0.2, 0.5, 0.85, 0.1, 0.5, 0.8],
                          "recall": [0.6, 0.5, 0.4, 0.6, 0.55, 0.3]})
    masks = uncertainty.same_recall_masks(preds, bundle, sweep)
    assert (masks["yolo_same_recall"][0] == (preds["yolo_conf"] >= 0.5)).all()
    assert (masks["verifier_same_recall"][0] == (preds["prob_main"] >= 0.5)).all()
    assert uncertainty.same_recall_masks(preds, bundle, sweep, target=0.9) == {}
    sweep.to_csv(root / "METRICS_DIR/pr_sweep.csv", index=False)
    result = uncertainty.main(200)
    row = result[(result["method"] == "verifier_same_recall") & (result["metric"] == "far_pyro_sdis")].iloc[0]
    base = result[(result["method"] == "yolo_same_recall") & (result["metric"] == "far_pyro_sdis")].iloc[0]
    assert row["against"] == "yolo_same_recall" and row["diff"] == pytest.approx(row["value"] - base["value"])
    assert result[result["method"] == "yolo_same_recall"]["diff"].isna().all()
    assert "On the test curves at a recall of 0.50, verifier minus YOLO:" in capsys.readouterr().out
