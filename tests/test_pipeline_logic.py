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
    point_dirs(tmp_path, monkeypatch, train_lgbm, evaluate)
    evaluate._gt_boxes_cached.cache_clear()
    table = write_training_set(tmp_path, np.random.default_rng(0), unlabelled=10)
    meta = train_lgbm.train_verifier(use_yolo_conf=False)
    assert meta["train_candidates"] == len(table) - 10          # unlabelled rows are dropped
    assert "yolo_conf" not in meta["feature_cols"]
    assert meta["oof_roc_auc"] > 0.8
    assert meta["threshold_rule"].startswith("box-level F1")
    assert meta["train_gt_boxes"] == 60 and 0 < meta["oof_box_f1"] <= 1
    assert 0.0 <= meta["yolo_conf_auc"] <= 1.0
    assert (tmp_path / "models/lgbm_dip_only.pkl").exists()


def test_box_f1_threshold_counts_duplicates_as_false_alarms(tmp_path, monkeypatch):
    """Why the verifier threshold is chosen at box level: a second box on the same smoke is a
    "true smoke" candidate, but at box level it is a false positive."""
    from sklearn.metrics import f1_score
    monkeypatch.setattr(evaluate, "DATA_DIR", tmp_path)
    evaluate._gt_boxes_cached.cache_clear()
    rows = []
    for i in range(4):
        (tmp_path / f"s{i}.txt").write_text("0 0.25 0.25 0.2 0.2\n")        # smoke at [120, 120, 280, 280]
        base = {"rel_path": f"s{i}.jpg", "label_rel_path": f"s{i}.txt", "has_boxes": True,
                "has_smoke": True, "img_w": 800, "img_h": 800}
        rows += [{**base, "x1": 122, "y1": 118, "x2": 282, "y2": 281, "target": 1, "p": 0.9},
                 {**base, "x1": 130, "y1": 125, "x2": 275, "y2": 270, "target": 1, "p": 0.3},  # duplicate
                 {**base, "x1": 500, "y1": 500, "x2": 600, "y2": 600, "target": 0, "p": 0.25}]  # cloud
    table = pd.DataFrame(rows)
    y, p = table["target"], table["p"]
    assert f1_score(y, p >= 0.05) > f1_score(y, p >= 0.5)        # candidate level: keep everything
    t, counts = evaluate.best_box_f1_threshold(table, p, total_gt=4, grid=np.arange(0.05, 1.0, 0.05))
    assert t == 0.9 and (counts["TP"], counts["FP"], counts["FN"]) == (4, 0, 0)


def test_threshold_search_refuses_missing_label_files(tmp_path, monkeypatch):
    import pytest
    monkeypatch.setattr(evaluate, "DATA_DIR", tmp_path)
    table = pd.DataFrame([cand("a.jpg", 0, 0.9, label="lbl/missing.txt")])
    with pytest.raises(FileNotFoundError, match="Data cell"):
        evaluate.best_box_f1_threshold(table, table["score"], total_gt=1, grid=[0.5])


# --- #18: image-level confusion, FIgLib by time, label cache -------------------------------

def test_image_confusion_per_source_and_total():
    images = pd.DataFrame({
        "rel_path": ["p_s1", "p_s2", "p_n1", "p_n2", "f_s1", "f_n1"],
        "source": ["pyro_sdis"] * 4 + ["figlib"] * 2,
        "has_smoke": [True, True, False, False, True, False],
    })
    kept = pd.DataFrame({"rel_path": ["p_s1", "p_n1", "p_n1", "f_n1"]})   # two boxes on p_n1
    rows = {r["source"]: r for r in evaluate.image_confusion(kept, images)}
    assert list(rows) == ["pyro_sdis", "figlib", "all"]
    pyro, fig, total = rows["pyro_sdis"], rows["figlib"], rows["all"]
    assert (pyro["TP"], pyro["FN"], pyro["FP"], pyro["TN"]) == (1, 1, 1, 1)
    assert (fig["TP"], fig["FN"], fig["FP"], fig["TN"]) == (0, 1, 1, 0)
    assert (total["TP"], total["FN"], total["FP"], total["TN"]) == (1, 2, 2, 1)
    assert (pyro["precision"], pyro["recall"], pyro["F1"]) == (0.5, 0.5, 0.5)
    assert fig["recall"] == 0.0 and fig["precision"] == 0.0


def test_image_confusion_without_any_alarm():
    images = pd.DataFrame({"rel_path": ["a", "b"], "source": ["pyro_sdis", "pyro_sdis"],
                           "has_smoke": [True, False]})
    rows = evaluate.image_confusion(pd.DataFrame({"rel_path": []}), images)
    assert rows[0]["recall"] == 0.0 and rows[0]["F1"] == 0.0 and rows[0]["TN"] == 1


def test_seconds_from_ignition():
    assert evaluate.seconds_from_ignition("20160604_FIRE_rm-n-mobo-c/1465063380_m02220.jpg") == -2220
    assert evaluate.seconds_from_ignition("seq/1465063380_p00060.jpg") == 60
    assert evaluate.seconds_from_ignition("force-06_courmettes_2023.jpg") is None


def test_figlib_detection_by_time_windows_are_closed_on_the_right():
    names = ["s/1_m00300.jpg", "s/2_m00060.jpg",                         # before ignition
             "s/3_p00060.jpg", "s/4_p00300.jpg",                         # 0-5 min (300 s included)
             "s/5_p00301.jpg", "s/6_p00600.jpg",                         # 5-10 min
             "s/7_p01200.jpg", "s/8_p02400.jpg", "s/9_p02700.jpg"]       # 10-20, 20-40, >40
    images = pd.DataFrame({"image_name": names, "rel_path": names, "source": "figlib",
                           "has_smoke": [n.split("_")[1][0] == "p" for n in names]})
    images.loc[len(images)] = {"image_name": "x.jpg", "rel_path": "x.jpg", "source": "pyro_sdis",
                               "has_smoke": False}                       # other sources are ignored
    kept = pd.DataFrame({"rel_path": ["s/2_m00060.jpg", "s/4_p00300.jpg", "s/6_p00600.jpg", "x.jpg"]})
    rows = {r["window"]: r for r in evaluate.figlib_detection_by_time(kept, images)}
    assert list(rows) == ["before_ignition", "0-5 min", "5-10 min", "10-20 min", "20-40 min", ">40 min"]
    assert [rows[w]["frames"] for w in rows] == [2, 2, 2, 1, 1, 1]
    assert [rows[w]["alarmed"] for w in rows] == [1, 1, 1, 0, 0, 0]
    assert rows["before_ignition"]["alarm_rate"] == 0.5


def test_figlib_detection_by_time_without_figlib():
    images = pd.DataFrame({"image_name": ["a.jpg"], "rel_path": ["a.jpg"], "source": ["pyro_sdis"],
                           "has_smoke": [True]})
    assert evaluate.figlib_detection_by_time(pd.DataFrame({"rel_path": []}), images) == []


def test_label_files_are_read_once(tmp_path, monkeypatch):
    (tmp_path / "lbl").mkdir()
    (tmp_path / "lbl/a.txt").write_text("0 0.1 0.1 0.2 0.2\n")
    monkeypatch.setattr(evaluate, "DATA_DIR", tmp_path)
    reads = []
    real = evaluate.load_gt_boxes
    monkeypatch.setattr(evaluate, "load_gt_boxes", lambda *a: reads.append(a) or real(*a))
    evaluate._gt_boxes_cached.cache_clear()
    kept = pd.DataFrame([cand("a.jpg", 0, 0.9), cand("a.jpg", 50, 0.5)])
    first = evaluate.detection_counts(kept, total_gt=1)
    second = evaluate.detection_counts(kept, total_gt=1)
    assert first == second and (first["TP"], first["FP"]) == (1, 1)
    assert len(reads) == 1
    evaluate._gt_boxes_cached.cache_clear()


# --- #19: feature groups and ablation ---------------------------------------------------------

def test_feature_columns_drop_and_only():
    from dip_features import FEATURE_GROUPS
    full = train_lgbm.feature_columns()
    assert full == ["yolo_conf"] + list(FEATURE_NAMES)
    no_color = train_lgbm.feature_columns(drop_groups=["color"])
    assert no_color[0] == "yolo_conf" and len(no_color) == len(full) - len(FEATURE_GROUPS["color"])
    assert not set(FEATURE_GROUPS["color"]) & set(no_color)
    only_geo = train_lgbm.feature_columns(use_yolo_conf=False, only_groups=["geometry"])
    assert only_geo == [n for n in FEATURE_NAMES if n in FEATURE_GROUPS["geometry"]] and len(only_geo) == 3
    two = train_lgbm.feature_columns(use_yolo_conf=False, only_groups=["context", "haze"])
    assert two == [n for n in FEATURE_NAMES if n in FEATURE_GROUPS["context"] + FEATURE_GROUPS["haze"]]


def test_feature_columns_rejects_bad_groups():
    import pytest
    from dip_features import FEATURE_GROUPS
    with pytest.raises(ValueError, match="valid groups"):
        train_lgbm.feature_columns(drop_groups=["clouds"])
    with pytest.raises(ValueError, match="not both"):
        train_lgbm.feature_columns(drop_groups=["color"], only_groups=["haze"])
    with pytest.raises(ValueError, match="no classical feature"):
        train_lgbm.feature_columns(drop_groups=list(FEATURE_GROUPS))


def test_default_tags():
    assert train_lgbm.default_tag() == "with_conf"
    assert train_lgbm.default_tag(use_yolo_conf=False) == "dip_only"
    assert train_lgbm.default_tag(drop_groups=("sky",)) == "drop_sky"
    assert train_lgbm.default_tag(use_yolo_conf=False, only_groups=("sky",)) == "only_sky"
    assert train_lgbm.default_tag(drop_groups=("sky", "horizon")) == "drop_sky+horizon"


def write_training_set(tmp_path, rng, unlabelled=0):
    """lgbm_train features, label files and candidate meta, as the pipeline writes them."""
    _, cands = synthetic_split(tmp_path / "data", "train", 60, 30, rng)
    table = add_features(cands, rng)
    table.loc[:unlabelled - 1, "target"] = np.nan
    table.to_csv(tmp_path / "features/lgbm_train_features.csv", index=False)
    (tmp_path / "candidates/lgbm_train_meta.json").write_text('{"gt_boxes": 60}')
    return table


def point_dirs(tmp_path, monkeypatch, *modules):
    for d in ("features", "models", "metrics", "candidates", "figures", "data"):
        (tmp_path / d).mkdir(exist_ok=True)
    names = {"FEATURES_DIR": "features", "MODELS_DIR": "models", "METRICS_DIR": "metrics",
             "CANDIDATES_DIR": "candidates", "FIGURES_DIR": "figures", "DATA_DIR": "data"}
    for module in modules:
        for attr, d in names.items():
            if hasattr(module, attr):
                monkeypatch.setattr(module, attr, tmp_path / d)


def test_ablation_trains_every_group(tmp_path, monkeypatch, capsys):
    from dip_features import FEATURE_GROUPS
    point_dirs(tmp_path, monkeypatch, train_lgbm, evaluate)
    evaluate._gt_boxes_cached.cache_clear()
    write_training_set(tmp_path, np.random.default_rng(1))
    metas = train_lgbm.run_ablation(n_splits=3)
    tags = [m["tag"] for m in metas]
    expected = ["with_conf", "dip_only"] + [t for g in FEATURE_GROUPS for t in (f"drop_{g}", f"only_{g}")]
    assert tags == expected
    for meta in metas:
        assert (tmp_path / f"models/lgbm_{meta['tag']}.pkl").exists()
        assert (tmp_path / f"models/lgbm_{meta['tag']}_meta.json").exists()
        group = meta["tag"].split("_", 1)[1]
        if meta["tag"].startswith("only_"):
            assert meta["n_features"] == len(FEATURE_GROUPS[group]) and "yolo_conf" not in meta["feature_cols"]
        if meta["tag"].startswith("drop_"):
            assert meta["n_features"] == 1 + len(FEATURE_NAMES) - len(FEATURE_GROUPS[group])
    assert "only_geometry" in capsys.readouterr().out


# --- end to end: run_evaluation on a tiny synthetic test split ---------------------------------

def synthetic_split(data_dir, prefix, n_smoke, n_neg, rng, size=800):
    """Pyro-like images with one labelled box each, plus smoke-free images, and their candidates."""
    images, cands = [], []
    (data_dir / prefix).mkdir(parents=True, exist_ok=True)
    for i in range(n_smoke + n_neg):
        smoke = i < n_smoke
        rel, lbl = f"{prefix}/img{i}.jpg", f"{prefix}/img{i}.txt"
        if smoke:
            (data_dir / lbl).write_text("0 0.25 0.25 0.2 0.2\n")          # box [120, 120, 280, 280]
        images.append({"image_name": f"img{i}.jpg", "rel_path": rel, "label_rel_path": lbl if smoke else "",
                       "source": "pyro_sdis", "group": f"{prefix}cam{i % 6}", "has_boxes": smoke,
                       "has_smoke": smoke})
        boxes = ([(122, 118, 282, 281, 1.0)] if smoke else []) + [(500, 500, 600, 600, 0.0)]
        for x1, y1, x2, y2, target in boxes:
            cands.append({**images[-1], "img_w": size, "img_h": size, "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                          "yolo_conf": rng.uniform(0.4, 0.9) if target else rng.uniform(0.15, 0.6),
                          "target": target})
    return images, cands


def add_features(cands, rng):
    df = pd.DataFrame(cands)
    feats = pd.DataFrame(rng.normal(size=(len(df), len(FEATURE_NAMES))), columns=FEATURE_NAMES)
    feats["hsv_s_mean"] += 2.0 * df["target"].fillna(0).to_numpy()
    return pd.concat([df, feats], axis=1)


def test_run_evaluation_end_to_end(tmp_path, monkeypatch, capsys):
    import json
    point_dirs(tmp_path, monkeypatch, train_lgbm, evaluate)
    evaluate._gt_boxes_cached.cache_clear()
    rng = np.random.default_rng(3)
    data = tmp_path / "data"

    _, train_cands = synthetic_split(data, "train", 60, 30, rng)
    add_features(train_cands, rng).to_csv(tmp_path / "features/lgbm_train_features.csv", index=False)
    test_images, test_cands = synthetic_split(data, "test", 12, 8, rng)
    fig_names = ["seq/1_m00600.jpg", "seq/2_m00120.jpg", "seq/3_p00120.jpg", "seq/4_p00420.jpg",
                 "seq/5_p00900.jpg", "seq/6_p01800.jpg"]
    for name in fig_names:
        after = "_p" in name
        img = {"image_name": name, "rel_path": f"figlib/{name}", "label_rel_path": "", "source": "figlib",
               "group": "seq", "has_boxes": False, "has_smoke": after}
        test_images.append(img)
        test_cands.append({**img, "img_w": 800, "img_h": 800, "x1": 10, "y1": 10, "x2": 90, "y2": 90,
                           "yolo_conf": 0.8 if after else 0.3, "target": np.nan if after else 0.0})
    test_feats = add_features(test_cands, rng)
    test_feats.to_csv(tmp_path / "features/test_features.csv", index=False)
    pd.concat([test_feats, test_feats.head(2)]).to_csv(tmp_path / "candidates/test_candidates.csv", index=False)
    (tmp_path / "candidates/test_meta.json").write_text(json.dumps(
        {"gt_boxes": 12, "covered": 12, "small": 4, "small_covered": 3}))
    (tmp_path / "candidates/lgbm_train_meta.json").write_text(json.dumps({"gt_boxes": 60}))
    monkeypatch.setattr(evaluate, "load_manifest", lambda split: pd.DataFrame(test_images))

    for spec in ({"use_yolo_conf": True}, {"use_yolo_conf": False}, {"drop_groups": ("color",)},
                 {"use_yolo_conf": False, "only_groups": ("geometry",)}):
        train_lgbm.train_verifier(n_splits=3, verbose=False, **spec)
    table = evaluate.run_evaluation()
    out = capsys.readouterr().out
    metrics = tmp_path / "metrics"

    assert len(table) == 6                                     # yolo_low, yolo_tuned + 4 verifiers
    conf = pd.read_csv(metrics / "image_confusion.csv")
    for _, part in conf.groupby("method"):
        rows = part.set_index("source")
        assert list(rows.index) == ["pyro_sdis", "figlib", "all"]
        assert rows.loc["pyro_sdis", ["TP", "FN"]].sum() == 12 and rows.loc["pyro_sdis", ["FP", "TN"]].sum() == 8
        assert rows.loc["figlib", ["TP", "FN"]].sum() == 4 and rows.loc["figlib", ["FP", "TN"]].sum() == 2
        assert rows.loc["all", ["TP", "FN", "FP", "TN"]].sum() == 26
    by_time = pd.read_csv(metrics / "figlib_detection_by_time.csv")
    yolo_low = by_time[by_time["method"] == "yolo_low"].set_index("window")
    assert yolo_low["frames"].to_dict() == {"before_ignition": 2, "0-5 min": 1, "5-10 min": 1,
                                            "10-20 min": 1, "20-40 min": 1}
    assert yolo_low["alarm_rate"].tolist() == [1.0] * 5        # every frame has a candidate at conf >= 0.15
    ablation = pd.read_csv(metrics / "ablation_table.csv").set_index("method")
    assert list(ablation.index) == ["with_conf", "dip_only", "drop_color", "only_geometry"]
    assert ablation.loc["only_geometry", "n_features"] == 3
    assert ablation.loc["with_conf", "delta_F1"] == 0.0
    report = json.loads((metrics / "evaluation_report.json").read_text())
    assert report["dropped_tiny_candidates"] == 2
    assert report["candidate_coverage"]["coverage"] == 1.0 and report["candidate_coverage"]["small_coverage"] == 0.75
    assert {r["method"] for r in report["image_confusion"]} == set(conf["method"])
    assert "Candidate coverage (recall ceiling): 12/12" in out and "dropped before Stage 2" in out
    assert "verifier_drop_color" not in out.split("Image-level confusion")[1].split("FIgLib alarm")[0]
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        return
    for key in ("yolo_tuned", "verifier_with_conf"):
        assert (tmp_path / f"figures/confusion_{key}.png").stat().st_size > 10_000
