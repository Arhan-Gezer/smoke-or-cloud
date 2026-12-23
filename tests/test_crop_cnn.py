import json

import cv2
import numpy as np
import pandas as pd
import pytest

import crop_cnn


def test_crop_is_centred_and_repeats_the_border():
    img = np.zeros((100, 160, 3), np.uint8)
    img[40:60, 70:90] = (0, 0, 255)                                  # BGR red
    near = crop_cnn.crop(img, (70, 40, 90, 60), 1.6, 48)
    assert near.shape == (crop_cnn.SIZE, crop_cnn.SIZE, 3)
    assert tuple(near[112, 112]) == (255, 0, 0) and tuple(near[5, 5]) == (0, 0, 0)     # RGB, box in the middle
    img[:, 0] = 200
    assert (crop_cnn.crop(img, (0, 40, 10, 50), 1.6, 48)[112, :80] == 200).all()       # left of the picture


def test_two_views_have_different_widths():
    img = np.random.default_rng(0).integers(0, 255, (400, 600, 3), dtype=np.uint8)
    near, wide = crop_cnn.two_views(img, [(200, 200, 240, 230), (0, 0, 20, 20)])
    assert near.shape == wide.shape == (2, crop_cnn.SIZE, crop_cnn.SIZE, 3) and not np.array_equal(near, wide)


def test_the_rule_uses_both_opinions():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 600)
    conf, cnn = (np.clip(0.5 + 0.12 * (2 * y - 1) + rng.normal(0, 0.15, 600), 0.02, 0.98) for _ in range(2))
    rule = crop_cnn.fit_rule(conf, cnn, y)
    assert rule["yolo"] > 0 and rule["cnn"] > 0
    both = crop_cnn.combine(conf, cnn, rule)
    assert ((both >= 0.5) == y).mean() > max(((conf >= 0.5) == y).mean(), ((cnn >= 0.5) == y).mean())
    assert np.isfinite(crop_cnn.combine([0, 1], [1, 0], rule)).all()


def tiny_backbone():
    torch = pytest.importorskip("torch")
    return torch.nn.Sequential(torch.nn.AvgPool2d(56), torch.nn.Flatten(), torch.nn.Linear(48, 8), torch.nn.ReLU()), 8


@pytest.fixture
def small_project(tmp_path, monkeypatch):
    """Bright boxes are smoke, dark ones false alarms, on four towers."""
    import evaluate
    import train_lgbm
    import yolo_detector
    for name in ("candidates", "features", "models", "metrics"):
        (tmp_path / name).mkdir()
    for module in (crop_cnn, train_lgbm):
        monkeypatch.setattr(module, "CANDIDATES_DIR", tmp_path / "candidates")
    monkeypatch.setattr(crop_cnn, "FEATURES_DIR", tmp_path / "features")
    monkeypatch.setattr(crop_cnn, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(crop_cnn, "METRICS_DIR", tmp_path / "metrics")
    for module in (crop_cnn, evaluate):
        monkeypatch.setattr(module, "DATA_DIR", tmp_path)
    rng, rows, images = np.random.default_rng(0), [], []
    for i in range(48):
        smoke, img = i % 2 == 0, np.full((120, 160, 3), 90, np.uint8)
        img[40:70, 60:100] = 230 if smoke else 20
        cv2.imwrite(str(tmp_path / f"{i}.png"), img)
        (tmp_path / f"{i}.txt").write_text("0 0.5 0.458 0.25 0.25" if smoke else "")
        common = {"rel_path": f"{i}.png", "source": "pyro_sdis", "group": f"tower{i % 8 // 2}",
                  "has_boxes": smoke, "has_smoke": smoke, "label_rel_path": f"{i}.txt"}
        rows.append({**common, "x1": 60.0, "y1": 40.0, "x2": 100.0, "y2": 70.0, "yolo_conf": rng.uniform(0.2, 0.9),
                     "target": int(smoke), "max_gt_iou": 1.0 if smoke else 0.0, "img_w": 160, "img_h": 120})
        images.append({**common, "image_name": f"{i}.png"})
    for split in ("lgbm_train", "test"):
        pd.DataFrame(rows).to_csv(tmp_path / "candidates" / f"{split}_candidates.csv", index=False)
        (tmp_path / "candidates" / f"{split}_meta.json").write_text(json.dumps({"gt_boxes": 24}))
    monkeypatch.setattr(yolo_detector, "load_manifest", lambda split=None: pd.DataFrame(images))
    return tmp_path


def test_train_save_load_and_measure(small_project, monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.setattr(crop_cnn, "RATE", 0.02)                   # the tiny network starts from nothing
    rule = crop_cnn.train(tiny_backbone, epochs=25)
    assert rule["folds"] == 4 and rule["oof_auc"]["cnn"] > 0.95 and rule["oof_auc"]["both"] > rule["oof_auc"]["yolo"]
    scores = pd.read_csv(small_project / "features" / "crop_cnn_test.csv")
    table = pd.read_csv(small_project / "candidates" / "test_candidates.csv")
    result = crop_cnn.evaluate(draws=50).set_index(["method", "metric"])["value"]
    assert result[("yolo_cnn", "precision")] > result[("yolo_tuned", "precision")]
    saved = crop_cnn.CropCNN(small_project / "models", tiny_backbone)      # the demo gets the same answer from the files
    img, conf = cv2.imread(str(small_project / "3.png")), table["yolo_conf"][3]
    expected = crop_cnn.combine([conf], [scores["cnn"][3]], saved.rule)
    assert saved.prob(img, [(60, 40, 100, 70)], [conf]) == pytest.approx(expected, abs=2e-3)
    assert len(saved.prob(img, [], [])) == 0


def test_scores_of_other_candidates_are_refused(small_project):
    (small_project / "models" / crop_cnn.RULE_FILE).write_text("{}")
    pd.DataFrame({"rel_path": ["x.png"], "cnn": [0.5]}).to_csv(small_project / "features" / "crop_cnn_test.csv", index=False)
    with pytest.raises(ValueError, match="--train"):
        crop_cnn.evaluate()
