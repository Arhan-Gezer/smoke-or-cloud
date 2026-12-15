from pathlib import Path

from boxes import compute_iou, label_path_for, load_gt_boxes


def test_iou():
    assert compute_iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert compute_iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0
    assert abs(compute_iou([0, 0, 10, 10], [5, 0, 15, 10]) - 50 / 150) < 1e-9


def test_load_gt_boxes(tmp_path):
    lbl = tmp_path / "a.txt"
    lbl.write_text("0 0.5 0.5 0.2 0.4\n")
    assert load_gt_boxes(lbl, 100, 50) == [[40.0, 15.0, 60.0, 35.0]]
    assert load_gt_boxes(tmp_path / "missing.txt", 100, 50) == []


def test_label_path_for():
    p = label_path_for("data/raw/pyro_sdis/images/train/x.jpg")
    assert p == Path("data/raw/pyro_sdis/labels/train/x.txt")
