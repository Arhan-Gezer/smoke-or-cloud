"""Bounding-box helpers shared by every stage."""
from pathlib import Path


def compute_iou(box_a, box_b):
    """IoU of two boxes given as [x1, y1, x2, y2] in pixels."""
    x_a = max(box_a[0], box_b[0])
    y_a = max(box_a[1], box_b[1])
    x_b = min(box_a[2], box_b[2])
    y_b = min(box_a[3], box_b[3])

    inter = max(0.0, x_b - x_a) * max(0.0, y_b - y_a)
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def load_gt_boxes(label_path, img_w, img_h):
    """Read a YOLO label file and return pixel boxes [x1, y1, x2, y2].

    A missing or empty file means the image has no smoke box.
    """
    label_path = Path(label_path)
    if not label_path.exists() or label_path.stat().st_size == 0:
        return []
    boxes = []
    for line in label_path.read_text().strip().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        xc, yc, w, h = map(float, parts[1:5])
        boxes.append([
            (xc - w / 2.0) * img_w,
            (yc - h / 2.0) * img_h,
            (xc + w / 2.0) * img_w,
            (yc + h / 2.0) * img_h,
        ])
    return boxes


def label_path_for(image_path):
    """Ultralytics convention: .../images/<split>/x.jpg -> .../labels/<split>/x.txt"""
    image_path = Path(image_path)
    parts = list(image_path.parts)
    if "images" in parts:
        idx = len(parts) - 1 - parts[::-1].index("images")
        parts[idx] = "labels"
    return Path(*parts).with_suffix(".txt")
