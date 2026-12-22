import base64
import json

import cv2
import numpy as np
import pandas as pd

import demo
from test_visualize import FakeModel, FakeYolo, scene


def cands(accepted, conf=(0.6, 0.2), prob=(0.9, np.nan)):
    return pd.DataFrame({"x1": [270.0, 20.0], "y1": [80.0, 20.0], "x2": [370.0, 80.0], "y2": [200.0, 60.0],
                         "yolo_conf": list(conf), "prob": list(prob), "accepted": list(accepted)})


def test_verdict_texts():
    assert demo.verdict(cands([True, False]))[0] == "SMOKE: 1 box accepted"
    assert demo.verdict(cands([False, False]))[0] == "No smoke: 2 candidates rejected as cloud / haze"
    assert demo.verdict(cands([True, True]).iloc[:0])[0] == "No smoke: YOLO found no candidate"
    assert demo.verdict(cands([False, False]), yolo_only=True, yolo_threshold=0.32)[0] == "YOLO alone: 1 smoke alarm"
    assert demo.verdict(cands([False, False]), yolo_only=True, yolo_threshold=0.9)[0] == "YOLO alone: no alarm"


def test_render_draws_the_chosen_view():
    img = scene()
    both = demo.render(img, cands([True, False]))
    assert tuple(both[150, 270]) == demo.GREEN and tuple(both[40, 20]) == demo.RED
    yolo = demo.render(img, cands([True, False]), yolo_only=True, yolo_threshold=0.32)
    assert tuple(yolo[150, 270]) == demo.BLUE and np.array_equal(yolo[40, 20], img[40, 20])  # 0.2 < 0.32
    assert np.array_equal(demo.render(img, cands([True, False]).iloc[:0]), img)


def test_fit_and_png():
    big = np.zeros((1440, 2560, 3), np.uint8)
    small = demo.fit(big)
    assert small.shape[1] <= demo.VIEW_W and small.shape[0] <= demo.VIEW_H
    assert demo.fit(scene()).shape == scene().shape                       # never enlarged
    png = base64.b64decode(demo.png_base64(scene()))
    assert png[:4] == b"\x89PNG"


def test_read_image_and_list_images_with_non_ascii_path(tmp_path):
    folder = tmp_path / "görüntü işleme"
    folder.mkdir()
    cv2.imencode(".jpg", scene())[1].tofile(str(folder / "b.jpg"))
    cv2.imencode(".png", scene())[1].tofile(str(folder / "a.png"))
    (folder / "notes.txt").write_text("x")
    images = demo.list_images(folder)
    assert [p.name for p in images] == ["a.png", "b.jpg"]
    assert demo.read_image(images[0]).shape == scene().shape
    assert demo.list_images(tmp_path / "missing") == []


def test_pipeline_caches_each_photo(tmp_path):
    path = tmp_path / "s.png"
    cv2.imwrite(str(path), scene())
    yolo = FakeYolo([[280, 100, 360, 220]], [0.7])
    bundle = {"tag": "with_conf", "model": FakeModel(), "feature_cols": ["yolo_conf", "hsv_s_mean"],
              "threshold": 0.5, "cascade": None}
    pipe = demo.Pipeline(yolo, bundle)
    img, out = pipe.analyse(path)
    pipe.analyse(path)
    assert len(yolo.calls) == 1 and len(out) == 1 and img.shape == scene().shape


def test_required_files_follow_the_main_verifier(tmp_path):
    names = [p.name for p, _ in demo.required_files(tmp_path)]
    assert "lgbm_with_conf.pkl" in names and "yolo_best.pt" in names
    (tmp_path / "main_verifier.json").write_text(json.dumps({"tag": "drop_geometry"}))
    names = [p.name for p, needed in demo.required_files(tmp_path) if needed]
    assert names == ["yolo_best.pt", "lgbm_drop_geometry.pkl", "lgbm_drop_geometry_meta.json"]


def test_yolo_threshold_from_the_report(tmp_path):
    assert demo.yolo_tuned_threshold(tmp_path / "none.json") is None
    (tmp_path / "r.json").write_text('{"yolo_threshold_tuned_on_lgbm_train": 0.32}')
    assert demo.yolo_tuned_threshold(tmp_path / "r.json") == 0.32


def test_box_at_picks_the_smallest_box_under_the_click():
    table = pd.DataFrame({"x1": [0.0, 40.0], "y1": [0.0, 40.0], "x2": [100.0, 60.0], "y2": [100.0, 60.0]})
    assert demo.box_at(table, 50, 50) == 1 and demo.box_at(table, 10, 10) == 0
    assert demo.box_at(table, 300, 300) is None and demo.box_at(table.iloc[:0], 5, 5) is None


def test_reasons_text_says_who_decided():
    table = cands([True, False])
    bundle = {"cascade": {"t_conf": 0.5, "t_prob": 0.4}}
    reasons = [("hsv_s_mean", 31.4, 0.8), ("touches_ground", 0.0, -0.5), ("bottom_to_horizon", np.nan, -0.1)]
    head, lines = demo.reasons_text(table.iloc[0], reasons, bundle)
    assert "accepted as smoke because YOLO is already sure" in head and "P(smoke) 0.90" in head
    assert lines[0][0] == "colour saturation: 31.40  ->  towards smoke (+0.80)"
    assert lines[1][0].startswith("touches the ground: no  ->  towards cloud")
    assert "not available" in lines[2][0]
    head, _ = demo.reasons_text(table.iloc[1], [], bundle)
    assert "rejected as cloud / haze" in head and "P(smoke)" not in head      # no probability for this box
