import base64
import json

import cv2
import numpy as np
import pandas as pd
import pytest

import demo
import memory
import motion
from config import YOLO_IMG_SIZE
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


# --- sequence mode -----------------------------------------------------------------------------

HILL, SMOKE = [40, 60, 80, 90], [300, 100, 340, 130]
THRESHOLDS = {"ours": 0.18, "tuned": 0.32, "same_budget": 0.58}
SECONDS = [-1500, -1260, -1020, -780, -540, -300, -60, 60, 300, 540]


class FrameYolo:
    """Another answer for every frame: a list of (box, confidence) per call."""
    def __init__(self, per_frame):
        self.answers, self.calls = iter(per_frame), []

    def predict(self, **kwargs):
        self.calls.append(kwargs)
        found = next(self.answers)
        # memory.boxes_with_change needs a boxes object, also an empty one, as Ultralytics gives it
        return FakeYolo([b for b, _ in found] or [[0, 0, 1, 1]], [c for _, c in found] or [0.0]).predict()


def write_sequence(folder, seconds=SECONDS, smoke_from=300):
    """A still textured view (non-ASCII folder); a bright patch grows from `smoke_from` on."""
    folder.mkdir()
    base = cv2.resize(np.random.default_rng(0).integers(60, 160, (24, 40, 3), dtype=np.uint8), (400, 240),
                      interpolation=cv2.INTER_CUBIC)
    for s in seconds:
        img = base.copy()
        if s >= smoke_from:
            img[102:128, 302:338] = 150 + (s - smoke_from) // 6
        name = f"{1600000000 + s}_{'m' if s < 0 else 'p'}{abs(s):05d}.jpg"
        cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 98])[1].tofile(str(folder / name))
    return folder


@pytest.fixture
def played(tmp_path):
    """A hill in every frame and smoke 5 and 9 minutes after ignition."""
    frames = demo.sequence_frames(write_sequence(tmp_path / "dizi_görüntü"))
    model = FrameYolo([[(HILL, 0.6)] for _ in range(8)] + [[(HILL, 0.6), (SMOKE, 0.5)], [(HILL, 0.6), (SMOKE, 0.12)]])
    seen = []
    tables = demo.analyse_sequence(frames, model, lambda done, total: seen.append((done, total)))
    return frames, demo.sequence_decisions(tables, THRESHOLDS), model, seen


def test_sequence_frames_are_in_time_order(tmp_path):
    folder = write_sequence(tmp_path / "görüntü", [300, -60, -300, 0])
    (folder / "photo.jpg").write_bytes(b"x")             # no time in the name: not a frame
    frames = demo.sequence_frames(folder)
    assert frames["minute"].tolist() == [-5, -1, 0, 5] and frames["position"].tolist() == [0, 1, 2, 3]
    assert frames["has_smoke"].tolist() == [False, False, True, True]
    assert demo.ignition_index(frames) == 2 and demo.ignition_index(frames.iloc[:2]) is None
    with pytest.raises(ValueError, match="no FIgLib frames"):
        demo.sequence_frames(tmp_path / "missing")


def test_sequence_thresholds_come_from_memory_json(tmp_path):
    path = tmp_path / "memory.json"
    with pytest.raises(FileNotFoundError, match="memory.py"):
        demo.sequence_thresholds(path)
    info = {"thresholds": {"budget": {"memory_full": 0.21, "yolo_tuned": 0.55}, "as_yolo": {"yolo_tuned": 0.33, "memory_full": 0.02}}}
    path.write_text(json.dumps(info))
    assert demo.sequence_thresholds(path) == {"ours": 0.21, "tuned": 0.33, "same_budget": 0.55}
    del info["thresholds"]["budget"]["memory_full"]      # memory.py ran without the weak boxes
    path.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="--collect"):
        demo.sequence_thresholds(path)


def test_sequence_runs_yolo_once_per_frame_and_reports_progress(played):
    frames, _, model, seen = played
    assert len(model.calls) == len(frames) and seen == [(i, len(frames)) for i in range(1, len(frames) + 1)]
    assert {c["imgsz"] for c in model.calls} == {YOLO_IMG_SIZE} and {c["conf"] for c in model.calls} == {memory.WEAK_CONF}


def test_unreadable_frame_is_named(tmp_path):
    folder = write_sequence(tmp_path / "s", [-60, 60])
    (folder / "1600000060_p00060.jpg").write_bytes(b"not an image")
    with pytest.raises(ValueError, match="p00060"):
        demo.analyse_sequence(demo.sequence_frames(folder), FrameYolo([[], []]))


def test_yolo_repeats_the_false_alarm_and_the_memory_does_not(played):
    frames, decisions, _, _ = played
    last = len(frames) - 1
    assert demo.counts_until(frames, decisions["tuned"], last) == (4, 1.0)         # 7 quiet frames, 3 fill the memory
    assert demo.counts_until(frames, decisions["same_budget"], last) == (4, 1.0)   # the hill is above 0.58 too
    assert demo.counts_until(frames, decisions["ours"], last) == (0, 5.0)
    assert demo.counts_until(frames, decisions["tuned"], 2) == (0, None)
    assert demo.counts_until(frames, decisions["tuned"], 4) == (2, None)           # only up to the shown frame
    assert demo.counts_until(frames, decisions["ours"], 7) == (0, None)


def test_timeline_states(played):
    frames, decisions, _, _ = played
    assert demo.timeline_states(frames, decisions["tuned"]) == ["filling"] * 3 + ["false"] * 4 + ["found"] * 3
    assert demo.timeline_states(frames, decisions["ours"]) == ["filling"] * 3 + ["quiet"] * 5 + ["found"] * 2


def test_shown_boxes_and_the_box_for_the_change_window(played):
    frames, decisions, _, _ = played
    name = frames["rel_path"]
    assert demo.shown_boxes(decisions["tuned"], name[0], ours=False).empty
    assert demo.shown_boxes(decisions["ours"], name[0], ours=True)["alarm"].tolist() == [False]
    held = demo.shown_boxes(decisions["ours"], name[9], ours=True)     # the weak box holds the alarm
    assert held.set_index("yolo_conf")["alarm"].to_dict() == {0.6: False, 0.12: True}
    weak = held.index[held["yolo_conf"] == 0.12][0]
    assert demo.pick_box(held)["yolo_conf"] == 0.6 and demo.pick_box(held, weak)["yolo_conf"] == 0.12
    assert demo.pick_box(held, selected=-1)["yolo_conf"] == 0.6 and demo.pick_box(held.iloc[:0]) is None


@pytest.mark.parametrize("values, text", [
    ({"position": 1}, "memory is filling"),
    ({"memory": 0.7, "novelty": -0.1}, "seen before"),
    ({"yolo_conf": 0.16, "novelty": 0.16}, "too weak"),
    ({"yolo_conf": 0.12, "memory": 0.5, "novelty": -0.38}, "too weak"),
    ({}, "no pixel change"),
])
def test_reason_for_no_alarm(values, text):
    row = pd.Series({"position": 5, "yolo_conf": 0.6, "memory": 0.0, "novelty": 0.6, "pixel_change": 0.8} | values)
    assert demo.no_alarm_reason(row, 0.18) == text


def test_sequence_without_any_box(tmp_path):
    frames = demo.sequence_frames(write_sequence(tmp_path / "s", SECONDS[-5:]))
    decisions = demo.sequence_decisions(demo.analyse_sequence(frames, FrameYolo([[]] * 5)), THRESHOLDS)
    for table in decisions.values():
        assert demo.counts_until(frames, table, 4) == (0, None)
        assert demo.timeline_states(frames, table) == ["filling"] * 3 + ["quiet"] * 2


def test_sequence_texts():
    assert demo.minute_text(-12.0) == "12 min before ignition" and demo.minute_text(5.0) == "5 min after ignition"
    assert demo.minute_text(0) == "at ignition"
    assert demo.counts_text(7, None) == "False alarms: 7     First alarm: none yet"
    assert demo.counts_text(0, 5.0) == "False alarms: 0     First alarm: 5 min after ignition"


def test_change_panel_shows_what_the_rule_measured(played):
    frames, decisions, _, _ = played
    images = [demo.read_image(p) for p in frames["path"]]
    now, old, heat, ratio = demo.change_panel(images[8], images[5:8], tuple(SMOKE), size=320)
    assert now.shape == old.shape == heat.shape == (320, 320, 3)
    row = decisions["ours"].query("position == 8 and yolo_conf == 0.5").iloc[0]
    assert ratio == pytest.approx(row["pixel_change"]) and ratio > memory.PIXEL_RATIO
    inside, ring = motion.box_and_ring(SMOKE)
    small = cv2.resize(heat, (motion.CROP, motion.CROP)).sum(axis=2)
    assert small[inside].mean() > 2 * small[ring].mean()
    assert demo.change_panel(images[0], [], tuple(SMOKE)) is None
