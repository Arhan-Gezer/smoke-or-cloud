"""Camera memory on small made-up sequences: what is new raises an alarm, what stood there does not."""
import numpy as np
import pandas as pd
import pytest

import memory as mem

HILL, SMOKE = (100, 100, 140, 130), (400, 200, 430, 240)


def images(groups=("figlib/aa", "figlib/bb"), minutes=range(-24, 25, 4)):
    rows = []
    for g in groups:
        for m in minutes:
            if m == 0:
                continue
            name = f"{g[-2:]}_seq/1000_{'p' if m > 0 else 'm'}{abs(m) * 60:05d}.jpg"
            rows.append({"image_name": name, "rel_path": f"raw/{name}", "source": "figlib", "group": g,
                         "has_boxes": False, "has_smoke": m > 0})
    rows.append({"image_name": "x.jpg", "rel_path": "raw/x.jpg", "source": "pyro_sdis", "group": "tower",
                 "has_boxes": True, "has_smoke": True})
    return pd.DataFrame(rows)


def candidates(frames, boxes):
    """boxes: list of (box, confidence, first minute, last minute), put on every sequence."""
    rows = []
    for f in frames.itertuples():
        for b, conf, lo, hi in boxes:
            if lo <= f.minute <= hi:
                rows.append({"rel_path": f.rel_path, "x1": b[0], "y1": b[1], "x2": b[2], "y2": b[3], "yolo_conf": conf})
    return pd.DataFrame(rows)


def test_frames_are_ordered_and_only_figlib():
    f = mem.figlib_frames(images().sample(frac=1, random_state=0))
    assert set(f["group"]) == {"figlib/aa", "figlib/bb"}
    for _, s in f.groupby("sequence"):
        assert s["minute"].is_monotonic_increasing and s["position"].tolist() == list(range(len(s)))


def test_halves_are_whole_sites_and_do_not_depend_on_the_order():
    a = mem.site_halves(["c", "a", "b", "a", "d"])
    assert a == mem.site_halves(["d", "b", "a", "c"]) == {"a": "tuning", "b": "held_out", "c": "tuning", "d": "held_out"}


def test_standing_object_is_remembered_and_new_smoke_is_not():
    f = mem.figlib_frames(images())
    t = mem.add_memory(candidates(f, [(HILL, 0.6, -99, 99), (SMOKE, 0.5, 4, 99)]), f)
    hill, smoke = t[t["x1"] == HILL[0]], t[t["x1"] == SMOKE[0]]
    assert hill.loc[hill["position"] == 0, "novelty"].eq(0.6).all()          # nothing to remember yet
    assert hill.loc[hill["position"] > 0, "novelty"].abs().max() == 0
    assert smoke.groupby("sequence")["novelty"].first().eq(0.5).all()


def test_memory_reaches_back_only_n_frames():
    f = mem.figlib_frames(images())
    # seen once at -24 (position 0), again at -8 (position 4): the three frames before it are empty
    t = mem.add_memory(candidates(f, [(HILL, 0.6, -24, -24), (HILL, 0.5, -8, -8)]), f)
    assert t.loc[t["position"] == 4, "memory"].eq(0).all()
    t = mem.add_memory(candidates(f, [(HILL, 0.6, -24, -24), (HILL, 0.5, -12, -12)]), f)
    assert t.loc[t["position"] == 3, "memory"].eq(0.6).all()


def test_sequences_do_not_share_memory():
    f = mem.figlib_frames(images())
    c = candidates(f, [(HILL, 0.6, -99, 99)])
    c = c[~(c["rel_path"].str.contains("bb_seq") & (np.arange(len(c)) < len(c) - 1))]   # one box on bb, the last
    t = mem.add_memory(c, f)
    assert t.loc[t["sequence"] == "bb_seq", "memory"].eq(0).all()


def test_hold_keeps_growing_smoke_and_not_the_hill():
    f = mem.figlib_frames(images())
    t = mem.add_memory(candidates(f, [(HILL, 0.6, -99, 99), (SMOKE, 0.5, 4, 99)]), f)
    smoke = (t["x1"] == SMOKE[0]).to_numpy()
    plain, held = mem.decide(t, "memory", 0.2), mem.decide(t, "memory_hold", 0.2)
    assert plain[smoke].sum() == 2 and held[smoke].all()     # one start per sequence, then held
    assert not held[~smoke].any()


def test_no_alarm_while_the_memory_is_filling():
    f = mem.figlib_frames(images())
    t = mem.add_memory(candidates(f, [(HILL, 0.6, -99, 99)]).assign(pixel_change=5.0), f)
    for method in mem.METHODS:
        assert not mem.decide(t, method, 0.1)[(t["position"] < mem.MEMORY_FRAMES).to_numpy()].any()
    with pytest.raises(ValueError):
        mem.decide(t, "something", 0.1)


def test_measured_shares():
    f = mem.figlib_frames(images())
    t = mem.add_memory(candidates(f, [(HILL, 0.6, -99, -1), (SMOKE, 0.5, 8, 99)]), f)
    yolo, ours = mem.measure(f, t, "yolo_tuned", 0.32), mem.measure(f, t, "memory_hold", 0.2)
    assert yolo["false_frames"] == 1 and yolo["false_sequences"] == 1
    assert ours["false_frames"] == 0 and ours["false_sequences"] == 0
    assert yolo["found_5min"] == ours["found_5min"] == 0 and yolo["found_10min"] == ours["found_10min"] == 1
    assert ours["smoke_frames"] == pytest.approx(5 / 6)


def test_strict_count_ignores_alarms_at_an_old_place():
    f = mem.figlib_frames(images())
    t = mem.add_memory(candidates(f, [(HILL, 0.6, -99, 99), (SMOKE, 0.5, 8, 99)]), f)
    on, new = mem.decide(t, "yolo_tuned", 0.32), mem.new_places(f, t)
    assert mem.shares(mem.per_sequence(f, t, on).drop(columns="group").sum())["found_5min"] == 1      # the hill
    strict = mem.shares(mem.per_sequence(f, t, on & new).drop(columns="group").sum())
    assert strict["found_5min"] == 0 and strict["found_10min"] == 1                                     # the smoke
    assert strict["false_frames"] == 1                                                                  # before the fire nothing changes


def test_threshold_comes_from_the_tuning_half_only():
    f = mem.figlib_frames(images())
    c = candidates(f, [(HILL, 0.3, -8, -8)])
    held = f.loc[f["half"] == "held_out", "rel_path"]
    c.loc[c["rel_path"].isin(held), "yolo_conf"] = 0.9        # must not matter
    t = mem.add_memory(c, f)
    assert mem.choose_threshold(f, t, "memory_hold", 0.0) == 0.31
    assert mem.choose_threshold(f, t, "memory_hold", 1.0) == mem.THRESHOLD_GRID[0]


def test_intervals_are_paired():
    f = mem.figlib_frames(images(groups=tuple(f"figlib/{a}{a}" for a in "abcdef")))
    t = mem.add_memory(candidates(f, [(HILL, 0.6, -99, 99), (SMOKE, 0.5, 4, 99)]), f)
    tables = {m: mem.per_sequence(f, t, mem.decide(t, m, th)) for m, th in (("yolo_tuned", 0.32), ("memory_hold", 0.2))}
    ci = mem.site_intervals(tables, draws=50).set_index(["method", "metric"])
    row = ci.loc[("memory_hold", "false_frames")]
    assert row["diff"] == -1 and row["diff_low"] == -1 and row["diff_high"] == -1 and row["clear"]
    assert not ci.loc[("memory_hold", "smoke_frames"), "clear"]


def weak_table(boxes, change=2.0):
    f = mem.figlib_frames(images())
    c = candidates(f, boxes)
    return f, mem.build_tables(f, c[c["yolo_conf"] >= 0.15], c.assign(pixel_change=change))["weak"]


def test_weak_boxes_are_remembered_but_never_start_an_alarm():
    f, t = weak_table([(HILL, 0.12, -99, -1), (HILL, 0.40, 1, 99), (SMOKE, 0.12, -99, 99)])
    first = t[(t["x1"] == HILL[0]) & (t["yolo_conf"] == 0.40)].groupby("sequence")["novelty"].first()
    assert first.round(6).eq(0.28).all()                    # 0.40 minus the weak box that stood there
    on = mem.decide(t, "memory_weak", 0.05)
    assert not on[(t["x1"] == SMOKE[0]).to_numpy()].any()   # 0.12 is new at first, but too weak to start


def test_weak_boxes_keep_an_alarm_on_down_to_the_floor():
    for weak, held in ((0.12, True), (0.07, False)):
        f, t = weak_table([(SMOKE, 0.50, 4, 4), (SMOKE, weak, 8, 99)])
        on = mem.decide(t, "memory_weak", 0.3)
        assert on[(t["yolo_conf"] == 0.50).to_numpy()].all()
        assert on[(t["yolo_conf"] == weak).to_numpy()].all() == held


def test_an_alarm_needs_a_real_pixel_change():
    for change, starts in ((2.0, True), (1.0, False), (np.nan, False)):
        f, t = weak_table([(SMOKE, 0.50, 4, 99)], change)
        assert mem.decide(t, "memory_weak", 0.3).any()
        assert mem.decide(t, "memory_full", 0.3).any() == starts


def test_pixel_change_is_asked_only_once_per_alarm():
    f = mem.figlib_frames(images())
    c = candidates(f, [(SMOKE, 0.50, 4, 99)]).assign(pixel_change=1.0)
    c.loc[c["rel_path"].str.contains("p00240"), "pixel_change"] = 3.0      # the first frame with smoke
    t = mem.build_tables(f, c, c)["weak"]
    assert mem.decide(t, "memory_full", 0.3).all()


class FakeYolo:
    """Finds the bright rectangle: 0.5 when it is large, 0.08 when it is small."""
    def predict(self, source, conf, **_):
        import types
        ys, xs = np.where(source[..., 0] > 200)
        found = [] if not len(xs) else [[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]]
        confs = [0.5 if len(xs) > 900 else 0.08] if found else []
        def tensor(values):
            return types.SimpleNamespace(cpu=lambda: types.SimpleNamespace(numpy=lambda: values))
        return [types.SimpleNamespace(boxes=types.SimpleNamespace(
            xyxy=tensor(np.array(found, dtype=float).reshape(-1, 4)), conf=tensor(np.array(confs, dtype=float))))]


def test_collect_measures_change_only_where_an_alarm_may_start(tmp_path, monkeypatch):
    import cv2
    table = images(groups=("figlib/aa",), minutes=range(-8, 9, 4))
    ground = cv2.resize(np.random.default_rng(0).integers(40, 140, (90, 160), dtype=np.uint8), (1280, 720))
    for r in table[table["source"] == "figlib"].itertuples():
        img = np.dstack([ground] * 3)
        minute = mem.seconds_from_ignition(r.image_name) / 60
        if minute > 0:
            size = 40 if minute > 4 else 20
            img[300:300 + size, 500:500 + size] = 240
        path = tmp_path / r.rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 100])
    monkeypatch.setattr(mem, "DATA_DIR", tmp_path)
    monkeypatch.setattr(mem, "FEATURES_DIR", tmp_path / "features")
    monkeypatch.setattr(mem, "load_manifest", lambda split=None: table)
    out = mem.collect(FakeYolo())
    assert out["yolo_conf"].tolist() == [0.08, 0.5]
    assert np.isnan(out["pixel_change"].iloc[0]) and out["pixel_change"].iloc[1] > mem.PIXEL_RATIO
    assert len(pd.read_csv(tmp_path / "features" / mem.WEAK_FILE)) == 2


def test_figures_are_written(tmp_path):
    f = mem.figlib_frames(images())
    t = mem.add_memory(candidates(f, [(HILL, 0.6, -99, 99), (SMOKE, 0.5, 4, 99)]), f)
    curve = pd.DataFrame([{"method": m, "threshold": th, **mem.measure(f, t, m, th, "held_out")}
                          for m in ("yolo_tuned", "memory_hold") for th in (0.2, 0.4)])
    mem.plot_curve(curve, {"memory_hold": mem.measure(f, t, "memory_hold", 0.2, "held_out")}, tmp_path / "c.png")
    mem.plot_timeline(f, {"a": t.loc[mem.decide(t, "yolo_tuned", 0.32), "rel_path"],
                          "b": t.loc[mem.decide(t, "memory_hold", 0.2), "rel_path"]}, tmp_path / "t.png")
    assert (tmp_path / "c.png").stat().st_size > 5000 and (tmp_path / "t.png").stat().st_size > 5000
