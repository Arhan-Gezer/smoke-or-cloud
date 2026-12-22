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
    t = mem.add_memory(candidates(f, [(HILL, 0.6, -99, 99)]), f)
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


def test_figures_are_written(tmp_path):
    f = mem.figlib_frames(images())
    t = mem.add_memory(candidates(f, [(HILL, 0.6, -99, 99), (SMOKE, 0.5, 4, 99)]), f)
    curve = pd.DataFrame([{"method": m, "threshold": th, **mem.measure(f, t, m, th, "held_out")}
                          for m, *_ in mem.CURVES for th in (0.2, 0.4)])
    mem.plot_curve(curve, {"memory_hold": mem.measure(f, t, "memory_hold", 0.2, "held_out")}, tmp_path / "c.png")
    mem.plot_timeline(f, t, {"a": mem.decide(t, "yolo_tuned", 0.32), "b": mem.decide(t, "memory_hold", 0.2)}, tmp_path / "t.png")
    assert (tmp_path / "c.png").stat().st_size > 5000 and (tmp_path / "t.png").stat().st_size > 5000
