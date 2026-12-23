import pandas as pd
import pytest

import data_stats
import plots


def fake(tmp_path):
    rows = []
    for i, (split, source, label) in enumerate((("yolo_train", "pyro_sdis", "0 0.5 0.4 0.1 0.2"), ("lgbm_train", "pyro_sdis", "0 0.5 0.6 0.01 0.02\n0 0.5 0.5 0.1 0.1"),
                                                ("test", "pyro_sdis", ""), ("test", "figlib", None))):
        name = f"labels/{i}.txt"
        if label is not None:
            (tmp_path / "labels").mkdir(exist_ok=True)
            (tmp_path / name).write_text(label)
        rows.append({"label_rel_path": name if label is not None else float("nan"), "source": source, "group": f"g{i}", "split": split,
                     "has_boxes": bool(label), "has_smoke": bool(label) or source == "figlib"})
    return pd.DataFrame(rows)


def test_split_table_counts_images_and_groups(tmp_path):
    t = data_stats.split_table(fake(tmp_path))
    assert t.loc[("test", "pyro_sdis")].to_dict() == {"images": 1, "smoke": 0, "smoke_free": 1, "groups": 1}
    assert t.index[0] == ("yolo_train", "pyro_sdis") and t["images"].sum() == 4


def test_boxes_have_area_and_height(tmp_path):
    b = data_stats.smoke_boxes(fake(tmp_path), tmp_path)
    assert b["area"].tolist() == pytest.approx([0.02, 0.0002, 0.01]) and b["centre_y"].tolist() == pytest.approx([0.4, 0.6, 0.5])
    assert (b["area"] < data_stats.SMALL).sum() == 1


def test_overview_is_written(tmp_path, monkeypatch):
    monkeypatch.setattr(plots, "FIGURES_DIR", tmp_path)
    m = fake(tmp_path)
    assert data_stats.plot_overview(data_stats.split_table(m), data_stats.smoke_boxes(m, tmp_path)).exists()
