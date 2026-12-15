import io
import tarfile
from collections import Counter

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from download_figlib import camera_of, frame_url, local_name, parse_frames, parse_sequences, select_frames
from download_pyro_sdis import apply_curated_labels, convert_shard, normalise_label, parse_label, read_curated_labels


# --- FIgLib -----------------------------------------------------------------

INDEX_HTML = """
<a href="https://cdn.hpwren.ucsd.edu/HPWREN-FIgLib-Data/Tar/index.html">Tar</a>
<a href="https://cdn.hpwren.ucsd.edu/HPWREN-FIgLib-Data/20160604_FIRE_rm-n-mobo-c/index.html">20160604_FIRE_rm-n-mobo-c</a>
<a href="20170708_Whittier_syp-n-mobo-m/index.html">20170708_Whittier_syp-n-mobo-m</a>
<a href="20160604_FIRE_rm-n-mobo-c/index.html">duplicate</a>
"""

SEQ_HTML = """
<a href="1465063200_-02400.jpg">1465063200_-02400.jpg</a>
<a href="1465063260_-02340.jpg">1465063260_-02340.jpg</a>
<a href="1465065600_%2B00000.jpg">1465065600_+00000.jpg</a>
<a href="https://cdn.hpwren.ucsd.edu/HPWREN-FIgLib-Data/x/1465068000_%2B02400.jpg">last</a>
<a href="20160604-FIRE-rm-n-mobo-c.mp4">mp4</a>
"""


def test_parse_sequences_handles_absolute_relative_and_duplicates():
    assert parse_sequences(INDEX_HTML) == ["20160604_FIRE_rm-n-mobo-c", "20170708_Whittier_syp-n-mobo-m"]


def test_parse_frames_reads_signed_offsets():
    assert parse_frames(SEQ_HTML) == [("1465063200", -2400), ("1465063260", -2340),
                                      ("1465065600", 0), ("1465068000", 2400)]


def test_select_frames_skips_ignition_and_strides_each_side():
    frames = [(str(i), off) for i, off in enumerate(range(-2400, 2401, 60))]
    picked = select_frames(frames, stride=4, min_gap=60)
    offsets = [o for _, o in picked]
    assert 0 not in offsets
    assert -60 in offsets and 60 in offsets
    assert len(offsets) == 20


def test_names_and_urls():
    assert camera_of("20170708_Whittier_syp-n-mobo-m") == ("syp-n-mobo-m", "syp")
    assert local_name("1465068000", 2400) == "1465068000_p02400.jpg"
    assert local_name("1465063200", -2400) == "1465063200_m02400.jpg"
    assert frame_url("S", "1465068000", 2400).endswith("/S/1465068000_%2B02400.jpg")


# --- Pyro-SDIS --------------------------------------------------------------

def make_shard(path):
    image_type = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    table = pa.table({
        "image": pa.array([{"bytes": b"img-a", "path": None}, {"bytes": b"img-b", "path": None}],
                          type=image_type),
        "annotations": ["1 0.5 0.5 0.1 0.1\n1 0.2 0.2 0.1 0.1", ""],
        "image_name": ["sdis-07_brison-20_2024-01-31T15-13-55.jpg", "sdis-07_brison-20_2024-01-31T15-14-55.jpg"],
        "partner": ["sdis-07", "sdis-07"],
        "camera": ["brison-20", "brison-20"],
        "date": ["2024-01-31T15-13-55", "2024-01-31T15-14-55"],
    })
    pq.write_table(table, path)


def test_normalise_label_forces_class_zero():
    assert normalise_label("1 0.5 0.5 0.1 0.1\nbad line\n") == "0 0.5 0.5 0.1 0.1"


def test_parse_label_reads_several_boxes_on_one_line_and_counts_bad_lines():
    boxes, ids, bad = parse_label("0 0.1 0.1 0.2 0.2 0 0.5 0.5 0.1 0.1\n0 0.3 0.3 0.1 0.1 0.87\nbad")
    assert boxes == ["0 0.1 0.1 0.2 0.2", "0 0.5 0.5 0.1 0.1", "0 0.3 0.3 0.1 0.1"]
    assert ids == ["0", "0", "0"] and bad == 1


def test_convert_shard_writes_images_labels_and_metadata(tmp_path):
    shard = tmp_path / "train-00000.parquet"
    make_shard(shard)
    counter = Counter()
    rows = convert_shard(shard, tmp_path / "out", "train", counter)
    assert counter == Counter({"1": 2})
    assert [r["n_boxes"] for r in rows] == [2, 0]
    assert (tmp_path / "out/images/train/sdis-07_brison-20_2024-01-31T15-13-55.jpg").read_bytes() == b"img-a"
    assert (tmp_path / "out/labels/train/sdis-07_brison-20_2024-01-31T15-13-55.txt").exists()
    assert not (tmp_path / "out/labels/train/sdis-07_brison-20_2024-01-31T15-14-55.txt").exists()
    assert rows[1]["rel_label"] == ""


def make_curated_tar(path, labels):
    with tarfile.open(path, "w:gz") as tar:
        for name, text in labels.items():
            data = text.encode()
            info = tarfile.TarInfo(f"pyro-sdis-FINAL/labels/train/{name}.txt")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
            # macOS AppleDouble companion: binary, not UTF-8 (this crashed the first Colab run)
            junk = b"\x00\x05\x16\x07\x00\x02\x00\x00Mac OS X        \xa3\xb0\xff"
            info = tarfile.TarInfo(f"pyro-sdis-FINAL/labels/train/._{name}.txt")
            info.size = len(junk)
            tar.addfile(info, io.BytesIO(junk))
        img = tarfile.TarInfo("pyro-sdis-FINAL/images/train/ignored.jpg")
        img.size = 3
        tar.addfile(img, io.BytesIO(b"jpg"))


def test_curated_labels_replace_original(tmp_path):
    shard = tmp_path / "train-00000.parquet"
    make_shard(shard)
    rows = convert_shard(shard, tmp_path / "out", "train", Counter())
    tar_path = tmp_path / "final.tar.gz"
    make_curated_tar(tar_path, {
        "sdis-07_brison-20_2024-01-31T15-13-55": "",                      # curated: no smoke
        "sdis-07_brison-20_2024-01-31T15-14-55": "0 0.3 0.3 0.1 0.1\n",   # curated: smoke added
    })
    curated = read_curated_labels(tar_path)
    assert set(curated) == {"sdis-07_brison-20_2024-01-31T15-13-55", "sdis-07_brison-20_2024-01-31T15-14-55"}
    rows = apply_curated_labels(rows, tmp_path / "out", curated)
    assert [r["n_boxes"] for r in rows] == [0, 1]
    assert not (tmp_path / "out/labels/train/sdis-07_brison-20_2024-01-31T15-13-55.txt").exists()


def test_curated_labels_abort_when_names_do_not_match(tmp_path):
    shard = tmp_path / "train-00000.parquet"
    make_shard(shard)
    rows = convert_shard(shard, tmp_path / "out", "train", Counter())
    with pytest.raises(SystemExit):
        apply_curated_labels(rows, tmp_path / "out", {"some_other_name": "0 0.5 0.5 0.1 0.1"})
