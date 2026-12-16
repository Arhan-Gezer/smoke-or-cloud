"""Download Pyro-SDIS from Hugging Face and write it in Ultralytics YOLO layout.

Source: https://huggingface.co/datasets/pyronear/pyro-sdis (Apache-2.0, ~1.3 GB of parquet).
Version 2.0 (2026): 12,378 images, 10,744 with smoke, 1,634 false positives of the Pyronear
system with empty annotations.
Result (under --out, default $SOC_DATA_DIR/raw/pyro_sdis):

    images/{train,val}/<image_name>.jpg
    labels/{train,val}/<image_name>.txt     only for images that contain smoke
    metadata.csv                            image_name, partner, camera, date, n_boxes, paths

--curated replaces the labels with the 3LC-curated relabelling of v1.0
(https://huggingface.co/datasets/copelandlaris/pyro-sdis-FINAL, a 3.3 GB tar; only its label
files are used). It does NOT fit v2.0: only ~56 % of the v2.0 file names exist in it, so the
script stops without touching the labels. Kept for reference only.

On Colab the notebook runs this with SOC_DATA_DIR on the local disk and then archives raw/ to
Drive. Re-running skips images that already exist.
"""
import argparse
import csv
import io
import os
import sys
import tarfile
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import PYRO_DIR  # noqa: E402

REPO_ID = "pyronear/pyro-sdis"
CURATED_REPO_ID = "copelandlaris/pyro-sdis-FINAL"
CURATED_FILE = "pyro-sdis-FINAL.tar.gz"
META_FIELDS = ["image_name", "hf_split", "partner", "camera", "date", "n_boxes",
               "rel_image", "rel_label"]


def parse_label(text):
    """(boxes, class_ids, unreadable_lines) of a YOLO annotation string.

    Normally one box per line. A line whose token count is a multiple of 5 holds several
    boxes (class x y w h class x y w h ...); a line with 6+ tokens that is not a multiple
    of 5 is read as one box followed by extra values (e.g. a confidence).
    """
    boxes, ids, bad = [], [], 0
    for line in (text or "").strip().splitlines():
        parts = line.split()
        if not parts:
            continue
        if len(parts) < 5:
            bad += 1
            continue
        groups = [parts[i:i + 5] for i in range(0, len(parts), 5)] if len(parts) % 5 == 0 else [parts[:5]]
        for g in groups:
            ids.append(g[0])
            boxes.append("0 " + " ".join(g[1:5]))
    return boxes, ids, bad


def normalise_label(text):
    """YOLO lines with the class id forced to 0 (single class: smoke)."""
    return "\n".join(parse_label(text)[0])


def image_bytes(value):
    if isinstance(value, dict):
        return value.get("bytes")
    return value


def convert_shard(parquet_path, out_dir, hf_split, class_counter, stats=None):
    """Write the images and labels of one parquet shard. Returns metadata rows.

    stats (a Counter) collects rows / rows_with_text / boxes / unreadable_lines.
    """
    stats = stats if stats is not None else Counter()
    out_dir = Path(out_dir)
    img_dir = out_dir / "images" / hf_split
    lbl_dir = out_dir / "labels" / hf_split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    pf = pq.ParquetFile(parquet_path)
    columns = [c for c in ("image", "annotations", "image_name", "partner", "camera", "date")
               if c in pf.schema_arrow.names]
    for batch in pf.iter_batches(batch_size=256, columns=columns):
        for rec in batch.to_pylist():
            name = rec.get("image_name") or Path((rec.get("image") or {}).get("path", "")).name
            if not name:
                continue
            stem = Path(name).stem
            img_path = img_dir / f"{stem}.jpg"
            if not img_path.exists():
                img_path.write_bytes(image_bytes(rec["image"]))
            raw = rec.get("annotations") or ""
            boxes, ids, bad = parse_label(raw)
            class_counter.update(ids)
            stats.update(rows=1, rows_with_text=int(bool(raw.strip())), boxes=len(boxes),
                         unreadable_lines=bad)
            n_boxes = len(boxes)
            if n_boxes:
                (lbl_dir / f"{stem}.txt").write_text("\n".join(boxes) + "\n")
            rows.append({
                "image_name": f"{stem}.jpg", "hf_split": hf_split,
                "partner": rec.get("partner", ""), "camera": rec.get("camera", ""),
                "date": rec.get("date", ""), "n_boxes": n_boxes,
                "rel_image": f"images/{hf_split}/{stem}.jpg",
                "rel_label": f"labels/{hf_split}/{stem}.txt" if n_boxes else "",
            })
    return rows


def write_metadata(rows, out_dir):
    with open(Path(out_dir) / "metadata.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=META_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def read_curated_labels(tar_path):
    """{stem: label_text} for every label file in the curated tar (images are skipped).

    The archive was packed on macOS and contains AppleDouble files ("._<name>.txt") next to
    the real labels; they are binary and are skipped, as is anything that is not UTF-8.
    """
    labels, skipped = {}, Counter()
    with tarfile.open(tar_path, "r|gz") as tar:
        for member in tar:
            if not (member.isfile() and "/labels/" in f"/{member.name}" and member.name.endswith(".txt")):
                continue
            if Path(member.name).name.startswith("."):
                skipped["hidden/AppleDouble"] += 1
                continue
            try:
                labels[Path(member.name).stem] = tar.extractfile(member).read().decode("utf-8")
            except UnicodeDecodeError:
                skipped["not UTF-8"] += 1
    print(f"Curated archive: {len(labels)} label files read, skipped {dict(skipped) or 0}")
    return labels


def apply_curated_labels(rows, out_dir, curated, min_match=0.95):
    """Overwrite labels with the curated ones. Aborts if too few file names match."""
    stems = {Path(r["image_name"]).stem for r in rows}
    match = len(stems & set(curated)) / max(1, len(stems))
    print(f"Curated labels match {match:.1%} of the images")
    if match < min_match:
        raise SystemExit(f"Only {match:.1%} of file names match the curated release "
                         f"(need {min_match:.0%}). Labels left unchanged.")
    out_dir = Path(out_dir)
    for r in rows:
        stem = Path(r["image_name"]).stem
        if stem not in curated:
            continue
        label = normalise_label(curated[stem])
        lbl_path = out_dir / "labels" / r["hf_split"] / f"{stem}.txt"
        if label:
            lbl_path.write_text(label + "\n")
        elif lbl_path.exists():
            lbl_path.unlink()
        r["n_boxes"] = len(label.splitlines()) if label else 0
        r["rel_label"] = f"labels/{r['hf_split']}/{stem}.txt" if label else ""
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=PYRO_DIR)
    parser.add_argument("--cache", type=Path, default=Path(os.environ.get("HF_HOME", "/tmp/hf_cache")),
                        help="where the parquet shards are cached (keep it off Google Drive)")
    parser.add_argument("--curated", action="store_true", help="use the 3LC-curated labels")
    args = parser.parse_args()

    from huggingface_hub import hf_hub_download, snapshot_download

    local = Path(snapshot_download(REPO_ID, repo_type="dataset", allow_patterns=["data/*.parquet"],
                                   cache_dir=str(args.cache)))
    shards = sorted((local / "data").glob("*.parquet"))
    if not shards:
        raise SystemExit("No parquet shards found; the dataset layout on Hugging Face may have changed.")

    rows, counter, stats = [], Counter(), Counter()
    for shard in tqdm(shards, desc="Parquet shards"):
        hf_split = "val" if shard.name.startswith("val") else "train"
        rows += convert_shard(shard, args.out, hf_split, counter, stats)
    print(f"Source annotations: {stats['rows']} rows, {stats['rows_with_text']} with annotation "
          f"text, {stats['boxes']} boxes, {stats['unreadable_lines']} unreadable lines")
    print(f"Class ids in the source annotations: {dict(counter)} (all written as 0 = smoke)")
    write_metadata(rows, args.out)  # written now too, so a failure below does not lose it

    if args.curated:
        tar_path = hf_hub_download(CURATED_REPO_ID, CURATED_FILE, repo_type="dataset",
                                   cache_dir=str(args.cache))
        rows = apply_curated_labels(rows, args.out, read_curated_labels(tar_path))

    write_metadata(rows, args.out)
    with_smoke = sum(1 for r in rows if r["n_boxes"])
    cameras = len({(r["partner"], r["camera"]) for r in rows})
    print(f"{len(rows)} images ({with_smoke} with smoke, {len(rows) - with_smoke} without) "
          f"from {cameras} cameras -> {args.out}")


if __name__ == "__main__":
    main()
