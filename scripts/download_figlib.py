"""Download a sample of HPWREN FIgLib frames (fixed cameras, California).

Source: https://www.hpwren.ucsd.edu/FIgLib/ (528 sequences, >100 GB in full).
Each sequence holds one frame per minute from 40 minutes before to 40 minutes after the
plume becomes visible. The file name carries the offset in seconds from that moment.

What the project uses it for:
  * frames before ignition (offset < 0) are smoke-free scenes from real wildfire cameras,
    with clouds, haze and fog -> hard negatives and false-alarm measurement
  * frames after ignition (offset > 0) contain smoke but have no boxes -> image-level
    detection rate only

Result (under --out, default $SOC_DATA_DIR/raw/figlib):
    images/<sequence>/<timestamp>_<m|p><offset>.jpg   resized so the long side is --resize px
    metadata.csv

Credit: data courtesy of HPWREN, https://www.hpwren.ucsd.edu/ (see their data-use terms).
Re-running skips frames that already exist.
"""
import argparse
import csv
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import quote

import cv2
import numpy as np
import requests
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import FIGLIB_DIR, RANDOM_SEED  # noqa: E402

BASE_URL = "https://cdn.hpwren.ucsd.edu/HPWREN-FIgLib-Data/"
SEQUENCE_RE = re.compile(r"(\d{8}_[A-Za-z0-9.\-]+(?:_[A-Za-z0-9.\-]+)+)/index\.html")
FRAME_RE = re.compile(r"(\d{9,11})_(%2B|\+|-)(\d{5})\.jpg")
META_FIELDS = ["image_name", "sequence", "camera", "site", "offset_s", "has_smoke", "rel_image"]


def parse_sequences(index_html):
    """Sequence directory names in the order they appear in the FIgLib index."""
    seen, out = set(), []
    for name in SEQUENCE_RE.findall(index_html):
        if name not in seen:
            seen.add(name)
            out.append(name)
    return out


def parse_frames(sequence_html):
    """[(timestamp, offset_seconds)] sorted by offset."""
    frames = {}
    for ts, sign, value in FRAME_RE.findall(sequence_html):
        offset = -int(value) if sign == "-" else int(value)
        frames[(ts, offset)] = None
    return sorted(frames, key=lambda f: f[1])


def camera_of(sequence):
    """'20170708_Whittier_syp-n-mobo-m' -> ('syp-n-mobo-m', 'syp')"""
    camera = sequence.split("_")[-1]
    return camera, camera.split("-")[0]


def select_frames(frames, stride, min_gap):
    """Every `stride`-th frame on each side of ignition, skipping |offset| < min_gap seconds."""
    before = [f for f in frames if f[1] <= -min_gap]
    after = [f for f in frames if f[1] >= min_gap]
    return before[::-1][::stride][::-1] + after[::stride]


def frame_url(sequence, ts, offset):
    sign = "+" if offset >= 0 else "-"
    return f"{BASE_URL}{sequence}/" + quote(f"{ts}_{sign}{abs(offset):05d}.jpg")


def local_name(ts, offset):
    return f"{ts}_{'p' if offset >= 0 else 'm'}{abs(offset):05d}.jpg"


def fetch(session, url, retries=3):
    for attempt in range(retries):
        try:
            r = session.get(url, timeout=60)
            r.raise_for_status()
            return r
        except requests.RequestException:
            if attempt == retries - 1:
                raise
            time.sleep(2 * (attempt + 1))


def download_frame(session, url, dest, max_side):
    if dest.exists():
        return True
    data = np.frombuffer(fetch(session, url).content, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        return False
    scale = max_side / max(img.shape[:2])
    if scale < 1:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    dest.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dest), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=FIGLIB_DIR)
    parser.add_argument("--max-sequences", type=int, default=200,
                        help="random sample of sequences (0 = all 528)")
    parser.add_argument("--stride", type=int, default=4, help="keep every n-th frame (1 frame = 1 minute)")
    parser.add_argument("--min-gap", type=int, default=60,
                        help="skip frames closer than this many seconds to ignition")
    parser.add_argument("--resize", type=int, default=1280, help="long side in pixels")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    session = requests.Session()
    sequences = parse_sequences(fetch(session, BASE_URL + "index.html").text)
    if not sequences:
        raise SystemExit("No sequences found; the FIgLib index format may have changed.")
    if args.max_sequences and args.max_sequences < len(sequences):
        sequences = sorted(random.Random(RANDOM_SEED).sample(sequences, args.max_sequences))
    print(f"{len(sequences)} sequences selected")

    jobs, rows = [], []
    for seq in tqdm(sequences, desc="Listing sequences"):
        frames = select_frames(parse_frames(fetch(session, f"{BASE_URL}{seq}/index.html").text),
                               args.stride, args.min_gap)
        camera, site = camera_of(seq)
        for ts, offset in frames:
            name = local_name(ts, offset)
            rel = f"images/{seq}/{name}"
            jobs.append((frame_url(seq, ts, offset), args.out / rel))
            rows.append({"image_name": f"{seq}/{name}", "sequence": seq, "camera": camera,
                         "site": site, "offset_s": offset, "has_smoke": int(offset > 0),
                         "rel_image": rel})

    failed = set()
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(download_frame, session, url, dest, args.resize): dest for url, dest in jobs}
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Downloading frames"):
            try:
                if not fut.result():
                    failed.add(futures[fut])
            except requests.RequestException:
                failed.add(futures[fut])

    rows = [r for r in rows if args.out / r["rel_image"] not in failed]
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "metadata.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=META_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    neg = sum(1 for r in rows if not r["has_smoke"])
    print(f"{len(rows)} frames ({neg} before ignition, {len(rows) - neg} after), "
          f"{len(failed)} failed -> {args.out}")


if __name__ == "__main__":
    main()
