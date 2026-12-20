"""Stage 2a: classical image-processing features for each candidate box.

Ported from the first notebook version, with four fixes:
  * surround_v_diff uses a ring around the box. The old code compared the box
    with an enlarged box that still contained the box itself, which roughly
    halved the contrast (see tests/test_dip_features.py).
  * dark_channel_* is the real Dark Channel Prior (He et al., 2009): per-pixel
    minimum over B, G, R followed by a local minimum filter (erosion). The old
    code skipped the local minimum.
  * Hue is circular (0 and 179 are both red), so its plain mean is meaningless.
    It is replaced by a saturation-weighted circular mean (cos, sin) and its
    concentration.
  * GLCM uses 32 grey levels instead of 256. A 64x64 crop has 4,096 pixels,
    far too few to fill a 256x256 co-occurrence matrix.

The 28 features above stay in this file. New feature groups live in src/features/<name>.py
and are picked up automatically when the file exists (see EXTRA_MODULE_NAMES); adding a
group needs no change here. Every such module defines

    GROUP = "sky"                                  # ablation group
    NAMES = ["sky_fraction", "sky_fraction_ring"]  # fixed order
    def extract(img_bgr, box, cache): ...          # dict with exactly the keys in NAMES
    def debug_image(img_bgr, boxes): ...           # BGR picture for scripts/feature_check.py

box is (x1, y1, x2, y2) in integer pixels, clipped to the image. cache is a dict shared by
all candidates of one image, for whole-image maps. An undefined value is np.nan, never 0.
"""
import argparse
import importlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from skimage.feature import graycomatrix, graycoprops
from skimage.measure import shannon_entropy
from tqdm import tqdm

from config import CANDIDATES_DIR, DATA_DIR, FEATURES_DIR
from features.common import DCP_PATCH, SURROUND_PAD, dark_channel  # noqa: F401  (re-exported)

GLCM_LEVELS = 32
TEXTURE_SIZE = 64     # crops are resized to this before GLCM / FFT
FFT_HF_RADIUS = 12    # frequencies farther than this from the centre count as "high"

# The 28 features computed in this file, by ablation group, in output order.
BASE_FEATURE_GROUPS = {
    "color": ["hsv_h_cos", "hsv_h_sin", "hsv_h_concentration", "hsv_s_mean", "hsv_s_std",
              "hsv_v_mean", "hsv_v_std", "lab_l_mean", "lab_a_mean", "lab_b_mean", "lab_b_std"],
    "haze": ["dark_channel_mean", "dark_channel_std"],
    "edges": ["sobel_mag_mean", "sobel_mag_std", "laplacian_var", "canny_density",
              "border_grad_ratio"],
    "texture": ["glcm_contrast", "glcm_homogeneity", "glcm_energy", "glcm_correlation",
                "shannon_entropy", "fft_hf_ratio"],
    "geometry": ["norm_yc", "aspect_ratio", "rel_area"],
    "context": ["surround_v_diff"],
}
BASE_FEATURE_NAMES = [name for names in BASE_FEATURE_GROUPS.values() for name in names]

# Extra feature modules, loaded from src/features/<name>.py when the file exists.
# The order is fixed: horizon reads the sky mask that sky puts into the cache.
EXTRA_MODULE_NAMES = ("sky", "horizon", "haze", "histogram")
FEATURES_PACKAGE_DIR = Path(__file__).resolve().parent / "features"


def load_extra_modules(names=EXTRA_MODULE_NAMES, package_dir=FEATURES_PACKAGE_DIR):
    """Import features.<name> for every name whose file exists and check its contract."""
    modules, seen = [], set(BASE_FEATURE_NAMES)
    for name in names:
        if not (Path(package_dir) / f"{name}.py").exists():
            continue
        mod = importlib.import_module(f"features.{name}")
        for attr in ("GROUP", "NAMES", "extract"):
            if not hasattr(mod, attr):
                raise AttributeError(f"src/features/{name}.py must define {attr}")
        clash = seen.intersection(mod.NAMES)
        if clash or len(set(mod.NAMES)) != len(mod.NAMES):
            raise ValueError(f"src/features/{name}.py: feature names must be unique, "
                             f"problem with {sorted(clash) or list(mod.NAMES)}")
        seen.update(mod.NAMES)
        modules.append(mod)
    return modules


def extra_features(mod, img_bgr, box, cache):
    """Call one extra module and return its features in NAMES order."""
    feats = mod.extract(img_bgr, box, cache)
    if set(feats) != set(mod.NAMES):
        raise ValueError(f"{mod.__name__}.extract returned {sorted(feats)}, "
                         f"expected exactly {list(mod.NAMES)}")
    return {name: float(feats[name]) for name in mod.NAMES}


EXTRA_MODULES = load_extra_modules()


def circular_hue_stats(h_ch, s_ch):
    """Saturation-weighted circular mean of OpenCV hue (0..179).

    Returns (cos, sin, concentration). Concentration is near 0 for grey or
    mixed-colour regions and near 1 when one hue dominates.
    """
    angles = h_ch.astype(np.float64) * (2.0 * np.pi / 180.0)
    weights = s_ch.astype(np.float64)
    total = weights.sum()
    if total < 1e-9:
        return 0.0, 0.0, 0.0
    c = float((weights * np.cos(angles)).sum() / total)
    s = float((weights * np.sin(angles)).sum() / total)
    r = float(np.hypot(c, s))
    if r < 1e-9:
        return 0.0, 0.0, 0.0
    return c / r, s / r, r


def ring_mean(gray, x1, y1, x2, y2, pad_x, pad_y):
    """Mean grey level of the ring between the box and the box enlarged by pad."""
    img_h, img_w = gray.shape[:2]
    sx1, sy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
    sx2, sy2 = min(img_w, x2 + pad_x), min(img_h, y2 + pad_y)
    mask = np.zeros((sy2 - sy1, sx2 - sx1), dtype=bool)
    mask[:, :] = True
    mask[y1 - sy1:y2 - sy1, x1 - sx1:x2 - sx1] = False
    if not mask.any():
        return None
    return float(gray[sy1:sy2, sx1:sx2][mask].mean())


def extract_roi_dip_features(img_bgr, box, cache=None):
    """Classical features of one candidate box [x1, y1, x2, y2]. None if the box is tiny.

    cache: dict shared by all candidates of the same image (whole-image maps of the extra
    modules are stored there). None means "no sharing".
    """
    img_h, img_w = img_bgr.shape[:2]
    x1 = max(0, int(round(box[0])))
    y1 = max(0, int(round(box[1])))
    x2 = min(img_w, int(round(box[2])))
    y2 = min(img_h, int(round(box[3])))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None

    roi_bgr = img_bgr[y1:y2, x1:x2]
    roi_gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    roi_hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    roi_lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB)

    # 1. Colour and illumination
    h_ch, s_ch, v_ch = cv2.split(roi_hsv)
    l_ch, a_ch, b_ch = cv2.split(roi_lab)
    hue_cos, hue_sin, hue_conc = circular_hue_stats(h_ch, s_ch)
    dark = dark_channel(roi_bgr)
    color_feats = {
        "hsv_h_cos": hue_cos,
        "hsv_h_sin": hue_sin,
        "hsv_h_concentration": hue_conc,
        "hsv_s_mean": float(np.mean(s_ch)),
        "hsv_s_std": float(np.std(s_ch)),
        "hsv_v_mean": float(np.mean(v_ch)),
        "hsv_v_std": float(np.std(v_ch)),
        "lab_l_mean": float(np.mean(l_ch)),
        "lab_a_mean": float(np.mean(a_ch)),
        "lab_b_mean": float(np.mean(b_ch)),
        "lab_b_std": float(np.std(b_ch)),
        "dark_channel_mean": float(np.mean(dark)),
        "dark_channel_std": float(np.std(dark)),
    }

    # 2. Edges and boundary sharpness
    gray_norm = roi_gray.astype(np.float32) / 255.0
    sobel_x = cv2.Sobel(gray_norm, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray_norm, cv2.CV_32F, 0, 1, ksize=3)
    sobel_mag = np.sqrt(sobel_x ** 2 + sobel_y ** 2)
    bh = max(1, int(0.15 * roi_gray.shape[0]))
    bw = max(1, int(0.15 * roi_gray.shape[1]))
    interior = sobel_mag[bh:-bh, bw:-bw]
    if interior.size > 0 and np.mean(interior) > 1e-6:
        border_grad_ratio = float(np.mean(sobel_mag) / np.mean(interior))
    else:
        border_grad_ratio = 1.0
    edge_feats = {
        "sobel_mag_mean": float(np.mean(sobel_mag)),
        "sobel_mag_std": float(np.std(sobel_mag)),
        "laplacian_var": float(cv2.Laplacian(gray_norm, cv2.CV_32F).var()),
        "canny_density": float(np.mean(cv2.Canny(roi_gray, 50, 150) > 0)),
        "border_grad_ratio": border_grad_ratio,
    }

    # 3. Texture and frequency
    small = cv2.resize(roi_gray, (TEXTURE_SIZE, TEXTURE_SIZE), interpolation=cv2.INTER_AREA)
    quantised = (small.astype(np.uint16) * GLCM_LEVELS // 256).astype(np.uint8)
    glcm = graycomatrix(quantised, distances=[1, 3], angles=[0, np.pi / 4, np.pi / 2],
                        levels=GLCM_LEVELS, symmetric=True, normed=True)
    spectrum = np.abs(np.fft.fftshift(np.fft.fft2(small.astype(np.float32))))
    centre = TEXTURE_SIZE // 2
    yy, xx = np.ogrid[:TEXTURE_SIZE, :TEXTURE_SIZE]
    radius = np.sqrt((xx - centre) ** 2 + (yy - centre) ** 2)
    texture_feats = {
        "glcm_contrast": float(np.mean(graycoprops(glcm, "contrast"))),
        "glcm_homogeneity": float(np.mean(graycoprops(glcm, "homogeneity"))),
        "glcm_energy": float(np.mean(graycoprops(glcm, "energy"))),
        "glcm_correlation": float(np.nan_to_num(np.mean(graycoprops(glcm, "correlation")))),
        "shannon_entropy": float(shannon_entropy(small)),
        "fft_hf_ratio": float(spectrum[radius > FFT_HF_RADIUS].sum() / (spectrum.sum() + 1e-6)),
    }

    # 4. Geometry and context
    box_w, box_h = float(x2 - x1), float(y2 - y1)
    pad_x = max(4, int(SURROUND_PAD * box_w))
    pad_y = max(4, int(SURROUND_PAD * box_h))
    full_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    ring = ring_mean(full_gray, x1, y1, x2, y2, pad_x, pad_y)
    spatial_feats = {
        "norm_yc": float(((y1 + y2) / 2.0) / img_h),
        "aspect_ratio": box_w / max(box_h, 1.0),
        "rel_area": (box_w * box_h) / float(img_w * img_h),
        "surround_v_diff": float(np.mean(roi_gray) - ring) if ring is not None else 0.0,
    }

    feats = {**color_feats, **edge_feats, **texture_feats, **spatial_feats}

    # 5. Extra feature groups (src/features/*.py)
    if EXTRA_MODULES:
        cache = {} if cache is None else cache
        for mod in EXTRA_MODULES:
            feats.update(extra_features(mod, img_bgr, (x1, y1, x2, y2), cache))
    return feats


FEATURE_GROUPS = {group: list(names) for group, names in BASE_FEATURE_GROUPS.items()}
for _mod in EXTRA_MODULES:
    FEATURE_GROUPS.setdefault(_mod.GROUP, []).extend(_mod.NAMES)
FEATURE_NAMES = BASE_FEATURE_NAMES + [name for _mod in EXTRA_MODULES for name in _mod.NAMES]


def build_feature_table(split):
    """Add the classical features to every candidate of a split."""
    cand = pd.read_csv(CANDIDATES_DIR / f"{split}_candidates.csv")
    rows, last_path, last_img, cache = [], None, None, {}
    for row in tqdm(cand.itertuples(index=False), total=len(cand), desc=f"DIP features ({split})"):
        if row.rel_path != last_path:
            last_img = cv2.imread(str(DATA_DIR / row.rel_path))
            last_path = row.rel_path
            cache = {}  # whole-image maps are computed once per image
        if last_img is None:
            continue
        feats = extract_roi_dip_features(last_img, [row.x1, row.y1, row.x2, row.y2], cache)
        if feats is not None:
            rows.append({**row._asdict(), **feats})
    out = pd.DataFrame(rows)
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FEATURES_DIR / f"{split}_features.csv"
    out.to_csv(out_path, index=False)
    print(f"[{split}] {len(out)} candidates x {len(FEATURE_NAMES)} features -> {out_path}")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--splits", nargs="+", default=["lgbm_train", "test"])
    args = parser.parse_args()
    for name in args.splits:
        build_feature_table(name)
