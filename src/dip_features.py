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
"""
import argparse

import cv2
import numpy as np
import pandas as pd
from skimage.feature import graycomatrix, graycoprops
from skimage.measure import shannon_entropy
from tqdm import tqdm

from config import CANDIDATES_DIR, DATA_DIR, FEATURES_DIR

DCP_PATCH = 15        # local-minimum window of the dark channel, in pixels
GLCM_LEVELS = 32
TEXTURE_SIZE = 64     # crops are resized to this before GLCM / FFT
FFT_HF_RADIUS = 12    # frequencies farther than this from the centre count as "high"
SURROUND_PAD = 0.2    # ring width as a fraction of the box size (at least 4 px)


def dark_channel(img_bgr, patch=DCP_PATCH):
    """Dark Channel Prior: min over channels, then a patch x patch minimum filter."""
    min_rgb = np.min(img_bgr, axis=2)
    patch = max(1, min(patch, min(img_bgr.shape[:2])))
    if patch % 2 == 0:
        patch -= 1
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(patch, 1), max(patch, 1)))
    return cv2.erode(min_rgb, kernel)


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


def extract_roi_dip_features(img_bgr, box):
    """Classical features of one candidate box [x1, y1, x2, y2]. None if the box is tiny."""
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

    return {**color_feats, **edge_feats, **texture_feats, **spatial_feats}


FEATURE_NAMES = list(extract_roi_dip_features(
    np.zeros((32, 32, 3), dtype=np.uint8), [8, 8, 24, 24]).keys())


def build_feature_table(split):
    """Add the classical features to every candidate of a split."""
    cand = pd.read_csv(CANDIDATES_DIR / f"{split}_candidates.csv")
    rows, last_path, last_img = [], None, None
    for row in tqdm(cand.itertuples(index=False), total=len(cand), desc=f"DIP features ({split})"):
        if row.rel_path != last_path:
            last_img = cv2.imread(str(DATA_DIR / row.rel_path))
            last_path = row.rel_path
        if last_img is None:
            continue
        feats = extract_roi_dip_features(last_img, [row.x1, row.y1, row.x2, row.y2])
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
