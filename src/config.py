"""Central settings for the Smoke-or-Cloud pipeline.

Paths come from environment variables so the same code runs on Colab
(data on Google Drive) and on a local machine:

    SOC_DATA_DIR    raw datasets (default: <repo>/data, ignored by git)
    SOC_OUTPUT_DIR  candidates, features, models, metrics (default: <repo>/outputs)

The split manifests in <repo>/splits are small CSV files and are committed,
so every team member trains and tests on exactly the same images.
"""
import os
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = Path(os.environ.get("SOC_DATA_DIR", REPO_DIR / "data"))
OUTPUT_DIR = Path(os.environ.get("SOC_OUTPUT_DIR", REPO_DIR / "outputs"))
SPLITS_DIR = REPO_DIR / "splits"

RAW_DIR = DATA_DIR / "raw"
PYRO_DIR = RAW_DIR / "pyro_sdis"
FIGLIB_DIR = RAW_DIR / "figlib"

CANDIDATES_DIR = OUTPUT_DIR / "candidates"
FEATURES_DIR = OUTPUT_DIR / "features"
MODELS_DIR = OUTPUT_DIR / "models"
METRICS_DIR = OUTPUT_DIR / "metrics"
FIGURES_DIR = OUTPUT_DIR / "figures"

MANIFEST_PATH = SPLITS_DIR / "manifest.csv"

RANDOM_SEED = 42

# Share of images per split. Groups (cameras / FIgLib sequences) never cross splits.
SPLIT_RATIOS = {"yolo_train": 0.40, "lgbm_train": 0.40, "test": 0.20}
YOLO_VAL_FRACTION = 0.15  # carved out of yolo_train by (camera, day) groups

# Stage 1: candidate proposals
# Start from COCO weights. Do NOT start from Pyronear's published smoke models:
# they were trained on Pyronear data and would leak into our test split.
YOLO_MODEL_WEIGHTS = "yolo11s.pt"
YOLO_IMG_SIZE = 1024       # 640 until 22.12.2026; small, distant plumes need the pixels (DESIGN.md K31)
YOLO_CONF_THRESHOLD = 0.15  # low on purpose: high recall, the verifier removes false alarms
YOLO_IOU_NMS = 0.45
# Early stopping off (0 = never stop early). The validation set is small and noisy; with
# patience 7 the 20.12.2026 run stopped at epoch 13, before the last 10 epochs where
# Ultralytics turns mosaic augmentation off (close_mosaic=10) and the model usually gains.
YOLO_PATIENCE = 0
# Smoke-free images are part of YOLO training since 22.12.2026 (DESIGN.md K31): fewer false alarms at
# the source. Stage 2 still gets 994 false alarms from the lgbm_train towers to learn from.
YOLO_INCLUDE_NEGATIVES = True

# A candidate is true smoke if it overlaps a ground-truth box by at least this IoU.
IOU_MATCH_THRESHOLD = 0.30
# Boxes under this share of the image area count as "small" in the coverage report:
# 0.05 % of 1280x720 is about 21x21 px, about 17x17 px once YOLO resizes to 1024.
SMALL_BOX_AREA_FRAC = 0.0005
