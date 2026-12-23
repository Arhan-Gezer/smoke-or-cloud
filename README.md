# Smoke or Cloud

COMP 4360 Digital Image Processing — final project.

> **Team members: start with [KURULUM.md](KURULUM.md)** (Turkish). It covers repository and
> Colab access, first run, local setup, the git workflow, what must not be done, and common
> errors. You can also hand it to a coding agent to set things up.

Camera-based wildfire detectors raise false alarms on clouds, fog and haze. This project
keeps a YOLO smoke detector at a low confidence threshold, so it misses as little smoke as
possible, and adds a second stage that checks every proposed box with classical
image-processing features and a LightGBM classifier. The question is whether those
features reject cloud and fog alarms without losing real smoke, and whether they do better
than simply raising YOLO's own threshold.

```
image ──► YOLO11s (conf ≥ 0.15) ──► candidate boxes ──► classical DIP features ──► LightGBM ──► smoke / false alarm
```

## Status

| Part | State |
|---|---|
| Data download (Pyro-SDIS v2.0, FIgLib sample) | done on Colab; archive on Drive |
| Splits by tower (`splits/manifest.csv`, 16,292 images, 26 Pyro-SDIS towers; all of FIgLib in `test`) | committed, last changed on 20.12.2026 (see Splits); do not regenerate |
| Stage 1: YOLO training and candidate extraction (prints candidate coverage) | trained again on 22.12.2026 at 1024 pixels for 50 epochs, with smoke-free images (DESIGN.md K31) |
| Stage 2: 28 classical features, LightGBM verifier | ported, four feature bugs fixed (below); threshold chosen by box-level F1 like the YOLO baseline (21.12.2026) |
| Extra feature groups (`src/features/`) | sky mask, horizon and ground contact, transmission map, box-vs-ring histogram distances: done (10 features, #10–#13) |
| Evaluation against a tuned YOLO baseline | rewritten; image-level confusion per source, FIgLib by minutes after ignition, ablation table (#18, #19) |
| Main verifier and cascade | `--ablation` picks the main verifier by out-of-fold box F1 and tunes the cascade "keep if YOLO is sure or the verifier says smoke"; a third threshold matches the recall of the tuned YOLO on the training towers (DESIGN.md K22, K23, K27) |
| Figures: predictions side by side, DIP step panels | done (`src/visualize.py`, #22); CLAHE helper only (#14) |
| Live demo | done (`src/web_demo.py` and `web/`, #30, DESIGN.md K30): several cameras at once, one fire frame by frame, any photo; offline in the browser. `src/demo.py` is the simpler backup window |
| Curves, same-recall comparison, gain and SHAP importance | done (`src/plots.py`, #20, #21) |
| Rule baseline (no learning): reject boxes above the horizon | done (`rule_horizon` row in `evaluate.py`, #35) |
| Failure cases and where the errors come from | done (`src/failures.py`, #23); categories are filled in by hand |
| 95 % intervals by tower, paired against the baseline | done (`src/uncertainty.py`) |
| Crop CNN: a small network looks at the box and its surroundings, YOLO and the CNN decide together | done (`src/crop_cnn.py`, #36, DESIGN.md K33) |
| Camera memory: no alarm for what already stood there in the last frames | done (`src/memory.py`, `src/motion.py`, #37, DESIGN.md K28, K29, K32); measured on the FIgLib sequences |
| Report and slides | [report](docs/report/report.pdf), [slides](docs/slides/presentation.pptx) |

## Results

Test set: 2,475 Pyro-SDIS images from 8 unseen towers and 3,914 FIgLib frames from 33 sites. Every
threshold was chosen on the verifier's training towers. False alarms: share of smoke-free images with
at least one box. Full log: `docs/deneyler.md` (22 and 23.12.2026, YOLO at 1024 pixels).

| Method | Precision | Recall | F1 | False alarms Pyro-SDIS | False alarms FIgLib |
|---|---|---|---|---|---|
| First YOLO (640 px), tuned | 0.570 | 0.501 | 0.533 | 33.5 % | 15.9 % |
| YOLO (1024 px), tuned (conf ≥ 0.19) | 0.636 | 0.559 | 0.595 | 18.2 % | 13.0 % |
| Tuned YOLO + horizon rule | 0.645 | 0.542 | 0.589 | 17.0 % | 11.8 % |
| DIP verifier at YOLO's training recall | 0.617 | 0.597 | 0.607 | 19.8 % | 14.7 % |
| Cascade | 0.635 | 0.564 | 0.597 | 18.2 % | 13.1 % |
| **YOLO + crop CNN** | 0.670 | 0.574 | **0.619** | 16.4 % | 10.6 % |

Only the crop CNN beats the tuned YOLO clearly (F1 +0.024, 95 % interval +0.013 to +0.039); it finds
2.2 points less smoke on FIgLib. The DIP verifier no longer changes F1 with the stronger YOLO, but at the
same recall (0.50) it still lowers false alarms on the Pyro-SDIS towers from 15.4 % to 12.4 %.

**Camera memory** compares a new box with the same place in the last three frames. Measured on 16 FIgLib
sites (107 fires) that were not used to choose the thresholds. Both methods got the same limit: at most
10 % of the tuning sequences with a false alarm. The first three frames only fill the memory:

| Method | Frames with a false alarm | Sequences with a false alarm | Fires found within 10 min | within 40 min |
|---|---|---|---|---|
| YOLO (conf ≥ 0.44) | 4.6 % | 9.4 % | 47.7 % | 68.2 % |
| **YOLO + camera memory** | 3.1 % | 10.4 % | **56.1 %** | **76.6 %** |

The gain in fires found is clear (+8.4 points, interval +2.5 to +15.1); the false alarms are not clearly
different. The rule was added after the first test results were known; the report says what was decided when.

## Repository layout

```
src/                  pipeline code (run with plain python, no notebook needed)
  config.py           paths (from environment variables) and parameters
  boxes.py            IoU and YOLO label helpers
  yolo_detector.py    Stage 1: train YOLO, extract candidate boxes
  dip_features.py     Stage 2a: classical features per candidate (28 features + modules below = 38)
  features/           extra feature groups, one file per group; picked up automatically
    common.py         shared helpers (dark channel, ring around a box, per-image cache)
  train_lgbm.py       Stage 2b: LightGBM verifier (grouped cross-validation), main verifier, cascade
  evaluate.py         test-set comparison, PR sweep
  preprocess.py       CLAHE
  visualize.py        report figures; predict_image() runs the whole pipeline on one image
  plots.py            PR and false-alarm curves, operating points, gain and SHAP importance
  failures.py         failure galleries, error sources (Stage 1 or 2)
  uncertainty.py      confidence intervals by tower, per-tower table
  crop_cnn.py         second opinion on one box: ConvNeXt on the crop, combined with YOLO's confidence
  memory.py           camera memory: the same place in the last frames (FIgLib sequences)
  motion.py           frame registration and subtraction: did this place really change?
  web_demo.py         live demo in the browser: watch room, one fire, check a photo; builds the fire packages
  demo.py             backup demo window (tkinter): pick a photo, see each candidate's decision, click for why
web/                  page of the browser demo (no library, no network; Barlow typeface, OFL)
scripts/
  download_pyro_sdis.py
  download_figlib.py
  make_splits.py      writes splits/manifest.csv
  feature_check.py    draws a feature module's map on real images (visual check)
  horizon_check.py    horizon accuracy on hand-annotated frames
  data_stats.py       split table, size and height of the smoke boxes
splits/manifest.csv   which image is in which split (committed once created)
notebooks/colab_runner.ipynb   thin runner for Colab
docs/deneyler.md      experiment log: every number in the report comes from here
docs/kaynak-notlari.md  sources behind the design choices and our own small checks
docs/report/, docs/slides/   report and presentation
tests/                pytest, runs without data or GPU
```

Data and outputs are **not** in git. Their locations come from two environment variables:

| Variable | Meaning | Default |
|---|---|---|
| `SOC_DATA_DIR` | raw datasets | `<repo>/data` |
| `SOC_OUTPUT_DIR` | candidates, features, models, metrics | `<repo>/outputs` |

## Data

| Dataset | Role | Size | Licence |
|---|---|---|---|
| [Pyro-SDIS v2.0](https://huggingface.co/datasets/pyronear/pyro-sdis) — 12,378 images from fixed cameras in France (2023–2025): 10,744 with smoke boxes (12,137 boxes) and 1,634 **false positives of the Pyronear detection system** with no boxes; at most 10 images per smoke sequence | YOLO training; true smoke and real false alarms for the verifier; box-level test | ~1.3 GB | Apache-2.0 |
| [HPWREN FIgLib](https://www.hpwren.ucsd.edu/FIgLib/) — 528 sequences from fixed cameras in California, one frame per minute, 40 min before and after ignition | test only. Frames before ignition: smoke-free scenes with clouds/haze (false-alarm rate on unseen cameras); frames after: image-level detection rate | sample of 200 sequences ≈ 1–1.5 GB | HPWREN data-use terms, credit https://www.hpwren.ucsd.edu/ |

Not used: [Pyro-SDIS-FINAL](https://huggingface.co/datasets/copelandlaris/pyro-sdis-FINAL), a
3LC-curated relabelling of Pyro-SDIS **v1.0** (33,636 images). Only 56 % of the v2.0 file names
exist in it, so its labels cannot replace the v2.0 ones (`download_pyro_sdis.py --curated`
checks this and stops). v2.0 is kept because its false-positive images are exactly the hard
negatives this project is about.

Splits (`scripts/make_splits.py`):

* Pyro-SDIS is split **by tower** into `yolo_train` 40 % / `lgbm_train` 40 % / `test` 20 %
  of the images. Camera names end with the viewing direction (`brison-20`, `brison-110` are two
  cameras on one tower), and some towers have a unit number before it (`nemours-01-100`).
  Every trailing number is dropped, and the partner is ignored, because one tower is listed
  under two partners with the same four cameras (`force-06/courmettes`, `sdis-07/courmettes`).
  The 213 camera entries come down to 26 towers. `yolo_val` is carved out of the YOLO towers
  by (tower, day).
* FIgLib never enters YOLO training (no boxes), and since 20.12.2026 all of it is test data.
  In `lgbm_train` it could only add smoke-free frames, and its frames are easy to recognise
  (timestamp, logos, fisheye corners), so the verifier could learn "looks like FIgLib ->
  false alarm". Kept out of training, it tests the system on cameras from another country.
* A tower never appears on two sides. The first notebook split single images at random,
  which put near-identical frames in training and test.
* The first version of `make_splits.py` (until 16.12.2026) kept the partner and the unit
  number in the key, so 7 towers were on two sides and 555 of the 2,476 Pyro-SDIS test images
  (22 %) came from towers seen in training. Results produced before that fix are not valid.

YOLO starts from COCO weights (`yolo11s.pt`). Do not start from Pyronear's published smoke
models: they were trained on Pyronear data and would leak into the test split.

## Running on Colab

Open `notebooks/colab_runner.ipynb` in Colab (File → Open notebook → GitHub) and run the
cells one by one. It mounts Drive and pulls this repo. On the first run it downloads the
datasets to the session's local disk and saves them to Drive as one archive
(`MyDrive/smoke-or-cloud/data/raw_snapshot.tar`); every later session unpacks that archive in
about a minute. Models and metrics are written to `MyDrive/smoke-or-cloud/outputs`.
Add a GitHub token as the Colab secret `GH_TOKEN` first.

The same steps by hand:

```bash
pip install -r requirements.txt
python scripts/download_pyro_sdis.py
python scripts/download_figlib.py --max-sequences 200
python scripts/make_splits.py                 # once; commit splits/manifest.csv
python src/yolo_detector.py --train           # Stage 1
python src/dip_features.py                    # Stage 2a
python src/train_lgbm.py                      # Stage 2b, with yolo_conf
python src/train_lgbm.py --no-yolo-conf       # Stage 2b, classical features only
python src/train_lgbm.py --ablation           # every feature group in / out, then the main verifier and cascade
python src/evaluate.py
python src/plots.py                          # curves, operating points, importance, SHAP
python src/visualize.py --predictions 12 --dip-panel-auto 4   # figures/predictions, figures/dip_panel
python src/failures.py                       # failure galleries; fill in category in metrics/failure_cases.csv
python src/uncertainty.py                    # confidence intervals by tower
python src/crop_cnn.py --train               # crop CNN (GPU, about 30 min), then its test results
python src/memory.py --collect               # once per YOLO model: weak boxes and pixel change on the FIgLib frames
python src/memory.py                         # camera memory: tuning, tables, figures
python scripts/horizon_check.py              # horizon accuracy on 27 hand-annotated frames
```

Live demo on a laptop (no internet needed once the models are copied into `outputs/models/`):

```bash
python src/web_demo.py --build california outputs/demo/sequences --title "Southern California"   # once per YOLO model
python src/web_demo.py          # opens the browser; space: play/pause, arrows: one picture, 1 2 3: YOLO / stricter / ours

python src/demo.py --check      # lists missing model files
python src/demo.py              # photos from outputs/demo/; arrows: next/previous, space: YOLO alone
python src/demo.py --sequence outputs/demo/sequences/<name>   # one FIgLib fire frame by frame: YOLO alone against our system
```

## Tests

```bash
python -m pytest -q
```

They use synthetic data, so they run anywhere in a few seconds. Run them before every push.

## Fixes compared with the first notebook

* **Data:** the Roboflow fire-smoke set had boxes and class names drawn into the pixels
  (screenshots of another detector), and random image-level splits leaked augmented copies
  into the test set. Replaced with Pyro-SDIS and FIgLib and tower-level splits.
* **`surround_v_diff`:** the "surround" region contained the box itself, so the contrast
  came out about half its true value. Now a ring around the box.
* **`dark_channel_*`:** was only the per-pixel minimum of B, G, R. Now the Dark Channel
  Prior with a 15×15 local minimum (He et al., 2009).
* **Hue:** a plain mean of a circular value. Now a saturation-weighted circular mean.
* **GLCM:** 256 grey levels on a 64×64 crop left the matrix almost empty. Now 32 levels.
* **Verifier CV:** folds are grouped by tower (FIgLib: by site), and classes are weighted.
* **Evaluation:** the baseline is YOLO with its threshold tuned on `lgbm_train`, not only the
  raw 0.15 threshold; false alarms are also reported per smoke-free image.

## Team workflow

Full step-by-step guide, rules and troubleshooting: [KURULUM.md](KURULUM.md).

* Work on a branch, open a pull request into `main`. Commit messages in Turkish, short.
* Never commit data, model weights, outputs or API keys (`.gitignore` covers the usual paths).
* Clear notebook outputs before committing.
* Run `pytest` before pushing.
* Every number that goes into the report or the slides comes from `docs/deneyler.md`.
