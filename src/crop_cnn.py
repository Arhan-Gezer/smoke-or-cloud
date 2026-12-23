"""Second opinion on one box: a small CNN looks at the crop, a logistic rule adds YOLO's confidence.

    python src/crop_cnn.py --train     # needs a GPU, about half an hour; writes models/crop_cnn*.{pt,json}
    python src/crop_cnn.py             # measures the saved scores on test

The network (ConvNeXt-Tiny, ImageNet weights) sees the box twice: close up and with its surroundings.
It is trained on the lgbm_train towers in 5 folds of whole towers, so every score used for choosing
the rule comes from a network that has never seen that tower. Alone it is weaker than YOLO's own
confidence; together they are better, because they make different mistakes. The threshold is the one
that finds as much smoke as the tuned YOLO on lgbm_train (the rule of DESIGN.md K27).
"""
import argparse
import json
import time

import cv2
import numpy as np
import pandas as pd

from config import CANDIDATES_DIR, DATA_DIR, FEATURES_DIR, METRICS_DIR, MODELS_DIR, RANDOM_SEED

SIZE = 224
NEAR, WIDE = (1.6, 48), (4.0, 200)      # crop side = factor x the longer box side, but at least this many pixels
FOLDS, EPOCHS, BATCH, RATE = 5, 4, 16, 1e-4
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)      # ImageNet
RULE_FILE = "crop_cnn.json"
KEY = ["rel_path", "x1", "y1", "x2", "y2"]


# --- crops -----------------------------------------------------------------------------------------

def crop(img, box, factor, min_side):
    """Square crop around the box, resized to SIZE; outside the picture the border pixel is repeated."""
    side = int(round(max(factor * max(box[2] - box[0], box[3] - box[1]), min_side)))
    x, y = int(round((box[0] + box[2] - side) / 2)), int(round((box[1] + box[3] - side) / 2))
    h, w = img.shape[:2]
    pad = max(0, -x, -y, x + side - w, y + side - h)
    if pad:
        img, x, y = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE), x + pad, y + pad
    out = img[y:y + side, x:x + side]
    return cv2.resize(out, (SIZE, SIZE), interpolation=cv2.INTER_AREA if side > SIZE else cv2.INTER_CUBIC)[:, :, ::-1]


def two_views(img, boxes):
    """(near, wide) as uint8 arrays n x SIZE x SIZE x 3, RGB."""
    return tuple(np.stack([crop(img, b, *view) for b in boxes]) for view in (NEAR, WIDE))


def load_crops(table):
    near = np.zeros((len(table), SIZE, SIZE, 3), np.uint8)
    wide, last, img = near.copy(), None, None
    for i, r in enumerate(table.itertuples(index=False)):
        if r.rel_path != last:
            img, last = cv2.imread(str(DATA_DIR / r.rel_path)), r.rel_path
            if img is None:
                raise FileNotFoundError(f"cannot read {DATA_DIR / r.rel_path}")
        near[i], wide[i] = (v[0] for v in two_views(img, [(r.x1, r.y1, r.x2, r.y2)]))
    return near, wide


# --- network ---------------------------------------------------------------------------------------

def convnext(pretrained=True):
    """ConvNeXt-Tiny without its last layer, and the length of what it returns."""
    import torch
    import torchvision
    weights = torchvision.models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
    net = torchvision.models.convnext_tiny(weights=weights)
    net.classifier[2] = torch.nn.Identity()
    return net, 768


def two_view_net(backbone=convnext, **kwargs):
    """One shared network looks at the box and at its surroundings; one number comes out."""
    import torch

    class TwoView(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.net, length = backbone(**kwargs)
            self.head = torch.nn.Sequential(torch.nn.Dropout(0.3), torch.nn.Linear(2 * length, 1))

        def forward(self, near, wide):
            return self.head(torch.cat([self.net(near), self.net(wide)], 1))[:, 0]
    return TwoView()


def to_tensor(crops, device):
    import torch
    mean, std = (torch.tensor(v, device=device).view(1, 3, 1, 1) for v in (MEAN, STD))
    return (torch.from_numpy(crops).to(device).permute(0, 3, 1, 2).float() / 255 - mean) / std


def predict(net, near, wide, device, batch=64):
    """P(smoke) per box, averaged over the crop and its mirror image."""
    import torch
    net.eval()
    out = [np.zeros(0)]
    with torch.no_grad():
        for i in range(0, len(near), batch):
            with torch.autocast(device, enabled=device == "cuda"):
                a, b = to_tensor(near[i:i + batch], device), to_tensor(wide[i:i + batch], device)
                out.append(torch.sigmoid((net(a, b) + net(a.flip(3), b.flip(3))) / 2).float().cpu().numpy())
    return np.concatenate(out)


def fit(near, wide, y, rows, device, seed, backbone=convnext, epochs=EPOCHS):
    """A network trained on the given rows: mirrored crops, random contrast and brightness."""
    import torch
    torch.manual_seed(seed)
    rng, smoke = np.random.default_rng(seed), float((y[rows] == 1).mean())
    net = two_view_net(backbone).to(device)
    steps = epochs * int(np.ceil(len(rows) / BATCH))
    optimiser = torch.optim.AdamW(net.parameters(), lr=RATE, weight_decay=0.05)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=RATE, total_steps=steps, pct_start=0.15)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    loss_of = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - smoke) / smoke, device=device))
    for _ in range(epochs):
        net.train()
        order = rng.permutation(rows)
        for i in range(0, len(order), BATCH):
            j = order[i:i + BATCH]
            a, b, n = to_tensor(near[j], device), to_tensor(wide[j], device), len(j)
            mirrored = (torch.rand(n, device=device) < 0.5)[:, None, None, None]
            gain = 1 + 0.4 * (torch.rand(n, 1, 1, 1, device=device) - 0.5)
            shift = 0.6 * (torch.rand(n, 1, 1, 1, device=device) - 0.5)
            a, b = (torch.where(mirrored, v.flip(3), v) * gain + shift for v in (a, b))
            with torch.autocast(device, enabled=device == "cuda"):
                loss = loss_of(net(a, b), torch.tensor(y[j], device=device, dtype=torch.float32))
            optimiser.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimiser)
            scaler.update()
            schedule.step()
    return net


# --- the rule: YOLO and the CNN together -------------------------------------------------------------

def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def combine(yolo_conf, cnn, rule):
    """P(smoke) from both opinions."""
    z = rule["yolo"] * logit(yolo_conf) + rule["cnn"] * logit(cnn) + rule["bias"]
    return 1 / (1 + np.exp(-z))


def fit_rule(yolo_conf, cnn, y):
    from sklearn.linear_model import LogisticRegression
    model = LogisticRegression().fit(np.c_[logit(yolo_conf), logit(cnn)], y)
    return {"yolo": float(model.coef_[0, 0]), "cnn": float(model.coef_[0, 1]), "bias": float(model.intercept_[0])}


def choose_rule(table, cnn, fold):
    """The rule fitted on all of lgbm_train, with a threshold chosen on out-of-fold scores."""
    from sklearn.metrics import roc_auc_score
    from train_lgbm import equal_recall_threshold, load_train_gt_boxes
    y, conf, oof = table["target"].to_numpy(), table["yolo_conf"].to_numpy(), np.zeros(len(table))
    for k in np.unique(fold):
        oof[fold == k] = combine(conf[fold == k], cnn[fold == k], fit_rule(conf[fold != k], cnn[fold != k], y[fold != k]))
    threshold, counts, t_yolo, yolo = equal_recall_threshold(table, oof, load_train_gt_boxes())
    return {**fit_rule(conf, cnn, y), "threshold": float(threshold), "yolo_threshold": float(t_yolo),
            "oof_auc": {"yolo": roc_auc_score(y, conf), "cnn": roc_auc_score(y, cnn), "both": roc_auc_score(y, oof)},
            "oof_boxes": {"both": counts, "yolo": yolo}}


# --- training ----------------------------------------------------------------------------------------

def train(backbone=convnext, epochs=EPOCHS):
    """Five networks, their scores for both splits and the rule."""
    import torch
    from sklearn.model_selection import StratifiedGroupKFold
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data, test = (pd.read_csv(CANDIDATES_DIR / f"{s}_candidates.csv") for s in ("lgbm_train", "test"))
    data = data[data["target"].notna()].reset_index(drop=True)
    print(f"{device} | reading {len(data)} + {len(test)} crops", flush=True)
    (near, wide), (test_near, test_wide) = load_crops(data), load_crops(test)
    y, towers = data["target"].to_numpy(), data["group"].astype(str).to_numpy()
    partly = (y == 0) & (data["max_gt_iou"].to_numpy() > 0)      # touches real smoke: no clean false alarm to learn from
    folds = max(2, min(FOLDS, len(set(towers[y == 0]))))
    cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=RANDOM_SEED)
    oof, fold, on_test = np.zeros(len(y)), np.zeros(len(y), int), np.zeros(len(test))
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for k, (rows, held) in enumerate(cv.split(np.zeros(len(y)), y, towers)):
        start = time.time()
        net = fit(near, wide, y, rows[~partly[rows]], device, RANDOM_SEED + k, backbone, epochs)
        torch.save({n: v.half().cpu() if v.is_floating_point() else v.cpu() for n, v in net.state_dict().items()},
                   MODELS_DIR / f"crop_cnn_{k}.pt")
        oof[held], fold[held] = predict(net, near[held], wide[held], device), k
        on_test += predict(net, test_near, test_wide, device) / folds
        del net
        print(f"fold {k + 1}/{folds}: towers {sorted(set(towers[held]))}, {(time.time() - start) / 60:.1f} min", flush=True)
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    data[KEY].assign(cnn=oof, fold=fold).to_csv(FEATURES_DIR / "crop_cnn_lgbm_train.csv", index=False)
    test[KEY].assign(cnn=on_test).to_csv(FEATURES_DIR / "crop_cnn_test.csv", index=False)
    rule = {"folds": folds, **choose_rule(data, oof, fold)}
    (MODELS_DIR / RULE_FILE).write_text(json.dumps(rule, indent=2))
    print("Out-of-fold AUC: " + ", ".join(f"{n} {v:.3f}" for n, v in rule["oof_auc"].items()))
    print(f"Rule: P(smoke) >= {rule['threshold']:.2f} | out-of-fold boxes {rule['oof_boxes']}")
    return rule


class CropCNN:
    """The saved networks for single pictures (the demo). The folds are averaged, as on test."""

    def __init__(self, models_dir=None, backbone=None, device="cpu"):
        import torch
        folder = models_dir or MODELS_DIR
        self.rule, self.device, self.nets = json.loads((folder / RULE_FILE).read_text()), device, []
        for k in range(self.rule["folds"]):
            net = two_view_net(backbone) if backbone else two_view_net(convnext, pretrained=False)
            net.load_state_dict({n: v.float() if v.is_floating_point() else v
                                 for n, v in torch.load(folder / f"crop_cnn_{k}.pt", map_location=device).items()})
            self.nets.append(net.to(device).eval())

    def prob(self, img, boxes, yolo_conf):
        """P(smoke) of every box: YOLO and the CNN together."""
        if len(boxes) == 0:
            return np.zeros(0)
        near, wide = two_views(img, boxes)
        return combine(yolo_conf, np.mean([predict(n, near, wide, self.device) for n in self.nets], axis=0), self.rule)


# --- measuring on test -------------------------------------------------------------------------------

def evaluate(draws=2000):
    """The rule against the tuned YOLO on test, with intervals over whole towers (as uncertainty.py)."""
    from boxes import load_gt_boxes
    from uncertainty import BASELINE, bootstrap, counts_by_group
    from yolo_detector import load_manifest
    rule = json.loads((MODELS_DIR / RULE_FILE).read_text())
    test, scores = pd.read_csv(CANDIDATES_DIR / "test_candidates.csv"), pd.read_csv(FEATURES_DIR / "crop_cnn_test.csv")
    if len(test) != len(scores) or not (test["rel_path"] == scores["rel_path"]).all():
        raise ValueError("crop_cnn_test.csv belongs to other candidates: run --train again")
    both, conf = combine(test["yolo_conf"], scores["cnn"], rule), test["yolo_conf"].to_numpy()
    images = load_manifest("test").reset_index(drop=True)
    gt = np.array([len(load_gt_boxes(DATA_DIR / r.label_rel_path, 1, 1)) if r.has_boxes else 0 for r in images.itertuples(index=False)])
    kept = {BASELINE: (conf >= rule["yolo_threshold"], conf), "yolo_cnn": (both >= rule["threshold"], both)}
    result = bootstrap({n: counts_by_group(test, k, s, images, gt) for n, (k, s) in kept.items()}, draws)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    result.round(4).to_csv(METRICS_DIR / "crop_cnn_ci.csv", index=False)
    print(result.round(3).to_string(index=False))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train", action="store_true", help="train the five networks first (GPU)")
    args = parser.parse_args()
    if args.train:
        train()
    evaluate()
