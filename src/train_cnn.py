"""Fine-tune a pretrained ResNet-18 to predict Pokémon types, with nested CV.

Uses the same outer folds as the random forest (data/splits.csv). For each
outer fold k:
    - training set:   outer training Pokémon not in inner fold 0
    - validation set: inner fold 0 of outer split k; used for early stopping
                      (macro average precision) and for choosing the
                      second-type threshold
    - test set:       outer fold k, predicted once with the best checkpoint
Every evolution family stays within one of the three sets.

Model
    ResNet-18 pretrained on ImageNet, final layer replaced by 18 outputs (one
    sigmoid per type), trained with binary cross-entropy weighted by each
    type's negative/positive ratio. The whole network is fine-tuned, with a
    smaller learning rate for the pretrained layers than for the new head.

Images
    Artwork is composited onto white, cropped to the Pokémon, padded to a
    square and resized to 224x224 (the same preparation as features.py).
    Augmentation: horizontal flips and small rotations, shifts and zooms.
    No color jitter, so color information is left intact.

Variants
    color      RGB images. Each fold's model is also evaluated on grayscale
               versions of its test images, measuring how much the trained
               model relies on color.
    grayscale  images converted to grayscale (copied to all 3 channels) for
               training, validation and testing.

Outputs (results/cnn_<variant>/)
    metrics.json, per_type.csv, predictions.csv, training_log.csv,
    threshold_curve.csv; models/cnn_<variant>_fold<k>.pt (weights)

Usage
    python src/train_cnn.py --variant color
    python src/train_cnn.py --variant grayscale
    python src/train_cnn.py --variant color --folds 0 --max-epochs 2   # quick test
"""

import argparse
import copy
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import average_precision_score
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.transforms import v2

from common import (DATA, IMAGES, RESULTS, ROOT, SEED, choose_threshold, full_metrics,
                    label_matrix, load_metadata, per_type_table, predict_types,
                    prediction_table)

IMG_SIZE = 224
BATCH_SIZE = 32
MAX_EPOCHS = 30
PATIENCE = 6              # stop after this many epochs without validation improvement
LR_BACKBONE = 1e-4
LR_HEAD = 1e-3
WEIGHT_DECAY = 1e-4
THRESH_GRID = np.arange(0.05, 0.96, 0.05)

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
# Same luminance weights as skimage.color.rgb2gray, used for the engineered features.
GRAY_WEIGHTS = torch.tensor([0.2125, 0.7154, 0.0721]).view(1, 3, 1, 1)

MODELS = ROOT / "models"


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------

def prepare_image(pokemon_id):
    """uint8 (3, 224, 224): composited on white, cropped to the Pokémon, square-padded."""
    arr = np.asarray(Image.open(IMAGES / f"{pokemon_id}.png").convert("RGBA"), dtype=float)
    rgb, alpha = arr[..., :3], arr[..., 3:] / 255.0
    comp = rgb * alpha + 255.0 * (1 - alpha)

    mask = alpha[..., 0] >= 0.5
    rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    comp = comp[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    h, w = comp.shape[:2]
    side = int(max(h, w) * 1.05)  # small white margin around the Pokémon
    canvas = np.full((side, side, 3), 255.0)
    top, left = (side - h) // 2, (side - w) // 2
    canvas[top:top + h, left:left + w] = comp

    img = Image.fromarray(canvas.round().astype(np.uint8)).resize((IMG_SIZE, IMG_SIZE), Image.BICUBIC)
    return torch.from_numpy(np.array(img)).permute(2, 0, 1).contiguous()


def load_images(ids):
    return torch.stack([prepare_image(i) for i in ids])


def to_gray(x):
    """uint8 (n, 3, H, W) -> uint8 grayscale copied to 3 channels."""
    g = (x.float() * GRAY_WEIGHTS).sum(dim=1, keepdim=True)
    return g.round().clamp(0, 255).to(torch.uint8).expand(-1, 3, -1, -1).contiguous()


AUGMENT = v2.Compose([
    v2.RandomHorizontalFlip(),
    v2.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1), fill=255),
])


def normalize(x_uint8, device):
    x = x_uint8.to(device).float() / 255.0
    return (x - IMAGENET_MEAN.to(device)) / IMAGENET_STD.to(device)


# ---------------------------------------------------------------------------
# Model and training
# ---------------------------------------------------------------------------

def build_model(n_types):
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, n_types)
    return model


@torch.no_grad()
def predict_proba(model, X, device):
    model.eval()
    out = []
    for i in range(0, len(X), 64):
        out.append(torch.sigmoid(model(normalize(X[i:i + 64], device))).cpu())
    return torch.cat(out).numpy()


def train_fold(X_tr, Y_tr, X_val, Y_val, device, seed, max_epochs):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build_model(Y_tr.shape[1]).to(device)

    head = list(model.fc.parameters())
    backbone = [p for n, p in model.named_parameters() if not n.startswith("fc.")]
    opt = torch.optim.AdamW([{"params": backbone, "lr": LR_BACKBONE},
                             {"params": head, "lr": LR_HEAD}], weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)

    pos = Y_tr.sum(axis=0)
    pos_weight = torch.tensor((len(Y_tr) - pos) / np.maximum(pos, 1), dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(device))
    Y_tr_t = torch.tensor(Y_tr, dtype=torch.float32)

    best_ap, best_state, best_epoch, stale, log = -1.0, None, 0, 0, []
    for epoch in range(1, max_epochs + 1):
        t0 = time.time()
        model.train()
        order = rng.permutation(len(X_tr))
        total = 0.0
        for i in range(0, len(order), BATCH_SIZE):
            idx = order[i:i + BATCH_SIZE]
            xb = torch.stack([AUGMENT(X_tr[j]) for j in idx])
            logits = model(normalize(xb, device))
            loss = loss_fn(logits, Y_tr_t[idx].to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        sched.step()

        val_proba = predict_proba(model, X_val, device)
        val_ap = average_precision_score(Y_val, val_proba, average="macro")
        log.append({"epoch": epoch, "train_loss": total / len(X_tr), "val_macro_ap": val_ap,
                    "seconds": time.time() - t0})
        print(f"    epoch {epoch:2d}  train loss {total / len(X_tr):.3f}  "
              f"val macro-AP {val_ap:.3f}  ({time.time() - t0:.0f}s)")

        if val_ap > best_ap:
            best_ap, best_epoch, stale = val_ap, epoch, 0
            best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
        else:
            stale += 1
            if stale >= PATIENCE:
                break

    model.load_state_dict(best_state)
    return model, best_epoch, best_ap, pd.DataFrame(log)


# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Fine-tune ResNet-18 (nested CV)")
    parser.add_argument("--variant", choices=["color", "grayscale"], default="color")
    parser.add_argument("--folds", type=int, nargs="*", default=None, help="outer folds to run (default: all)")
    parser.add_argument("--max-epochs", type=int, default=MAX_EPOCHS)
    args = parser.parse_args()

    device = get_device()
    out_dir = RESULTS / f"cnn_{args.variant}"
    out_dir.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(exist_ok=True)

    meta = load_metadata().set_index("id")
    splits = pd.read_csv(DATA / "splits.csv", index_col="id").loc[meta.index]
    Y = label_matrix(meta)
    outer = splits["outer_fold"].to_numpy()
    folds = args.folds if args.folds is not None else sorted(np.unique(outer))

    t0 = time.time()
    X_color = load_images(meta.index)
    X_gray = to_gray(X_color)
    X = X_color if args.variant == "color" else X_gray
    print(f"variant={args.variant}: {len(X)} images loaded in {time.time() - t0:.0f}s; device={device}")

    proba_all = np.full(Y.shape, np.nan)
    pred_all = np.zeros(Y.shape, dtype=int)
    proba_gray_test = np.full(Y.shape, np.nan)   # color model on grayscale test images
    pred_gray_test = np.zeros(Y.shape, dtype=int)
    fold_rows, logs, curves = [], [], []

    for k in folds:
        inner = splits[f"inner_fold_{k}"].to_numpy()
        tr = (outer != k) & (inner != 0)
        val = (outer != k) & (inner == 0)
        te = outer == k
        print(f"outer fold {k}: {tr.sum()} train / {val.sum()} validation / {te.sum()} test")

        t0 = time.time()
        model, best_epoch, best_ap, log = train_fold(
            X[tr], Y[tr], X[val], Y[val], device, SEED + int(k), args.max_epochs)
        logs.append(log.assign(outer_fold=k))
        torch.save(model.state_dict(), MODELS / f"cnn_{args.variant}_fold{k}.pt")

        thresh, curve = choose_threshold(predict_proba(model, X[val], device), Y[val], THRESH_GRID)
        curves.append(curve.assign(outer_fold=k))

        proba_all[te] = predict_proba(model, X[te], device)
        pred_all[te] = predict_types(proba_all[te], thresh)
        fm = full_metrics(Y[te], pred_all[te], proba_all[te])
        row = {"outer_fold": int(k), "best_epoch": best_epoch, "val_macro_ap": best_ap,
               "second_thresh": thresh, **fm}

        if args.variant == "color":
            proba_gray_test[te] = predict_proba(model, X_gray[te], device)
            pred_gray_test[te] = predict_types(proba_gray_test[te], thresh)
            gm = full_metrics(Y[te], pred_gray_test[te], proba_gray_test[te])
            row["on_gray_macro_f1"], row["on_gray_micro_f1"] = gm["macro_f1"], gm["micro_f1"]

        fold_rows.append(row)
        print(f"  -> best epoch {best_epoch}, threshold {thresh}, test macro-F1 {fm['macro_f1']:.3f}, "
              f"micro-F1 {fm['micro_f1']:.3f} ({time.time() - t0:.0f}s)")

    done = ~np.isnan(proba_all).any(axis=1)
    pooled = full_metrics(Y[done], pred_all[done], proba_all[done])
    folds_df = pd.DataFrame(fold_rows)
    metric_names = [c for c in folds_df.columns if c not in ("outer_fold", "n", "best_epoch")]
    summary = {
        "variant": args.variant,
        "folds_run": [int(k) for k in folds],
        "pooled": pooled,
        "fold_mean": folds_df[metric_names].mean().to_dict(),
        "fold_sd": folds_df[metric_names].std().to_dict(),
        "per_fold": fold_rows,
    }
    if args.variant == "color":
        summary["color_model_on_gray_images"] = full_metrics(
            Y[done], pred_gray_test[done], proba_gray_test[done])
        per_type_table(Y[done], pred_gray_test[done]).to_csv(out_dir / "per_type_on_gray.csv", index=False)

    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2, default=str))
    per_type_table(Y[done], pred_all[done]).to_csv(out_dir / "per_type.csv", index=False)
    prediction_table(meta[done], Y[done], pred_all[done], proba_all[done], outer[done]).to_csv(
        out_dir / "predictions.csv", index=False)
    pd.concat(logs).to_csv(out_dir / "training_log.csv", index=False)
    pd.concat(curves).to_csv(out_dir / "threshold_curve.csv", index=False)

    print(f"\npooled over {done.sum()} Pokémon            (mean ± SD across outer folds)")
    for name in ["micro_f1", "macro_f1", "macro_ap", "exact_match", "at_least_one_correct"]:
        print(f"  {name:22s} {pooled[name]:.3f}      "
              f"({summary['fold_mean'][name]:.3f} ± {summary['fold_sd'][name]:.3f})")
    if args.variant == "color":
        g = summary["color_model_on_gray_images"]
        print(f"  color model on grayscale test images: macro-F1 {g['macro_f1']:.3f}, "
              f"micro-F1 {g['micro_f1']:.3f}")
    print(f"\nresults saved to {out_dir}")


if __name__ == "__main__":
    main()
