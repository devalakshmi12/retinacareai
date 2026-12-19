from __future__ import annotations

import argparse
import io
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFilter, ImageOps
from sklearn.metrics import accuracy_score, classification_report, cohen_kappa_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms


CLASS_NAMES = ["no_dr", "mild", "moderate", "severe", "proliferative_dr"]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def image_bytes(value) -> bytes:
    if isinstance(value, dict):
        return value["bytes"]
    return value


def crop_to_retina(image: Image.Image, threshold: int = 12, padding_ratio: float = 0.06) -> Image.Image:
    rgb = image.convert("RGB")
    arr = np.asarray(rgb)
    gray = arr.mean(axis=2)
    mask = gray > threshold
    if not mask.any():
        return rgb

    ys, xs = np.where(mask)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    pad = int(max(x1 - x0, y1 - y0) * padding_ratio)
    return rgb.crop((max(0, x0 - pad), max(0, y0 - pad), min(rgb.width, x1 + pad), min(rgb.height, y1 + pad)))


def pad_to_square(image: Image.Image) -> Image.Image:
    rgb = image.convert("RGB")
    size = max(rgb.size)
    left = (size - rgb.width) // 2
    top = (size - rgb.height) // 2
    right = size - rgb.width - left
    bottom = size - rgb.height - top
    return ImageOps.expand(rgb, border=(left, top, right, bottom), fill=(0, 0, 0))


def ben_graham_enhance(image: Image.Image, blur_radius_ratio: float = 0.035) -> Image.Image:
    rgb = image.convert("RGB")
    radius = max(1.0, max(rgb.size) * blur_radius_ratio)
    blurred = rgb.filter(ImageFilter.GaussianBlur(radius=radius))
    img = np.asarray(rgb).astype(np.float32)
    blur = np.asarray(blurred).astype(np.float32)
    enhanced = np.clip((4.0 * img) - (4.0 * blur) + 128.0, 0, 255).astype(np.uint8)
    return Image.fromarray(enhanced, mode="RGB")


class RetinaPreprocessor:
    def __init__(self, enabled: bool = True, enhance: bool = True) -> None:
        self.enabled = enabled
        self.enhance = enhance

    def __call__(self, image: Image.Image) -> Image.Image:
        out = image.convert("RGB")
        if not self.enabled:
            return out
        out = crop_to_retina(out)
        out = pad_to_square(out)
        if self.enhance:
            out = ben_graham_enhance(out)
        return out


class ParquetAptosDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, transform) -> None:
        self.images = frame["image"].tolist()
        self.labels = frame["label_code"].astype(int).tolist()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        image = Image.open(io.BytesIO(image_bytes(self.images[idx]))).convert("RGB")
        return self.transform(image), self.labels[idx]


def build_transforms(train: bool, image_size: int, preprocess: bool, enhance: bool, augmentation: str):
    prefix = [RetinaPreprocessor(preprocess, enhance)]
    if train:
        train_steps = [
            transforms.RandomResizedCrop(image_size, scale=(0.82, 1.0), ratio=(0.92, 1.08)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.16, contrast=0.16, saturation=0.10),
        ]
        if augmentation == "strong" and hasattr(transforms, "RandAugment"):
            train_steps.append(transforms.RandAugment(num_ops=2, magnitude=7))
        train_steps.extend(
            [
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )
        if augmentation == "strong":
            train_steps.append(transforms.RandomErasing(p=0.18, scale=(0.015, 0.08), ratio=(0.4, 2.5)))
        return transforms.Compose(prefix + train_steps)
    return transforms.Compose(
        prefix
        +
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )


def create_efficientnet(num_classes: int, pretrained: bool, weights_path: str | None = None, model_name: str = "efficientnet_b0") -> nn.Module:
    model_name = model_name.lower()
    if model_name == "efficientnet_b3":
        factory = models.efficientnet_b3
        weights_enum = models.EfficientNet_B3_Weights
        label = "EfficientNet-B3"
    else:
        factory = models.efficientnet_b0
        weights_enum = models.EfficientNet_B0_Weights
        label = "EfficientNet-B0"

    if weights_path:
        model = factory(weights=None)
        state = torch.load(weights_path, map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        model.load_state_dict(state, strict=True)
        print(f"Loaded ImageNet {label} weights from {weights_path}")
    else:
        try:
            weights = weights_enum.DEFAULT if pretrained else None
            model = factory(weights=weights)
            if pretrained:
                print(f"Loaded torchvision ImageNet {label} weights")
        except Exception as exc:
            raise RuntimeError(
                f"ImageNet weights could not be loaded for {label}. Pass --weights-path with a local "
                f"{label} ImageNet checkpoint, or use --no-pretrained for a smoke run."
            ) from exc
    in_features = model.classifier[-1].in_features
    model.classifier = nn.Sequential(nn.Dropout(0.25), nn.Linear(in_features, num_classes))
    return model


class FocalLoss(nn.Module):
    def __init__(self, weight=None, gamma: float = 1.5) -> None:
        super().__init__()
        self.weight = weight
        self.gamma = gamma

    def forward(self, logits, labels):
        ce = nn.functional.cross_entropy(logits, labels, weight=self.weight, reduction="none")
        pt = torch.exp(-ce)
        return (((1.0 - pt) ** self.gamma) * ce).mean()


def evaluate(model, loader, device, criterion, tta: bool = False):
    model.eval()
    losses, y_true, y_pred = [], [], []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits = model(images)
            if tta:
                logits = (logits + model(torch.flip(images, dims=[3]))) / 2.0
            loss = criterion(logits, labels)
            losses.append(float(loss.detach().cpu()))
            y_true.extend(labels.detach().cpu().tolist())
            y_pred.extend(logits.argmax(1).detach().cpu().tolist())
    return float(np.mean(losses)), metrics(y_true, y_pred)


def metrics(y_true, y_pred) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "quadratic_weighted_kappa": float(cohen_kappa_score(y_true, y_pred, weights="quadratic")),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(range(5))).tolist(),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=list(range(5)),
            target_names=CLASS_NAMES,
            output_dict=True,
            zero_division=0,
        ),
    }


def make_weighted_sampler(labels) -> WeightedRandomSampler:
    label_array = np.asarray(labels, dtype=int)
    counts = np.bincount(label_array, minlength=5).astype(np.float32)
    class_weights = 1.0 / np.maximum(counts, 1.0)
    sample_weights = class_weights[label_array]
    return WeightedRandomSampler(
        weights=torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=len(sample_weights),
        replacement=True,
    )


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    target = model.module if isinstance(model, nn.DataParallel) else model
    for name, param in target.named_parameters():
        if not name.startswith("classifier"):
            param.requires_grad = trainable


def make_optimizer(model: nn.Module, lr: float, weight_decay: float, backbone_lr_scale: float):
    classifier_params = []
    backbone_params = []
    target = model.module if isinstance(model, nn.DataParallel) else model
    for name, param in target.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("classifier"):
            classifier_params.append(param)
        else:
            backbone_params.append(param)
    groups = []
    if backbone_params:
        groups.append({"params": backbone_params, "lr": lr * backbone_lr_scale})
    if classifier_params:
        groups.append({"params": classifier_params, "lr": lr})
    return torch.optim.AdamW(groups, lr=lr, weight_decay=weight_decay)


def plot_confusion_matrix(cm, output_path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(5))
    ax.set_xticklabels(CLASS_NAMES, rotation=35, ha="right")
    ax.set_yticks(range(5))
    ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    for i in range(5):
        for j in range(5):
            ax.text(j, i, str(cm[i][j]), ha="center", va="center", color="black")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", default="data/raw/hf_aptos/train.parquet")
    parser.add_argument("--output-dir", default="artifacts/hf_efficientnet_b0_improved")
    parser.add_argument("--model", default="efficientnet_b0", choices=["efficientnet_b0", "efficientnet_b3"])
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=320)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--weights-path", default=None)
    parser.add_argument("--loss", choices=["cross_entropy", "focal"], default="focal")
    parser.add_argument("--focal-gamma", type=float, default=1.5)
    parser.add_argument("--sampler", choices=["none", "weighted"], default="weighted")
    parser.add_argument("--freeze-epochs", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--backbone-lr-scale", type=float, default=0.35)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--early-stopping-patience", type=int, default=7)
    parser.add_argument("--no-preprocess", action="store_true")
    parser.add_argument("--no-contrast-enhance", action="store_true")
    parser.add_argument("--augmentation", choices=["basic", "strong"], default="basic")
    parser.add_argument("--tta", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    if args.weights_path:
        os.environ.setdefault("TORCH_HOME", str(Path(args.weights_path).resolve().parent.parent))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "run_config.json").write_text(json.dumps(vars(args), indent=2))

    frame = pd.read_parquet(args.parquet)
    frame = frame[["image", "label_code", "label"]].copy()
    train_val, test = train_test_split(
        frame,
        test_size=0.15,
        stratify=frame["label_code"],
        random_state=args.seed,
    )
    train, val = train_test_split(
        train_val,
        test_size=0.1765,
        stratify=train_val["label_code"],
        random_state=args.seed,
    )

    split_summary = {
        "train": train["label_code"].value_counts().sort_index().to_dict(),
        "val": val["label_code"].value_counts().sort_index().to_dict(),
        "test": test["label_code"].value_counts().sort_index().to_dict(),
    }
    (output_dir / "split_summary.json").write_text(json.dumps(split_summary, indent=2))
    print("Split summary:", json.dumps(split_summary, indent=2))

    train_labels = train["label_code"].astype(int).tolist()
    sampler = make_weighted_sampler(train_labels) if args.sampler == "weighted" else None
    train_loader = DataLoader(
        ParquetAptosDataset(
            train,
            build_transforms(True, args.image_size, not args.no_preprocess, not args.no_contrast_enhance, args.augmentation),
        ),
        batch_size=args.batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=args.workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        ParquetAptosDataset(
            val,
            build_transforms(False, args.image_size, not args.no_preprocess, not args.no_contrast_enhance, args.augmentation),
        ),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        ParquetAptosDataset(
            test,
            build_transforms(False, args.image_size, not args.no_preprocess, not args.no_contrast_enhance, args.augmentation),
        ),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_efficientnet(5, pretrained=not args.no_pretrained, weights_path=args.weights_path, model_name=args.model)
    if args.freeze_epochs > 0 and not args.no_pretrained:
        set_backbone_trainable(model, False)
    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
    model = model.to(device)

    counts = np.bincount(train["label_code"].to_numpy(), minlength=5).astype(np.float32)
    weights = counts.sum() / np.maximum(counts, 1.0)
    weights = torch.tensor(weights / weights.mean(), dtype=torch.float32, device=device)
    if args.loss == "focal":
        criterion = FocalLoss(weight=weights, gamma=args.focal_gamma)
    else:
        criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.04)
    optimizer = make_optimizer(model, args.learning_rate, args.weight_decay, args.backbone_lr_scale)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")

    best_qwk = -1.0
    patience = 0
    history = []
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        if epoch == args.freeze_epochs + 1 and args.freeze_epochs > 0 and not args.no_pretrained:
            set_backbone_trainable(model, True)
            optimizer = make_optimizer(model, args.learning_rate, args.weight_decay, args.backbone_lr_scale)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs - epoch + 1))
            print("Unfroze EfficientNet backbone")

        model.train()
        train_losses = []
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                logits = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_losses.append(float(loss.detach().cpu()))
        scheduler.step()

        val_loss, val_metrics = evaluate(model, val_loader, device, criterion, tta=False)
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(train_losses)),
            "val_loss": val_loss,
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_qwk": val_metrics["quadratic_weighted_kappa"],
            "elapsed_min": round((time.time() - start) / 60, 2),
        }
        history.append(row)
        print(json.dumps(row))

        if row["val_qwk"] > best_qwk:
            best_qwk = row["val_qwk"]
            patience = 0
            state = model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict()
            torch.save({"model_state": state, "history": history, "val_metrics": val_metrics, "args": vars(args)}, output_dir / "best_model.pt")
            (output_dir / "val_metrics.json").write_text(json.dumps(val_metrics, indent=2))
        else:
            patience += 1
            if patience >= args.early_stopping_patience:
                print(f"Early stopping after {epoch} epochs.")
                break

    (output_dir / "history.json").write_text(json.dumps(history, indent=2))

    state = torch.load(output_dir / "best_model.pt", map_location=device)["model_state"]
    eval_model = create_efficientnet(5, pretrained=False, model_name=args.model).to(device)
    eval_model.load_state_dict(state)
    test_loss, test_metrics = evaluate(eval_model, test_loader, device, criterion, tta=args.tta)
    test_metrics["test_loss"] = test_loss
    test_metrics["tta"] = args.tta
    (output_dir / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2))
    plot_confusion_matrix(test_metrics["confusion_matrix"], output_dir / "confusion_matrix.png")
    print("TEST_METRICS", json.dumps(test_metrics, indent=2))


if __name__ == "__main__":
    main()
