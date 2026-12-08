"""Homework 4: a compact DenseNet-BC classifier for GTSRB traffic signs.

Run from this file's directory:
    python cv_homework_04.py --data-root ./data --output-root ./results

Requires torch, torchvision, Pillow, numpy, matplotlib.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.datasets import GTSRB


SEED = 42
NUM_CLASSES = 43


class ImageArrayDataset(Dataset):
    """Store resized RGB images as uint8 and transform a sample on demand."""

    def __init__(self, images: np.ndarray, labels: np.ndarray, augment: bool = False):
        self.images = images
        self.labels = labels.astype(np.int64, copy=False)
        self.augment = augment

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        image = torch.from_numpy(self.images[index].copy()).permute(2, 0, 1).float().div_(255)
        if self.augment:
            dy, dx = random.randint(-2, 2), random.randint(-2, 2)
            image = torch.roll(image, shifts=(dy, dx), dims=(1, 2))
            if dy > 0:
                image[:, :dy, :] = 0.5
            elif dy < 0:
                image[:, dy:, :] = 0.5
            if dx > 0:
                image[:, :, :dx] = 0.5
            elif dx < 0:
                image[:, :, dx:] = 0.5
            image = image.mul_(random.uniform(0.85, 1.15)).clamp_(0, 1)
        return image.mul_(2).sub_(1), int(self.labels[index])


def load_images(dataset: GTSRB, cache_path: Path):
    if cache_path.exists():
        with np.load(cache_path) as saved:
            return saved["images"], saved["labels"]
    images = np.empty((len(dataset), 32, 32, 3), dtype=np.uint8)
    labels = np.empty(len(dataset), dtype=np.int64)
    for index, (path, label) in enumerate(dataset._samples):
        with Image.open(path) as image:
            images[index] = np.asarray(image.convert("RGB").resize((32, 32), Image.Resampling.BILINEAR))
        labels[index] = label
        if (index + 1) % 10000 == 0:
            print(f"Cached {index + 1}/{len(dataset)} images", flush=True)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, images=images, labels=labels)
    return images, labels


def stratified_group_split(labels: np.ndarray, groups: np.ndarray, val_fraction: float = 0.2):
    """Hold out complete 30-frame sign tracks, stratified by class."""
    rng = np.random.default_rng(SEED)
    train_indices, val_indices = [], []
    for class_id in np.unique(labels):
        class_indices = np.flatnonzero(labels == class_id)
        class_groups = np.unique(groups[class_indices])
        rng.shuffle(class_groups)
        n_val = max(1, round(len(class_groups) * val_fraction))
        held_out = np.isin(groups[class_indices], class_groups[:n_val])
        val_indices.extend(class_indices[held_out])
        train_indices.extend(class_indices[~held_out])
    assert not (set(groups[train_indices]) & set(groups[val_indices]))
    return train_indices, val_indices


class DenseLayer(nn.Module):
    """DenseNet-BC bottleneck: BN-ReLU-1x1, BN-ReLU-3x3, then concatenate."""

    def __init__(self, in_channels: int, growth_rate: int):
        super().__init__()
        hidden = 4 * growth_rate
        self.bottleneck = nn.Sequential(
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, hidden, 1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, growth_rate, 3, padding=1, bias=False),
        )

    def forward(self, features):
        return torch.cat((features, self.bottleneck(features)), dim=1)


class DenseBlock(nn.Module):
    def __init__(self, in_channels: int, layers: int, growth_rate: int):
        super().__init__()
        self.layers = nn.ModuleList(
            DenseLayer(in_channels + index * growth_rate, growth_rate)
            for index in range(layers)
        )

    def forward(self, features):
        for layer in self.layers:
            features = layer(features)
        return features


class Transition(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.AvgPool2d(2),
        )

    def forward(self, features):
        return self.layers(features)


class CompactDenseNet(nn.Module):
    """DenseNet-BC principles scaled to 32x32 images; not the 121-layer model."""

    def __init__(self, num_classes: int = NUM_CLASSES, growth_rate: int = 12, compression: float = 0.5):
        super().__init__()
        if not (0 < compression <= 1):
            raise ValueError("compression must be in (0, 1]")
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        channels = 32
        blocks = []
        self.channel_steps = []
        for index, layer_count in enumerate((3, 4, 6, 4)):
            blocks.append(DenseBlock(channels, layer_count, growth_rate))
            channels += layer_count * growth_rate
            if index < 3:
                next_channels = max(1, int(channels * compression))
                self.channel_steps.append((channels, next_channels))
                blocks.append(Transition(channels, next_channels))
                channels = next_channels
        self.features = nn.Sequential(*blocks)
        self.final_norm = nn.BatchNorm2d(channels)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(channels, num_classes)

    def forward(self, image):
        features = self.features(self.stem(image))
        features = torch.relu(self.final_norm(features))
        return self.classifier(self.pool(features).flatten(1))


def model_cost(model: nn.Module, device: torch.device):
    """Count parameters and approximate multiply-accumulates for one 32x32 image."""
    stats = {"macs": 0}
    hooks = []

    def inspect(layer, inputs, output):
        if isinstance(layer, nn.Conv2d):
            kernel_area = layer.kernel_size[0] * layer.kernel_size[1]
            output_pixels = output.shape[-2] * output.shape[-1]
            stats["macs"] += output_pixels * layer.out_channels * (layer.in_channels // layer.groups) * kernel_area
        elif isinstance(layer, nn.Linear):
            stats["macs"] += layer.in_features * layer.out_features

    for layer in model.modules():
        if isinstance(layer, (nn.Conv2d, nn.Linear)):
            hooks.append(layer.register_forward_hook(inspect))
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, 3, 32, 32, device=device))
    for hook in hooks:
        hook.remove()
    return stats


def metrics_from_confusion(confusion: torch.Tensor):
    correct = confusion.diag().sum().item()
    total = confusion.sum().item()
    precision = confusion.diag().float() / confusion.sum(dim=0).clamp(min=1)
    recall = confusion.diag().float() / confusion.sum(dim=1).clamp(min=1)
    f1 = (2 * precision * recall / (precision + recall).clamp(min=1e-12)).mean().item()
    return {"accuracy": correct / total, "macro_f1": f1}


def run_epoch(model, loader, criterion, device, optimizer=None, collect_predictions=False):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    confusion = torch.zeros((NUM_CLASSES, NUM_CLASSES), dtype=torch.int64)
    predictions = []
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        total_loss += loss.item() * len(labels)
        predicted = logits.argmax(1).cpu()
        true = labels.cpu()
        confusion += torch.bincount(true * NUM_CLASSES + predicted, minlength=NUM_CLASSES**2).reshape(NUM_CLASSES, NUM_CLASSES)
        if collect_predictions:
            predictions.extend(predicted.tolist())
    metrics = metrics_from_confusion(confusion)
    metrics["loss"] = total_loss / len(loader.dataset)
    return metrics, confusion, predictions


def per_class_report(confusion: np.ndarray):
    true_positive = np.diag(confusion)
    support = confusion.sum(axis=1)
    predicted = confusion.sum(axis=0)
    precision = np.divide(true_positive, predicted, out=np.zeros(NUM_CLASSES, dtype=float), where=predicted != 0)
    recall = np.divide(true_positive, support, out=np.zeros(NUM_CLASSES, dtype=float), where=support != 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(NUM_CLASSES, dtype=float), where=(precision + recall) != 0)
    return [{"class_id": i, "support": int(support[i]), "precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i])}
            for i in range(NUM_CLASSES)]


def plot_history(history: dict, path: Path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, metric, title in zip(axes, ("loss", "accuracy", "macro_f1"), ("Loss", "Accuracy", "Macro F1")):
        for split in ("train", "val"):
            ax.plot(range(1, len(history[split]) + 1), [row[metric] for row in history[split]], marker="o", label=split)
        ax.set(title=title, xlabel="Epoch")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle("GTSRB — compact DenseNet-BC")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_class_distribution(train_labels, val_labels, test_labels, path: Path):
    ids = np.arange(NUM_CLASSES)
    fig, ax = plt.subplots(figsize=(16, 5))
    for offset, labels, name in ((-0.25, train_labels, "train"), (0, val_labels, "val"), (0.25, test_labels, "test")):
        ax.bar(ids + offset, np.bincount(labels, minlength=NUM_CLASSES), width=0.25, label=name)
    ax.set(xlabel="Class ID", ylabel="Images", title="GTSRB class distribution")
    ax.set_xticks(ids[::2])
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_class_examples(images: np.ndarray, labels: np.ndarray, path: Path):
    fig, axes = plt.subplots(6, 8, figsize=(15, 12))
    for class_id, ax in enumerate(axes.flat):
        if class_id < NUM_CLASSES:
            index = int(np.flatnonzero(labels == class_id)[0])
            ax.imshow(images[index])
            ax.set_title(f"Class {class_id}", fontsize=9)
        ax.axis("off")
    fig.suptitle("GTSRB: one example from each of 43 classes")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion(confusion: np.ndarray, path: Path):
    normalized = confusion / np.maximum(confusion.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(11, 10))
    im = ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
    ax.set(xlabel="Predicted class ID", ylabel="True class ID", title="GTSRB test confusion matrix (row normalized)")
    ax.set_xticks(np.arange(0, NUM_CLASSES, 2))
    ax.set_yticks(np.arange(0, NUM_CLASSES, 2))
    fig.colorbar(im, ax=ax, label="Fraction of class")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_per_class_metrics(report: list[dict], path: Path):
    ids = np.arange(NUM_CLASSES)
    fig, ax = plt.subplots(figsize=(16, 5))
    ax.bar(ids - 0.2, [row["precision"] for row in report], width=0.4, label="precision")
    ax.bar(ids + 0.2, [row["recall"] for row in report], width=0.4, label="recall")
    ax.set(xlabel="Class ID", ylabel="Score", ylim=(0, 1.05), title="GTSRB test precision and recall by class")
    ax.set_xticks(ids[::2])
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def top_confusions(confusion: np.ndarray, limit=10):
    errors = confusion.copy()
    np.fill_diagonal(errors, 0)
    pairs = np.dstack(np.unravel_index(np.argsort(errors.ravel())[::-1], errors.shape))[0]
    return [{"true": int(i), "predicted": int(j), "count": int(errors[i, j])}
            for i, j in pairs if errors[i, j] > 0][:limit]


def plot_error_examples(dataset: ImageArrayDataset, predictions: list[int], pairs: list[dict], path: Path):
    fig, axes = plt.subplots(3, 3, figsize=(9, 9))
    for ax, pair in zip(axes.flat, pairs[:9]):
        matches = np.flatnonzero((dataset.labels == pair["true"]) & (np.asarray(predictions) == pair["predicted"]))
        if len(matches):
            ax.imshow(dataset.images[int(matches[0])])
            ax.set_title(f"True {pair['true']} → pred {pair['predicted']}")
        ax.axis("off")
    for ax in list(axes.flat)[len(pairs[:9]):]:
        ax.axis("off")
    fig.suptitle("Examples of the most common test errors")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(__file__).parent / "data")
    parser.add_argument("--output-root", type=Path, default=Path(__file__).parent / "results")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--growth-rate", type=int, default=12)
    parser.add_argument("--compression", type=float, default=0.5)
    args = parser.parse_args()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(min(6, torch.get_num_threads()))
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device}", flush=True)

    train_raw = GTSRB(root=args.data_root, split="train", download=True)
    test_raw = GTSRB(root=args.data_root, split="test", download=True)
    train_images, train_labels = load_images(train_raw, args.data_root / "gtsrb_train_32.npz")
    test_images, test_labels = load_images(test_raw, args.data_root / "gtsrb_test_32.npz")
    groups = np.asarray([f"{label}_{Path(path).stem.rsplit('_', 1)[0]}" for path, label in train_raw._samples])
    train_indices, val_indices = stratified_group_split(train_labels, groups)
    train = Subset(ImageArrayDataset(train_images, train_labels, augment=True), train_indices)
    val = Subset(ImageArrayDataset(train_images, train_labels), val_indices)
    test = ImageArrayDataset(test_images, test_labels)
    loaders = {
        "train": DataLoader(train, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers),
        "val": DataLoader(val, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers),
        "test": DataLoader(test, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers),
    }
    output = args.output_root
    output.mkdir(parents=True, exist_ok=True)
    plot_class_distribution(train_labels[train_indices], train_labels[val_indices], test_labels, output / "class_distribution.png")
    plot_class_examples(train_images, train_labels, output / "class_examples.png")

    model = CompactDenseNet(growth_rate=args.growth_rate, compression=args.compression).to(device)
    parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    cost = model_cost(model, device)
    uncompressed = CompactDenseNet(growth_rate=args.growth_rate, compression=1.0).to(device)
    uncompressed_parameters = sum(p.numel() for p in uncompressed.parameters() if p.requires_grad)
    uncompressed_cost = model_cost(uncompressed, device)
    print(f"Train: {len(train)}, val: {len(val)}, test: {len(test)}, classes: {NUM_CLASSES}, parameters: {parameters:,}", flush=True)
    print(f"Approximate MACs/image: {cost['macs']:,}; without transition compression: {uncompressed_cost['macs']:,}", flush=True)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    history = {"train": [], "val": []}
    best_loss, best_epoch, stale = float("inf"), 0, 0
    checkpoint = output / "best_model.pth"
    for epoch in range(1, args.epochs + 1):
        train_metrics, _, _ = run_epoch(model, loaders["train"], criterion, device, optimizer)
        val_metrics, _, _ = run_epoch(model, loaders["val"], criterion, device)
        history["train"].append(train_metrics)
        history["val"].append(val_metrics)
        scheduler.step(val_metrics["loss"])
        print(f"Epoch {epoch:02d}: train {train_metrics} | val {val_metrics}", flush=True)
        if val_metrics["loss"] < best_loss:
            best_loss, best_epoch, stale = val_metrics["loss"], epoch, 0
            torch.save(model.state_dict(), checkpoint)
        else:
            stale += 1
            if stale >= args.patience:
                print("Early stopping", flush=True)
                break

    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    test_metrics, confusion_tensor, predictions = run_epoch(model, loaders["test"], criterion, device, collect_predictions=True)
    confusion = confusion_tensor.numpy()
    class_report = per_class_report(confusion)
    pairs = top_confusions(confusion)
    print(f"Best epoch {best_epoch}; TEST {test_metrics}", flush=True)
    print("Top confusions:", pairs[:5], flush=True)
    result = {
        "architecture": f"Compact DenseNet-BC (blocks 3-4-6-4, growth rate {args.growth_rate}, compression {args.compression})",
        "seed": SEED,
        "splits": {"train": len(train), "val": len(val), "test": len(test)},
        "classes": NUM_CLASSES,
        "parameters": parameters,
        "cost": cost,
        "uncompressed_reference": {"parameters": uncompressed_parameters, "cost": uncompressed_cost},
        "transition_channels": model.channel_steps,
        "best_epoch": best_epoch,
        "history": history,
        "test": test_metrics,
        "top_confusions": pairs,
    }
    (output / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    np.savetxt(output / "test_confusion.csv", confusion, delimiter=",", fmt="%d")
    with (output / "per_class_metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("class_id", "support", "precision", "recall", "f1"))
        writer.writeheader()
        writer.writerows(class_report)
    with (output / "test_predictions.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("index", "true", "predicted"))
        writer.writerows((i, int(test_labels[i]), int(predictions[i])) for i in range(len(test)))
    plot_history(history, output / "learning_curves.png")
    plot_confusion(confusion, output / "test_confusion.png")
    plot_per_class_metrics(class_report, output / "per_class_precision_recall.png")
    plot_error_examples(test, predictions, pairs, output / "error_examples.png")


if __name__ == "__main__":
    main()
