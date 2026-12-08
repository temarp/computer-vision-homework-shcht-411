"""Homework 3: CNN image classification on CIFAR-10 and GTSRB.

Run with: python cv_homework_03.py --data-root ./data --output-root ./results
Requires torch, torchvision, Pillow, numpy, matplotlib.
"""

from __future__ import annotations

import argparse
import io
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
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.datasets import CIFAR10, GTSRB


SEED = 42


class ImageArrayDataset(Dataset):
    """Keep RGB images as uint8; convert only the requested mini-batch to float."""

    def __init__(self, images: np.ndarray, labels: np.ndarray, augment: bool = False):
        self.images = images
        self.labels = labels.astype(np.int64, copy=False)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        image = torch.from_numpy(self.images[index].copy()).permute(2, 0, 1)
        image = image.float().div_(127.5).sub_(1.0)
        if self.augment:
            image = F.pad(image, (4, 4, 4, 4), mode="reflect")
            top, left = random.randint(0, 8), random.randint(0, 8)
            image = image[:, top : top + 32, left : left + 32]
            if random.random() < 0.5:
                image = image.flip(-1)
        return image, int(self.labels[index])


def load_gtsrb_images(dataset: GTSRB, cache_path: Path):
    """Resize once so later epochs read a compact in-memory array."""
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
            print(f"GTSRB cache: {index + 1}/{len(dataset)}", flush=True)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, images=images, labels=labels)
    return images, labels


def get_datasets(name: str, data_root: Path):
    if name == "cifar10":
        train_parquet = data_root / "cifar_train.parquet"
        test_parquet = data_root / "cifar_test.parquet"
        if train_parquet.exists() and test_parquet.exists():
            train_images, train_labels = load_cifar_parquet(train_parquet)
            test_images, test_labels = load_cifar_parquet(test_parquet)
            train = ImageArrayDataset(train_images, train_labels)
            test = ImageArrayDataset(test_images, test_labels)
        else:
            train_raw = CIFAR10(root=data_root, train=True, download=True)
            test_raw = CIFAR10(root=data_root, train=False, download=True)
            train = ImageArrayDataset(train_raw.data, np.asarray(train_raw.targets))
            test = ImageArrayDataset(test_raw.data, np.asarray(test_raw.targets))
        return train, test, 10, None
    train_raw = GTSRB(root=data_root, split="train", download=True)
    test_raw = GTSRB(root=data_root, split="test", download=True)
    train_images, train_labels = load_gtsrb_images(train_raw, data_root / "gtsrb_train_32.npz")
    test_images, test_labels = load_gtsrb_images(test_raw, data_root / "gtsrb_test_32.npz")
    # Filenames encode a physical sign/drive series before the final frame number.
    # Keep every frame from one series on the same side of the train/val split.
    groups = np.asarray([f"{label}_{Path(path).stem.rsplit('_', 1)[0]}" for path, label in train_raw._samples])
    return ImageArrayDataset(train_images, train_labels), ImageArrayDataset(test_images, test_labels), 43, groups


def load_cifar_parquet(path: Path):
    """Read the University of Toronto CIFAR-10 mirror if cached locally."""
    import pyarrow.parquet as pq

    table = pq.read_table(path, columns=["img", "label"])
    records = table["img"].to_pylist()
    labels = np.asarray(table["label"].to_pylist(), dtype=np.int64)
    images = np.empty((len(records), 32, 32, 3), dtype=np.uint8)
    for index, record in enumerate(records):
        with Image.open(io.BytesIO(record["bytes"])) as image:
            images[index] = np.asarray(image.convert("RGB"))
    print(f"Loaded {len(images)} CIFAR-10 images from {path.name}", flush=True)
    return images, labels


def stratified_split(labels: np.ndarray, val_fraction: float = 0.2):
    rng = np.random.default_rng(SEED)
    train_indices, val_indices = [], []
    for class_id in np.unique(labels):
        indices = np.flatnonzero(labels == class_id)
        rng.shuffle(indices)
        n_val = max(1, round(len(indices) * val_fraction))
        val_indices.extend(indices[:n_val])
        train_indices.extend(indices[n_val:])
    return train_indices, val_indices


def stratified_group_split(labels: np.ndarray, groups: np.ndarray, val_fraction: float = 0.2):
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


class ImprovedLeNet(nn.Module):
    """Three convolutional blocks with normalization and a compact classifier."""

    def __init__(self, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, images: torch.Tensor):
        return self.classifier(self.features(images))


def metrics_from_confusion(confusion: torch.Tensor):
    correct = confusion.diag().sum().item()
    total = confusion.sum().item()
    precision = confusion.diag().float() / confusion.sum(dim=0).clamp(min=1)
    recall = confusion.diag().float() / confusion.sum(dim=1).clamp(min=1)
    f1 = (2 * precision * recall / (precision + recall).clamp(min=1e-12)).mean().item()
    return {"accuracy": correct / total, "macro_f1": f1}


def run_epoch(model, loader, criterion, device, num_classes, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    confusion = torch.zeros((num_classes, num_classes), dtype=torch.int64)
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
        pairs = labels.cpu() * num_classes + logits.argmax(1).cpu()
        confusion += torch.bincount(pairs, minlength=num_classes**2).reshape(num_classes, num_classes)
    metrics = metrics_from_confusion(confusion)
    metrics["loss"] = total_loss / len(loader.dataset)
    return metrics, confusion


def plot_history(history: dict, path: Path, name: str):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, metric, title in zip(axes, ("loss", "accuracy", "macro_f1"), ("Loss", "Accuracy", "Macro F1")):
        for split in ("train", "val"):
            ax.plot(range(1, len(history[split]) + 1), [row[metric] for row in history[split]], marker="o", label=split)
        ax.set(title=title, xlabel="Epoch")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(name.upper())
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


@torch.no_grad()
def plot_feature_maps(model: ImprovedLeNet, dataset: ImageArrayDataset, device: torch.device, path: Path, name: str):
    """Show the last convolutional maps for two held-out test images."""
    model.eval()
    indices = [0, len(dataset) // 2]
    fig, axes = plt.subplots(2, 6, figsize=(18, 7))
    for row, index in enumerate(indices):
        image, true_label = dataset[index]
        batch = image.unsqueeze(0).to(device)
        maps = model.features(batch).squeeze(0).cpu()
        prediction = model.classifier(maps.unsqueeze(0).to(device)).argmax(1).item()
        rgb = image.permute(1, 2, 0).numpy() * 0.5 + 0.5
        axes[row, 0].imshow(rgb.clip(0, 1))
        axes[row, 0].set_title(f"Input: true {true_label}, pred {prediction}")
        mean_map = maps.mean(0)[None, None]
        mean_map = F.interpolate(mean_map, size=(32, 32), mode="bilinear", align_corners=False)[0, 0].numpy()
        axes[row, 1].imshow(rgb.clip(0, 1))
        axes[row, 1].imshow(mean_map, cmap="magma", alpha=0.55)
        axes[row, 1].set_title("Mean activation")
        top_channels = torch.topk(maps.mean(dim=(1, 2)), k=4).indices.tolist()
        for column, channel in enumerate(top_channels, start=2):
            axes[row, column].imshow(maps[channel], cmap="viridis")
            axes[row, column].set_title(f"Channel {channel}")
        for ax in axes[row]:
            ax.axis("off")
    fig.suptitle(f"{name.upper()} — last convolutional layer (128 × 8 × 8)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_experiment(name: str, args, device: torch.device):
    print(f"\n=== {name.upper()} ===", flush=True)
    train_all, test, num_classes, groups = get_datasets(name, args.data_root)
    train_indices, val_indices = (stratified_group_split(train_all.labels, groups) if groups is not None
                                  else stratified_split(train_all.labels))
    train_dataset = ImageArrayDataset(train_all.images, train_all.labels, augment=(name == "cifar10"))
    train = Subset(train_dataset, train_indices)
    val = Subset(train_all, val_indices)
    loaders = {
        "train": DataLoader(train, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers),
        "val": DataLoader(val, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers),
        "test": DataLoader(test, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers),
    }
    model = ImprovedLeNet(num_classes).to(device)
    num_parameters = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    print(f"Train: {len(train)}, val: {len(val)}, test: {len(test)}, classes: {num_classes}, parameters: {num_parameters:,}", flush=True)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    history = {"train": [], "val": []}
    best_loss, best_epoch, stale_epochs = float("inf"), 0, 0
    output_dir = args.output_root / name
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = output_dir / "best_model.pth"
    for epoch in range(1, args.epochs + 1):
        train_metrics, _ = run_epoch(model, loaders["train"], criterion, device, num_classes, optimizer)
        val_metrics, _ = run_epoch(model, loaders["val"], criterion, device, num_classes)
        history["train"].append(train_metrics)
        history["val"].append(val_metrics)
        scheduler.step(val_metrics["loss"])
        print(f"Epoch {epoch:02d}: train {train_metrics} | val {val_metrics}", flush=True)
        if val_metrics["loss"] < best_loss:
            best_loss, best_epoch, stale_epochs = val_metrics["loss"], epoch, 0
            torch.save(model.state_dict(), checkpoint)
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                print("Early stopping", flush=True)
                break
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    test_metrics, confusion = run_epoch(model, loaders["test"], criterion, device, num_classes)
    print(f"Best epoch {best_epoch}; TEST {test_metrics}", flush=True)
    result = {
        "dataset": name,
        "seed": SEED,
        "splits": {"train": len(train), "val": len(val), "test": len(test)},
        "num_classes": num_classes,
        "parameters": num_parameters,
        "best_epoch": best_epoch,
        "history": history,
        "test": test_metrics,
    }
    (output_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    np.savetxt(output_dir / "test_confusion.csv", confusion.numpy(), delimiter=",", fmt="%d")
    plot_history(history, output_dir / "learning_curves.png", name)
    plot_feature_maps(model, test, device, output_dir / "feature_maps.png", name)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(__file__).parent / "data")
    parser.add_argument("--output-root", type=Path, default=Path(__file__).parent / "results")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--dataset", choices=("cifar10", "gtsrb", "both"), default="both")
    args = parser.parse_args()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(min(6, torch.get_num_threads()))
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device}", flush=True)
    names = ("cifar10", "gtsrb") if args.dataset == "both" else (args.dataset,)
    for name in names:
        run_experiment(name, args, device)


if __name__ == "__main__":
    main()
