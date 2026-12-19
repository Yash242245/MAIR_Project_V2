import os
import json
import time
import random
import argparse
import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms, models
from sklearn.metrics import f1_score

from degradations import degrade, center_crop_resize

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

TRAIN_DIR = r"C:\MAIR_data\dataset_split\train"
VAL_DIR = r"C:\MAIR_data\dataset_split\val"

MODEL_DIR = os.path.join(PROJECT_DIR, "models")
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")

# Alphabetical order matches torchvision.datasets.ImageFolder
SINGLE_CLASSES = ["blurry", "clean", "hazy", "jpeg_compressed", "low_light", "noisy"]
# Multi-label outputs (clean = all zeros)
DEG_CLASSES = ["blurry", "hazy", "jpeg_compressed", "low_light", "noisy"]

VAL_COMBOS = [
    ("clean",),
    ("blurry",),
    ("hazy",),
    ("jpeg_compressed",),
    ("low_light",),
    ("noisy",),
    ("blurry", "noisy"),
    ("hazy", "jpeg_compressed"),
    ("low_light", "noisy"),
    ("low_light", "noisy", "jpeg_compressed"),
    ("low_light", "hazy"),
    ("blurry", "jpeg_compressed"),
]

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMAGE_SIZE = 224


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_model(num_classes: int, dropout: float = 0.3, pretrained: bool = True):
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    # Matches evaluate.py, evaluate_restoration.py, evaluate_multi.py, main.py
    model.fc = nn.Sequential(
        nn.Dropout(dropout),
        nn.Linear(model.fc.in_features, num_classes),
    )
    return model


def _to_normalized_tensor(img_bgr: np.ndarray, augment: bool = False) -> torch.Tensor:
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    if augment:
        # Lossless flips only: avoid Resize/Rotation/ColorJitter which alter
        # blur, noise, JPEG block boundaries, haze, and low-light distributions.
        if random.random() < 0.5:
            img_rgb = np.ascontiguousarray(img_rgb[:, ::-1, :])
        if random.random() < 0.5:
            img_rgb = np.ascontiguousarray(img_rgb[::-1, :, :])
    tensor = transforms.functional.to_tensor(img_rgb)
    tensor = transforms.functional.normalize(tensor, IMAGENET_MEAN, IMAGENET_STD)
    return tensor


def _load_clean_images(folder: str, size: int = IMAGE_SIZE):
    files = sorted(
        f for f in os.listdir(folder)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    )
    images = []
    for fname in files:
        img = cv2.imread(os.path.join(folder, fname))
        if img is not None:
            images.append(center_crop_resize(img, size))
    return images


class MultiLabelTrainDataset(Dataset):
    """Generates single and composite degradations on the fly from clean images."""

    def __init__(self, clean_dir: str, repeats: int = 6, seed: int = 42):
        self.images = _load_clean_images(clean_dir, IMAGE_SIZE)
        self.repeats = repeats
        self.base_seed = seed
        self.epoch = 0
        

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __len__(self):
        return len(self.images) * self.repeats

    def __getitem__(self, idx):
        img = self.images[idx % len(self.images)].copy()
        rng = np.random.default_rng(self.base_seed * 100_000 + self.epoch * 10_000 + idx)

        # 0: clean (15%), 1: single (35%), 2: pair (35%), 3: triple (15%)
        n_deg = int(rng.choice([0, 1, 2, 3], p=[0.15, 0.35, 0.35, 0.15]))
        target = np.zeros(len(DEG_CLASSES), dtype=np.float32)

        if n_deg > 0:
            chosen = rng.choice(DEG_CLASSES, size=n_deg, replace=False).tolist()
            rng.shuffle(chosen)
            for kind in chosen:
                img = degrade(img, kind, rng)
                target[DEG_CLASSES.index(kind)] = 1.0

        return _to_normalized_tensor(img, augment=True), torch.from_numpy(target)


class MultiLabelValDataset(Dataset):
    """Deterministic validation set covering clean, single, and composite cases."""

    def __init__(self, clean_dir: str):
        self.images = _load_clean_images(clean_dir, IMAGE_SIZE)
        self.samples = []
        for i, img in enumerate(self.images):
            for j, kinds in enumerate(VAL_COMBOS):
                rng = np.random.default_rng(10_000 + i * 100 + j)
                deg = img.copy()
                target = np.zeros(len(DEG_CLASSES), dtype=np.float32)
                for kind in kinds:
                    if kind != "clean":
                        deg = degrade(deg, kind, rng)
                        target[DEG_CLASSES.index(kind)] = 1.0
                self.samples.append((deg, target))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        deg, target = self.samples[idx]
        return _to_normalized_tensor(deg, augment=False), torch.from_numpy(target.copy())


def train_single(args, device):
    # Lossless flips only (no ColorJitter / Rotation / Resize+Crop)
    train_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    val_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    train_dataset = datasets.ImageFolder(TRAIN_DIR, transform=train_transform)
    val_dataset = datasets.ImageFolder(VAL_DIR, transform=val_transform)
    assert train_dataset.classes == SINGLE_CLASSES, f"Unexpected classes: {train_dataset.classes}"

    num_workers = 0 if os.name == "nt" else 2
    pin_mem = torch.cuda.is_available()

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=pin_mem,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_mem,
    )

    model = build_model(len(SINGLE_CLASSES), dropout=args.dropout).to(device)
    param_count = sum(p.numel() for p in model.parameters())

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    out_name = "degradation_classifier.pth" if args.seed == 42 else f"degradation_classifier_seed{args.seed}.pth"
    model_path = os.path.join(MODEL_DIR, out_name)
    hist_path = os.path.join(RESULTS_DIR, f"training_history_single_seed{args.seed}.json")

    print(f"[SINGLE] Device: {device} | Seed: {args.seed} | Params: {param_count:,}")
    print(f"Classes: {train_dataset.classes}")
    print(f"Train: {len(train_dataset)} | Val: {len(val_dataset)}")

    best_val_acc = 0.0
    best_epoch = 0
    history = {
        "mode": "single",
        "seed": args.seed,
        "classes": SINGLE_CLASSES,
        "params": param_count,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "dropout": args.dropout,
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": [],
        "learning_rate": [],
    }

    t0 = time.time()
    for epoch in range(args.epochs):
        model.train()
        tr_loss = tr_correct = tr_total = 0.0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            bs = labels.size(0)
            tr_loss += loss.item() * bs
            tr_correct += (outputs.argmax(1) == labels).sum().item()
            tr_total += bs

        train_loss = tr_loss / tr_total
        train_acc = tr_correct / tr_total

        model.eval()
        va_loss = va_correct = va_total = 0.0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                bs = labels.size(0)
                va_loss += loss.item() * bs
                va_correct += (outputs.argmax(1) == labels).sum().item()
                va_total += bs

        val_loss = va_loss / va_total
        val_acc = va_correct / va_total

        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        history["train_loss"].append(round(train_loss, 6))
        history["train_accuracy"].append(round(train_acc, 6))
        history["val_loss"].append(round(val_loss, 6))
        history["val_accuracy"].append(round(val_acc, 6))
        history["learning_rate"].append(current_lr)

        print(
            f"Epoch {epoch + 1:02d}/{args.epochs} | "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | "
            f"LR: {current_lr:.7f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch + 1
            torch.save(model.state_dict(), model_path)

    history["best_epoch"] = best_epoch
    history["best_val_accuracy"] = round(best_val_acc, 6)
    history["train_time_sec"] = round(time.time() - t0, 2)

    with open(hist_path, "w") as f:
        json.dump(history, f, indent=4)

    print(f"\nBest Val Acc: {best_val_acc:.4f} (epoch {best_epoch})")
    print(f"Saved model: {model_path}")
    print(f"Saved history: {hist_path}")


def train_multilabel(args, device):
    train_clean_dir = os.path.join(TRAIN_DIR, "clean")
    val_clean_dir = os.path.join(VAL_DIR, "clean")

    # repeats=6 matches the single-label training budget (560 * 6 = 3,360/epoch)
    train_dataset = MultiLabelTrainDataset(train_clean_dir, repeats=6, seed=args.seed)
    val_dataset = MultiLabelValDataset(val_clean_dir)

    num_workers = 0 if os.name == "nt" else 2
    pin_mem = torch.cuda.is_available()

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=pin_mem,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_mem,
    )

    model = build_model(len(DEG_CLASSES), dropout=args.dropout).to(device)
    param_count = sum(p.numel() for p in model.parameters())

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    out_name = (
        "degradation_classifier_multilabel.pth"
        if args.seed == 42
        else f"degradation_classifier_multilabel_seed{args.seed}.pth"
    )
    model_path = os.path.join(MODEL_DIR, out_name)
    hist_path = os.path.join(RESULTS_DIR, f"training_history_multilabel_seed{args.seed}.json")

    print(f"[MULTILABEL] Device: {device} | Seed: {args.seed} | Params: {param_count:,}")
    print(f"Degradation classes (5 outputs, clean=all 0): {DEG_CLASSES}")
    print(f"Train samples/epoch: {len(train_dataset)} | Val samples: {len(val_dataset)}")

    best_f1 = 0.0
    best_val_loss = float("inf")
    best_epoch = 0
    history = {
        "mode": "multilabel",
        "seed": args.seed,
        "classes": DEG_CLASSES,
        "params": param_count,
        "threshold": args.threshold,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "dropout": args.dropout,
        "train_loss": [],
        "val_loss": [],
        "val_macro_f1": [],
        "val_exact_match": [],
        "learning_rate": [],
    }

    t0 = time.time()
    for epoch in range(args.epochs):
        train_dataset.set_epoch(epoch)
        model.train()
        tr_loss = tr_total = 0.0

        for images, targets in train_loader:
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            bs = targets.size(0)
            tr_loss += loss.item() * bs
            tr_total += bs

        train_loss = tr_loss / tr_total

        model.eval()
        va_loss = va_total = 0.0
        all_targets, all_preds = [], []
        with torch.no_grad():
            for images, targets in val_loader:
                images, targets = images.to(device), targets.to(device)
                outputs = model(images)
                loss = criterion(outputs, targets)
                probs = torch.sigmoid(outputs)
                preds = (probs >= args.threshold).float()

                bs = targets.size(0)
                va_loss += loss.item() * bs
                va_total += bs
                all_targets.append(targets.cpu().numpy())
                all_preds.append(preds.cpu().numpy())

        y_true = np.vstack(all_targets)
        y_pred = np.vstack(all_preds)
        val_loss = va_loss / va_total
        val_macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        val_exact = float((y_true == y_pred).all(axis=1).mean())

        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        history["train_loss"].append(round(train_loss, 6))
        history["val_loss"].append(round(val_loss, 6))
        history["val_macro_f1"].append(round(val_macro_f1, 6))
        history["val_exact_match"].append(round(val_exact, 6))
        history["learning_rate"].append(current_lr)

        print(
            f"Epoch {epoch + 1:02d}/{args.epochs} | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
            f"Macro-F1: {val_macro_f1:.4f} | Exact Match: {val_exact:.4f} | "
            f"LR: {current_lr:.7f}"
        )

        if (val_macro_f1 > best_f1) or (abs(val_macro_f1 - best_f1) < 1e-6 and val_loss < best_val_loss):
            best_f1 = val_macro_f1
            best_val_loss = val_loss
            best_epoch = epoch + 1
            torch.save(model.state_dict(), model_path)

    history["best_epoch"] = best_epoch
    history["best_val_macro_f1"] = round(best_f1, 6)
    history["train_time_sec"] = round(time.time() - t0, 2)

    with open(hist_path, "w") as f:
        json.dump(history, f, indent=4)

    print(f"\nBest Val Macro-F1: {best_f1:.4f} (epoch {best_epoch})")
    print(f"Saved model: {model_path}")
    print(f"Saved history: {hist_path}")


def main():
    parser = argparse.ArgumentParser(description="Train single-label or multi-label ResNet-18 degradation classifier.")
    parser.add_argument("--mode", choices=["single", "multilabel"], default="single")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--threshold", type=float, default=0.5, help="Sigmoid threshold for multi-label validation.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.mode == "single":
        train_single(args, device)
    else:
        train_multilabel(args, device)


if __name__ == "__main__":
    main()