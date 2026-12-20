# train_controls.py - M3 2x2 factorial controls isolating LOSS vs TRAINING DATA
# Trains the two missing cells:
#   1) softmax_mixed : 6-class softmax ResNet-18 trained on MIXED data with normalized multi-hot soft targets
#   2) bce_single    : 5-logit BCE ResNet-18 trained on SINGLE-degradation-only data
import os
import json
import time
import random
import argparse
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms, models
from sklearn.metrics import f1_score

from degradations import degrade, center_crop_resize

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = r"C:\MAIR_data\dataset_split" if os.path.isdir(r"C:\MAIR_data\dataset_split") else os.path.join(PROJECT_DIR, "dataset_split")
TRAIN_DIR = os.path.join(DATA_ROOT, "train")
VAL_DIR = os.path.join(DATA_ROOT, "val")
MODEL_DIR = os.path.join(PROJECT_DIR, "models")
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")

SINGLE_CLASSES = ["blurry", "clean", "hazy", "jpeg_compressed", "low_light", "noisy"]
DEG_CLASSES = ["blurry", "hazy", "jpeg_compressed", "low_light", "noisy"]
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMAGE_SIZE = 224

VAL_COMBOS = [
    ("clean", []),
    ("blurry", ["blurry"]),
    ("hazy", ["hazy"]),
    ("jpeg_compressed", ["jpeg_compressed"]),
    ("low_light", ["low_light"]),
    ("noisy", ["noisy"]),
    ("blurry+noisy", ["blurry", "noisy"]),
    ("hazy+jpeg_compressed", ["hazy", "jpeg_compressed"]),
    ("low_light+noisy", ["low_light", "noisy"]),
    ("low_light+noisy+jpeg_compressed", ["low_light", "noisy", "jpeg_compressed"]),
    ("low_light+hazy", ["low_light", "hazy"]),
    ("blurry+jpeg_compressed", ["blurry", "jpeg_compressed"]),
]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_model(n_classes, dropout=0.3):
    m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    m.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.fc.in_features, n_classes))
    return m


def _to_tensor(img_bgr, augment=False):
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    if augment:
        if random.random() < 0.5:
            rgb = np.ascontiguousarray(rgb[:, ::-1, :])
        if random.random() < 0.5:
            rgb = np.ascontiguousarray(rgb[::-1, :, :])
    t = transforms.functional.to_tensor(rgb)
    return transforms.functional.normalize(t, IMAGENET_MEAN, IMAGENET_STD)


def _load_clean(folder):
    files = sorted(f for f in os.listdir(folder) if f.lower().endswith((".png", ".jpg", ".jpeg")))
    return [center_crop_resize(cv2.imread(os.path.join(folder, f)), IMAGE_SIZE) for f in files]


class MixedSoftTargetTrain(Dataset):
    """6-class normalized multi-hot target (index 1 = 'clean' when no degradation)."""
    def __init__(self, clean_dir, repeats=6, seed=42):
        self.images = _load_clean(clean_dir)
        self.repeats = repeats
        self.base_seed = seed
        self.epoch = 0

    def set_epoch(self, e):
        self.epoch = e

    def __len__(self):
        return len(self.images) * self.repeats

    def __getitem__(self, idx):
        img = self.images[idx % len(self.images)].copy()
        rng = np.random.default_rng(self.base_seed * 100_000 + self.epoch * 10_000 + idx)
        n_deg = int(rng.choice([0, 1, 2, 3], p=[0.15, 0.35, 0.35, 0.15]))
        target = np.zeros(len(SINGLE_CLASSES), dtype=np.float32)
        if n_deg == 0:
            target[SINGLE_CLASSES.index("clean")] = 1.0
        else:
            chosen = rng.choice(DEG_CLASSES, size=n_deg, replace=False).tolist()
            rng.shuffle(chosen)
            for k in chosen:
                img = degrade(img, k, rng)
                target[SINGLE_CLASSES.index(k)] = 1.0
            target /= target.sum()
        return _to_tensor(img, augment=True), torch.from_numpy(target)


class MixedVal(Dataset):
    def __init__(self, clean_dir, as_six=False):
        self.images = _load_clean(clean_dir)
        self.as_six = as_six
        self.samples = []
        for i, im in enumerate(self.images):
            for j, (_, kinds) in enumerate(VAL_COMBOS):
                rng = np.random.default_rng(10_000 + i * 100 + j)
                deg = im.copy()
                for k in kinds:
                    deg = degrade(deg, k, rng)
                y = np.zeros(len(DEG_CLASSES), dtype=np.float32)
                for k in kinds:
                    y[DEG_CLASSES.index(k)] = 1.0
                self.samples.append((deg, y))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        deg, y = self.samples[idx]
        return _to_tensor(deg, augment=False), torch.from_numpy(y.copy())


class SingleAsBCE(Dataset):
    """Wraps ImageFolder (6 single classes) as 5-logit multi-label BCE targets (clean=all 0)."""
    def __init__(self, root, transform):
        self.ds = datasets.ImageFolder(root, transform=transform)
        assert self.ds.classes == SINGLE_CLASSES

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        x, y_cls = self.ds[idx]
        cname = SINGLE_CLASSES[y_cls]
        t = np.zeros(len(DEG_CLASSES), dtype=np.float32)
        if cname != "clean":
            t[DEG_CLASSES.index(cname)] = 1.0
        return x, torch.from_numpy(t)


def train_softmax_mixed(args, device):
    tr_ds = MixedSoftTargetTrain(os.path.join(TRAIN_DIR, "clean"), repeats=6, seed=args.seed)
    va_ds = MixedVal(os.path.join(VAL_DIR, "clean"), as_six=True)
    tr_dl = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=True)
    va_dl = DataLoader(va_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True)

    model = build_model(len(SINGLE_CLASSES)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    non_clean_idx = [SINGLE_CLASSES.index(c) for c in DEG_CLASSES]

    best_f1 = -1.0
    out_path = os.path.join(MODEL_DIR, f"control_softmax_mixed_seed{args.seed}.pth")
    t0 = time.time()
    for ep in range(args.epochs):
        tr_ds.set_epoch(ep)
        model.train()
        tot_loss = tot_n = 0.0
        for x, y in tr_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            log_p = F.log_softmax(model(x), dim=1)
            loss = -(y * log_p).sum(dim=1).mean()
            loss.backward()
            opt.step()
            tot_loss += loss.item() * x.size(0)
            tot_n += x.size(0)
        sch.step()

        model.eval()
        ys, ps = [], []
        with torch.no_grad():
            for x, y in va_dl:
                p6 = torch.softmax(model(x.to(device)), dim=1)[:, non_clean_idx].cpu().numpy()
                ys.append(y.numpy())
                ps.append((p6 >= 0.25).astype(int))
        yt, yp = np.vstack(ys), np.vstack(ps)
        mf1 = float(f1_score(yt, yp, average="macro", zero_division=0))
        ex = float((yt == yp).all(axis=1).mean())
        print(f"[softmax_mixed s{args.seed}] Ep {ep+1:02d}/{args.epochs} | Loss {tot_loss/tot_n:.4f} | Val F1(@0.25) {mf1:.4f} | Exact {ex:.4f}")
        if mf1 > best_f1:
            best_f1 = mf1
            torch.save(model.state_dict(), out_path)
    print(f"Saved {out_path} | Best Val F1(@0.25): {best_f1:.4f} | Time: {time.time()-t0:.1f}s")


def train_bce_single(args, device):
    tf_tr = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    tf_va = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    tr_ds = SingleAsBCE(TRAIN_DIR, tf_tr)
    va_ds = SingleAsBCE(VAL_DIR, tf_va)
    tr_dl = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=True)
    va_dl = DataLoader(va_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True)

    model = build_model(len(DEG_CLASSES)).to(device)
    crit = nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best_f1 = -1.0
    out_path = os.path.join(MODEL_DIR, f"control_bce_single_seed{args.seed}.pth")
    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        tot_loss = tot_n = 0.0
        for x, y in tr_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
            tot_loss += loss.item() * x.size(0)
            tot_n += x.size(0)
        sch.step()

        model.eval()
        ys, ps = [], []
        with torch.no_grad():
            for x, y in va_dl:
                p = torch.sigmoid(model(x.to(device))).cpu().numpy()
                ys.append(y.numpy())
                ps.append((p >= 0.5).astype(int))
        yt, yp = np.vstack(ys), np.vstack(ps)
        mf1 = float(f1_score(yt, yp, average="macro", zero_division=0))
        ex = float((yt == yp).all(axis=1).mean())
        print(f"[bce_single s{args.seed}] Ep {ep+1:02d}/{args.epochs} | Loss {tot_loss/tot_n:.4f} | Val F1(@0.5) {mf1:.4f} | Exact {ex:.4f}")
        if mf1 > best_f1:
            best_f1 = mf1
            torch.save(model.state_dict(), out_path)
    print(f"Saved {out_path} | Best Val F1(@0.5): {best_f1:.4f} | Time: {time.time()-t0:.1f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["softmax_mixed", "bce_single", "both"], default="both")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.mode in ("softmax_mixed", "both"):
        set_seed(args.seed)
        train_softmax_mixed(args, dev)
    if args.mode in ("bce_single", "both"):
        set_seed(args.seed)
        train_bce_single(args, dev)


if __name__ == "__main__":
    main()
