# train_indoor_detector.py (#1)
# Leak-free retraining with LOL-v1 our485/high (real normal-exposure indoor negatives)
# and our485/low (real dark indoor positives, with noisy loss bit masked).
# Zero overlap with LOL eval15, SIDD validation (40 scenes), or DIV2K val/test.
# Also evaluates:
#   - Adaptive luminance-matched gamma (frozen from DIV2K val clean mean ~112)
#   - Native 2K 5-patch voting (fixes 0.0000 exact match from 9x downsampling)
import os
import sys
import time
import random
import argparse
import warnings

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from sklearn.metrics import f1_score

warnings.filterwarnings("ignore")

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_DIR)

from degradations import degrade, center_crop_resize
from tools import calculate_metrics
from agent import DEG_ORDER, jpeg_bilateral, denoise_gauss5, sharpen_s3_a2, enhance_gamma_025, dehaze_dcp_w95_t15
from run_q1_revision import (
    COMBOS, VAL_COMBOS, DEG_CLASSES, SINGLE_CLASSES, SIZE,
    build_data, degrade_shifted, build_bsrgan_random_order,
    mean_lum, cluster_boot_ci, load_resnet18, model_path,
)

DATA_ROOT = r"C:\MAIR_data\dataset_split" if os.path.isdir(r"C:\MAIR_data\dataset_split") else os.path.join(PROJECT_DIR, "dataset_split")
TRAIN_DIR = os.path.join(DATA_ROOT, "train", "clean")
VAL_DIR = os.path.join(DATA_ROOT, "val", "clean")
TEST_DIR = os.path.join(DATA_ROOT, "test", "clean")
FULL_2K_DIR = os.path.join(PROJECT_DIR, "clean_images")
EXT_DIR = r"C:\MAIR_data\external"
LOL_TRAIN_HI = os.path.join(EXT_DIR, "lol", "lol_dataset", "our485", "high")
LOL_TRAIN_LO = os.path.join(EXT_DIR, "lol", "lol_dataset", "our485", "low")
MODEL_DIR = os.path.join(PROJECT_DIR, "models")
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
LL_IDX = DEG_CLASSES.index("low_light")
NOISE_IDX = DEG_CLASSES.index("noisy")

TF = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((SIZE, SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def to_tensor_aug(img_bgr):
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    if random.random() < 0.5:
        rgb = np.ascontiguousarray(rgb[:, ::-1, :])
    if random.random() < 0.5:
        rgb = np.ascontiguousarray(rgb[::-1, :, :])
    t = transforms.functional.to_tensor(rgb)
    return transforms.functional.normalize(t, IMAGENET_MEAN, IMAGENET_STD)


def load_imgs_folder(folder):
    files = sorted(f for f in os.listdir(folder) if f.lower().endswith((".png", ".jpg", ".jpeg")))
    out = []
    for f in files:
        im = cv2.imread(os.path.join(folder, f))
        if im is not None:
            out.append(im)
    return out


def degrade_wide_ll(img, kind, rng):
    if kind == "low_light":
        # Wider gamma so mild/moderate darkening is distinct from normal indoor shadows
        g = float(rng.uniform(2.2, 5.0))
        return np.clip((img.astype(np.float32) / 255.0) ** g * 255.0, 0, 255).astype(np.uint8)
    return degrade(img, kind, rng)


def random_crop_224(img, rng):
    h, w = img.shape[:2]
    if h < SIZE or w < SIZE:
        return cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)
    y = int(rng.integers(0, h - SIZE + 1))
    x = int(rng.integers(0, w - SIZE + 1))
    return img[y:y + SIZE, x:x + SIZE].copy()


class MixedWithRealIndoorDataset(Dataset):
    """
    Combines:
      1) 560 DIV2K train images x 6 repeats = 3360 synthetic mixed samples/epoch (full mask)
      2) 485 LOL our485/high (real normal-exposure indoor negatives, low_light=0) x 2 repeats = 970 samples
         - 40% clean, 60% degraded with 1-2 non-low_light degradations (noisy/blurry/jpeg/hazy)
      3) 485 LOL our485/low (real dark indoor positives, low_light=1) x 1 repeat = 485 samples
         - mask out noisy bit (unknown real sensor noise) so real noise is never penalized as clean
    Total: ~4,815 samples/epoch. Zero leakage with LOL eval15 or SIDD val.
    """
    def __init__(self, div2k_imgs, lol_hi_imgs, lol_lo_imgs, seed=42):
        self.div2k = div2k_imgs
        self.hi = lol_hi_imgs
        self.lo = lol_lo_imgs
        self.n_div = len(self.div2k) * 6
        self.n_hi = len(self.hi) * 2
        self.n_lo = len(self.lo)
        self.base_seed = seed
        self.epoch = 0

    def set_epoch(self, e):
        self.epoch = e

    def __len__(self):
        return self.n_div + self.n_hi + self.n_lo

    def __getitem__(self, idx):
        rng = np.random.default_rng(self.base_seed * 100_000 + self.epoch * 20_000 + idx)
        target = np.zeros(len(DEG_CLASSES), dtype=np.float32)
        mask = np.ones(len(DEG_CLASSES), dtype=np.float32)

        if idx < self.n_div:
            img = self.div2k[idx % len(self.div2k)].copy()
            n_deg = int(rng.choice([0, 1, 2, 3], p=[0.15, 0.35, 0.35, 0.15]))
            if n_deg > 0:
                chosen = rng.choice(DEG_CLASSES, size=n_deg, replace=False).tolist()
                rng.shuffle(chosen)
                for k in chosen:
                    img = degrade_wide_ll(img, k, rng)
                    target[DEG_CLASSES.index(k)] = 1.0
        elif idx < self.n_div + self.n_hi:
            j = (idx - self.n_div) % len(self.hi)
            img = random_crop_224(self.hi[j], rng)
            if rng.random() < 0.65:
                pool = [c for c in DEG_CLASSES if c != "low_light"]
                # Emphasize real-normal-indoor + noise (mirrors SIDD exposure domain!)
                n_deg = int(rng.choice([1, 2], p=[0.65, 0.35]))
                if rng.random() < 0.55:
                    chosen = ["noisy"]
                    if n_deg == 2:
                        others = [c for c in pool if c != "noisy"]
                        chosen.append(str(rng.choice(others)))
                else:
                    chosen = rng.choice(pool, size=n_deg, replace=False).tolist()
                rng.shuffle(chosen)
                for k in chosen:
                    if k == "noisy" and rng.random() < 0.5:
                        # Mild-to-strong realistic smartphone-like noise
                        sig = float(rng.uniform(8.0, 50.0))
                        img = np.clip(img.astype(np.float32) + rng.normal(0, sig, img.shape), 0, 255).astype(np.uint8)
                    else:
                        img = degrade(img, k, rng)
                    target[DEG_CLASSES.index(k)] = 1.0
            # Note: target[LL_IDX] stays 0.0 (confirmed normal exposure!)
        else:
            j = (idx - self.n_div - self.n_hi) % len(self.lo)
            img = random_crop_224(self.lo[j], rng)
            target[LL_IDX] = 1.0
            mask[NOISE_IDX] = 0.0  # Real dark photos contain real noise; do not penalize noisy bit
            # Slight chance of blurry unknown too on real dark handheld frames
            if rng.random() < 0.15:
                img = degrade(img, "jpeg_compressed", rng)
                target[DEG_CLASSES.index("jpeg_compressed")] = 1.0

        return to_tensor_aug(img), torch.from_numpy(target), torch.from_numpy(mask)


def adaptive_gamma(img_bgr, target_lum=107.0):
    """Adaptive luminance-matched gamma (target=107 ≈ DIV2K val clean mean; zero test peeking)."""
    lum = max(mean_lum(img_bgr), 5.0)
    if lum >= target_lum:
        return img_bgr
    g_inv = float(np.clip(np.log(target_lum / 255.0) / np.log(lum / 255.0), 0.22, 0.85))
    lut = np.array([min(255, int(round((i / 255.0) ** g_inv * 255.0))) for i in range(256)], dtype=np.uint8)
    return cv2.LUT(img_bgr, lut)


def apply_ops(img, plan, use_adaptive_gamma=True, suppress=True):
    out = img.copy()
    has_n = "noisy" in plan
    has_j = "jpeg_compressed" in plan
    for c in plan:
        if suppress and c == "blurry" and (has_n or has_j):
            continue
        if c == "jpeg_compressed":
            out = jpeg_bilateral(out)
        elif c == "noisy":
            out = denoise_gauss5(out)
        elif c == "low_light":
            out = adaptive_gamma(out) if use_adaptive_gamma else enhance_gamma_025(out)
        elif c == "hazy":
            out = dehaze_dcp_w95_t15(out)
        elif c == "blurry":
            out = sharpen_s3_a2(out)
    return out


def infer_batch(model, imgs_bgr, dev, bs=64):
    outs = []
    for i in range(0, len(imgs_bgr), bs):
        x = torch.stack([TF(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)) for im in imgs_bgr[i:i + bs]]).to(dev)
        with torch.no_grad():
            p = torch.sigmoid(model(x))
        outs.append(p.cpu().numpy())
    return np.vstack(outs)


def infer_5patch(model, img_bgr, dev, mode="mean"):
    """Native-resolution 5-patch crop inference (center + 4 quadrants) avoiding 9x downsampling."""
    h, w = img_bgr.shape[:2]
    if h < SIZE * 2 or w < SIZE * 2:
        return infer_batch(model, [img_bgr], dev)[0]
    crops = [
        img_bgr[(h - SIZE) // 2:(h + SIZE) // 2, (w - SIZE) // 2:(w + SIZE) // 2],
        img_bgr[h // 4 - SIZE // 2:h // 4 + SIZE // 2, w // 4 - SIZE // 2:w // 4 + SIZE // 2],
        img_bgr[h // 4 - SIZE // 2:h // 4 + SIZE // 2, 3 * w // 4 - SIZE // 2:3 * w // 4 + SIZE // 2],
        img_bgr[3 * h // 4 - SIZE // 2:3 * h // 4 + SIZE // 2, w // 4 - SIZE // 2:w // 4 + SIZE // 2],
        img_bgr[3 * h // 4 - SIZE // 2:3 * h // 4 + SIZE // 2, 3 * w // 4 - SIZE // 2:3 * w // 4 + SIZE // 2],
    ]
    probs = infer_batch(model, crops, dev, bs=5)
    return probs.max(axis=0) if mode == "max" else probs.mean(axis=0)


def train_one_seed(seed, epochs, div2k_tr, lol_hi, lol_lo, val_imgs, val_y, dev):
    set_seed(seed)
    tr_ds = MixedWithRealIndoorDataset(div2k_tr, lol_hi, lol_lo, seed=seed)
    tr_dl = DataLoader(tr_ds, batch_size=32, shuffle=True, num_workers=0, pin_memory=True)

    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(512, len(DEG_CLASSES)))
    model = model.to(dev)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    out_path = os.path.join(MODEL_DIR, f"indoor_bce_mixed_seed{seed}.pth")
    best_f1 = -1.0
    t0 = time.time()
    for ep in range(epochs):
        tr_ds.set_epoch(ep)
        model.train()
        tot_loss = tot_n = 0.0
        for x, y, m in tr_dl:
            x, y, m = x.to(dev), y.to(dev), m.to(dev)
            opt.zero_grad()
            logits = model(x)
            loss_mat = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
            loss = (loss_mat * m).sum() / m.sum().clamp_min(1.0)
            loss.backward()
            opt.step()
            tot_loss += loss.item() * x.size(0)
            tot_n += x.size(0)
        sch.step()

        model.eval()
        vp = infer_batch(model, val_imgs, dev)
        yp = (vp >= 0.5).astype(int)
        mf1 = float(f1_score(val_y, yp, average="macro", zero_division=0))
        ex = float((val_y == yp).all(axis=1).mean())
        print(f"[indoor s{seed}] Ep {ep+1:02d}/{epochs} | Loss {tot_loss/tot_n:.4f} | Val F1@0.5 {mf1:.4f} | Exact {ex:.4f}")
        if mf1 > best_f1:
            best_f1 = mf1
            torch.save(model.state_dict(), out_path)
    print(f"Saved {out_path} | Best Val F1@0.5: {best_f1:.4f} | Time: {time.time()-t0:.1f}s")
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {dev} | Seeds: {args.seeds}")

    div2k_tr = [center_crop_resize(im, SIZE) for im in load_imgs_folder(TRAIN_DIR)]
    lol_hi = load_imgs_folder(LOL_TRAIN_HI)
    lol_lo = load_imgs_folder(LOL_TRAIN_LO)
    print(f"Train pools -> DIV2K: {len(div2k_tr)} | LOL our485/high: {len(lol_hi)} | LOL our485/low: {len(lol_lo)}")

    _, _, val_rows = build_data(VAL_DIR, VAL_COMBOS, 10_000)
    val_imgs = [r[4] for r in val_rows]
    val_y = np.vstack([r[5] for r in val_rows])

    if not args.eval_only:
        for s in args.seeds:
            train_one_seed(s, args.epochs, div2k_tr, lol_hi, lol_lo, val_imgs, val_y, dev)

    # Full zero-shot evaluation across ID, Shifted OOD, BSRGAN OOD, LOL eval15 (15+15), SIDD (1280/40 scenes), Native 2K (90 pairs)
    _, _, id_r0 = build_data(TEST_DIR, COMBOS, 50_000)
    _, _, sh_ood = build_data(TEST_DIR, COMBOS, 80_000, fn=degrade_shifted)
    bsr_ood = build_bsrgan_random_order(TEST_DIR, 90_000)

    # Also build val-selected order map using adaptive gamma
    val_order_map = {}
    for cn, kinds in COMBOS:
        sub = [r for r in val_rows if r[1] == cn][:40]
        from itertools import permutations
        best_p, best_g = tuple(sorted(kinds, key=DEG_ORDER.index)), -1e9
        for perm in permutations(kinds):
            gs = [calculate_metrics(gt, apply_ops(deg, perm, True, True))[0] - calculate_metrics(gt, deg)[0] for _, _, _, gt, deg, _ in sub]
            if float(np.mean(gs)) > best_g:
                best_g, best_p = float(np.mean(gs)), perm
        val_order_map[tuple(sorted(kinds))] = best_p

    det_rows = []
    tau_map = {}
    for s in args.seeds:
        p = os.path.join(MODEL_DIR, f"indoor_bce_mixed_seed{s}.pth")
        if not os.path.exists(p):
            continue
        mdl = load_resnet18(p, 5, dev)
        vp = infer_batch(mdl, val_imgs, dev)
        best_t, best_f1 = 0.5, -1.0
        for t in np.round(np.arange(0.10, 0.91, 0.05), 2):
            f1 = float(f1_score(val_y, (vp >= t).astype(int), average="macro", zero_division=0))
            if f1 > best_f1:
                best_f1, best_t = f1, float(t)
        tau_map[s] = best_t

        for dname, rset in [("ID_r0", id_r0), ("Shifted_OOD", sh_ood), ("BSRGAN_OOD", bsr_ood)]:
            mp = infer_batch(mdl, [r[4] for r in rset], dev)
            ys = np.vstack([r[5] for r in rset])
            yp = (mp >= best_t).astype(int)
            ex = float((ys == yp).all(axis=1).mean())
            mf1 = float(f1_score(ys, yp, average="micro", zero_division=0))
            mac = float(f1_score(ys, yp, average="macro", zero_division=0))
            pc = f1_score(ys, yp, average=None, zero_division=0)
            # PSNR gain with fixed & val-order (adaptive gamma + suppress)
            dps_fix, dps_vo = [], []
            for (_, _, _, gt, deg, _), pv in zip(rset, yp):
                p0, _ = calculate_metrics(gt, deg)
                pl = sorted([c for c, v in zip(DEG_CLASSES, pv) if v == 1], key=DEG_ORDER.index)
                dps_fix.append(calculate_metrics(gt, apply_ops(deg, pl, True, True))[0] - p0)
                key = tuple(sorted(pl))
                pl_vo = list(val_order_map[key]) if key in val_order_map else pl
                dps_vo.append(calculate_metrics(gt, apply_ops(deg, pl_vo, True, True))[0] - p0)
            det_rows.append({
                "dataset": dname, "seed": s, "tau": best_t,
                "exact": round(ex, 4), "micro_f1": round(mf1, 4), "macro_f1": round(mac, 4),
                "f1_blur": round(float(pc[0]), 4), "f1_haze": round(float(pc[1]), 4),
                "f1_jpeg": round(float(pc[2]), 4), "f1_ll": round(float(pc[3]), 4), "f1_noise": round(float(pc[4]), 4),
                "dPSNR_fix": round(float(np.mean(dps_fix)), 4), "dPSNR_valord": round(float(np.mean(dps_vo)), 4),
            })
    ddf = pd.DataFrame(det_rows)
    ddf.to_csv(os.path.join(RESULTS_DIR, "fix1_indoor_id_ood.csv"), index=False)
    print("\n=== #1 INDOOR-RETRAINED DETECTOR ON ID / SHIFTED OOD / BSRGAN OOD ===")
    print(ddf.groupby("dataset")[["tau", "exact", "micro_f1", "macro_f1", "f1_blur", "f1_haze", "f1_jpeg", "f1_ll", "f1_noise", "dPSNR_fix", "dPSNR_valord"]].mean().round(4).to_string())

    # Evaluate on LOL eval15 (15 low + 15 normal) & SIDD val (all 1280 / 40 scenes)
    s0 = args.seeds[0]
    mdl0 = load_resnet18(os.path.join(MODEL_DIR, f"indoor_bce_mixed_seed{s0}.pth"), 5, dev)
    tau0 = tau_map[s0]
    sm0 = load_resnet18(model_path("softmax_single", s0), 6, dev)

    lol_low_d = os.path.join(EXT_DIR, "lol", "lol_dataset", "eval15", "low")
    lol_hi_d = os.path.join(EXT_DIR, "lol", "lol_dataset", "eval15", "high")
    lfiles = sorted(f for f in os.listdir(lol_low_d) if f.lower().endswith((".png", ".jpg")))
    lrows = []
    for f in lfiles:
        inp = cv2.imread(os.path.join(lol_low_d, f))
        gt = cv2.imread(os.path.join(lol_hi_d, f))
        mp_lo = infer_batch(mdl0, [inp], dev)[0]
        mp_hi = infer_batch(mdl0, [gt], dev)[0]
        pl_lo = sorted([c for c, v in zip(DEG_CLASSES, mp_lo) if v >= tau0], key=DEG_ORDER.index)
        pl_hi = sorted([c for c, v in zip(DEG_CLASSES, mp_hi) if v >= tau0], key=DEG_ORDER.index)
        o_fix = apply_ops(inp, pl_lo, False, True)
        o_adp = apply_ops(inp, pl_lo, True, True)
        lrows.append({
            "file": f, "hit_lo": int("low_light" in pl_lo), "fp_hi": int("low_light" in pl_hi),
            "plan": "+".join(pl_lo) or "clean",
            "in_p": calculate_metrics(gt, inp)[0],
            "gam_fix_p": calculate_metrics(gt, enhance_gamma_025(inp))[0],
            "ours_fix_p": calculate_metrics(gt, o_fix)[0], "ours_fix_s": calculate_metrics(gt, o_fix)[1],
            "ours_adp_p": calculate_metrics(gt, o_adp)[0], "ours_adp_s": calculate_metrics(gt, o_adp)[1],
        })
    ldf = pd.DataFrame(lrows)
    ldf.to_csv(os.path.join(RESULTS_DIR, "fix1_indoor_lol_eval15.csv"), index=False)
    print("\n=== #1 INDOOR-RETRAINED ON LOL-v1 eval15 (15 low + 15 normal negatives) ===")
    print(f"  Recall: {ldf['hit_lo'].sum()}/15 | Normal FP: {ldf['fp_hi'].sum()}/15")
    print(f"  Input: {ldf['in_p'].mean():.2f} | always_gamma_0.25: {ldf['gam_fix_p'].mean():.2f} | Ours(fixed γ): {ldf['ours_fix_p'].mean():.2f}/{ldf['ours_fix_s'].mean():.4f} | Ours(adaptive γ): {ldf['ours_adp_p'].mean():.2f}/{ldf['ours_adp_s'].mean():.4f}")

    # SIDD validation (all 1280 / 40 scenes)
    sidd_in_d = os.path.join(EXT_DIR, "sidd", "validation", "input")
    sidd_gt_d = os.path.join(EXT_DIR, "sidd", "validation", "groundtruth")
    sfiles = sorted(f for f in os.listdir(sidd_in_d) if f.lower().endswith(".png"))
    s_imgs = [cv2.imread(os.path.join(sidd_in_d, f)) for f in sfiles]
    s_gts = [cv2.imread(os.path.join(sidd_gt_d, f)) for f in sfiles]
    s_mp = infer_batch(mdl0, s_imgs, dev)

    srows = []
    for f, inp, gt, mp in zip(sfiles, s_imgs, s_gts, s_mp):
        scene = f.split("-")[0]
        pl = sorted([c for c, v in zip(DEG_CLASSES, mp) if v >= tau0], key=DEG_ORDER.index)
        p0, s0_m = calculate_metrics(gt, inp)
        pg, sg = calculate_metrics(gt, denoise_gauss5(inp))
        ofix = apply_ops(inp, pl, False, True)
        oadp = apply_ops(inp, pl, True, True)
        pf, sf = calculate_metrics(gt, ofix)
        pa, sa = calculate_metrics(gt, oadp)
        srows.append({
            "patch": f, "scene": scene,
            "hit_noisy": int("noisy" in pl), "fp_ll": int("low_light" in pl),
            "fp_blur": int("blurry" in pl), "fp_haze": int("hazy" in pl), "fp_jpeg": int("jpeg_compressed" in pl),
            "in_p": p0, "in_s": s0_m, "g5_p": pg, "g5_s": sg,
            "ours_fix_p": pf, "ours_fix_s": sf, "ours_adp_p": pa, "ours_adp_s": sa,
        })
    sdf = pd.DataFrame(srows)
    sdf.to_csv(os.path.join(RESULTS_DIR, "fix1_indoor_sidd_1280.csv"), index=False)
    sc = sdf.groupby("scene")[["in_p", "g5_p", "ours_fix_p", "ours_adp_p", "in_s", "g5_s", "ours_fix_s", "ours_adp_s"]].mean()
    m_adp, lo_a, hi_a = cluster_boot_ci((sc["ours_adp_p"] - sc["in_p"]).values, 10000, 42)
    m_fix, lo_f, hi_f = cluster_boot_ci((sc["ours_fix_p"] - sc["in_p"]).values, 10000, 42)
    print("\n=== #1 INDOOR-RETRAINED ON SIDD VAL (1,280 patches / 40 scenes) ===")
    print(f"  noisy hit: {sdf['hit_noisy'].sum()}/1280 ({100*sdf['hit_noisy'].mean():.1f}%) | FP low_light: {sdf['fp_ll'].sum()}/1280 ({100*sdf['fp_ll'].mean():.1f}%) | FP blur: {sdf['fp_blur'].sum()}/1280 ({100*sdf['fp_blur'].mean():.1f}%) | FP haze: {sdf['fp_haze'].sum()}/1280 ({100*sdf['fp_haze'].mean():.1f}%)")
    print(f"  Scene-mean PSNR: Input={sc['in_p'].mean():.2f} | always_gauss5={sc['g5_p'].mean():.2f} | Ours(fixed γ)={sc['ours_fix_p'].mean():.2f} ({m_fix:+.2f} [{lo_f:+.2f},{hi_f:+.2f}]) | Ours(adaptive γ)={sc['ours_adp_p'].mean():.2f} ({m_adp:+.2f} [{lo_a:+.2f},{hi_a:+.2f}])")
    print(f"  Scene-mean SSIM: Input={sc['in_s'].mean():.4f} | always_gauss5={sc['g5_s'].mean():.4f} | Ours(fixed γ)={sc['ours_fix_s'].mean():.4f} | Ours(adaptive γ)={sc['ours_adp_s'].mean():.4f}")

    # Native 2K 5-patch voting vs resize-224 (15 DIV2K native 2K images x 6 combos = 90 pairs)
    full_files = sorted(f for f in os.listdir(FULL_2K_DIR) if f.lower().endswith((".png", ".jpg", ".jpeg")))[:15]
    full_imgs = [cv2.imread(os.path.join(FULL_2K_DIR, f)) for f in full_files]
    y2k, p_res, p_5mean, p_5max = [], [], [], []
    d_res, d_5mean, d_5max = [], [], []
    t_5p = []
    for i, gt in enumerate(full_imgs):
        for j, (cn, kinds) in enumerate(COMBOS):
            rng = np.random.default_rng(77_000 + i * 100 + j)
            deg = gt.copy()
            for k in kinds:
                deg = degrade(deg, k, rng)
            yt = np.zeros(5, dtype=int)
            for k in kinds:
                yt[DEG_CLASSES.index(k)] = 1
            y2k.append(yt)
            p0, _ = calculate_metrics(gt, deg)
            pr = (infer_batch(mdl0, [deg], dev)[0] >= tau0).astype(int)
            torch.cuda.synchronize(); t0 = time.perf_counter()
            pm_raw = infer_5patch(mdl0, deg, dev, mode="mean")
            torch.cuda.synchronize(); t_5p.append((time.perf_counter() - t0) * 1000)
            pm = (pm_raw >= tau0).astype(int)
            px = (infer_5patch(mdl0, deg, dev, mode="max") >= tau0).astype(int)
            p_res.append(pr); p_5mean.append(pm); p_5max.append(px)
            for lst, pv in [(d_res, pr), (d_5mean, pm), (d_5max, px)]:
                pl = sorted([c for c, v in zip(DEG_CLASSES, pv) if v == 1], key=DEG_ORDER.index)
                lst.append(calculate_metrics(gt, apply_ops(deg, pl, True, True))[0] - p0)
    y2k = np.vstack(y2k)
    print("\n=== #1 NATIVE 2K INFERENCE: RESIZE-224 vs 5-PATCH VOTING (90 pairs) ===")
    rows2k = []
    for tag, pa, dl in [("resize_224", np.vstack(p_res), d_res), ("5patch_mean", np.vstack(p_5mean), d_5mean), ("5patch_max", np.vstack(p_5max), d_5max)]:
        ex = float((y2k == pa).all(axis=1).mean())
        mf = float(f1_score(y2k, pa, average="micro", zero_division=0))
        mac = float(f1_score(y2k, pa, average="macro", zero_division=0))
        rows2k.append({"mode": tag, "exact": round(ex, 4), "micro_f1": round(mf, 4), "macro_f1": round(mac, 4), "dPSNR": round(float(np.mean(dl)), 4), "infer_ms": round(float(np.mean(t_5p)), 2) if "5patch" in tag else np.nan})
        print(f"  {tag:12s} | exact={ex:.4f} | microF1={mf:.4f} | macroF1={mac:.4f} | dPSNR={np.mean(dl):+.2f} dB")
    pd.DataFrame(rows2k).to_csv(os.path.join(RESULTS_DIR, "fix1_2k_5patch_voting.csv"), index=False)


if __name__ == "__main__":
    main()
