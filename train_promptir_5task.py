# train_promptir_5task.py (#3)
# Fine-tunes pretrained PromptIR (35.6M) in fp16 on the EXACT same 560 DIV2K train images
# with all 5 synthetic degradations (n in {0,1,2,3}, p=[0.15,0.35,0.35,0.15]) so we have
# a fair, same-data 5-task neural baseline on RTX 4050 (6 GB VRAM).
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

warnings.filterwarnings("ignore")

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_DIR)

from degradations import degrade, center_crop_resize
from tools import calculate_metrics
from run_q1_revision import (
    COMBOS, SINGLES, DEG_CLASSES, SIZE,
    build_data, degrade_shifted, build_bsrgan_random_order,
    load_promptir, promptir_infer, cluster_boot_ci,
)

DATA_ROOT = r"C:\MAIR_data\dataset_split" if os.path.isdir(r"C:\MAIR_data\dataset_split") else os.path.join(PROJECT_DIR, "dataset_split")
TRAIN_DIR = os.path.join(DATA_ROOT, "train", "clean")
TEST_DIR = os.path.join(DATA_ROOT, "test", "clean")
EXT_DIR = r"C:\MAIR_data\external"
PROMPTIR_DIR = os.path.join(EXT_DIR, "promptir")
MODEL_DIR = os.path.join(PROJECT_DIR, "models")
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class MixedPromptIRDataset(Dataset):
    """560 DIV2K train images degraded on-the-fly with 5-task mixtures (crop 128x128 for 6 GB VRAM)."""
    def __init__(self, folder, crop=128, samples_per_epoch=2240, seed=42):
        files = sorted(f for f in os.listdir(folder) if f.lower().endswith((".png", ".jpg", ".jpeg")))
        self.images = [center_crop_resize(cv2.imread(os.path.join(folder, f)), SIZE) for f in files]
        self.crop = crop
        self.n = samples_per_epoch
        self.base_seed = seed
        self.epoch = 0

    def set_epoch(self, e):
        self.epoch = e

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        rng = np.random.default_rng(self.base_seed * 100_000 + self.epoch * 10_000 + idx)
        gt = self.images[idx % len(self.images)].copy()
        deg = gt.copy()
        n_deg = int(rng.choice([0, 1, 2, 3], p=[0.15, 0.35, 0.35, 0.15]))
        if n_deg > 0:
            chosen = rng.choice(DEG_CLASSES, size=n_deg, replace=False).tolist()
            rng.shuffle(chosen)
            for k in chosen:
                deg = degrade(deg, k, rng)
        # Random 128x128 crop + flips
        h, w = gt.shape[:2]
        y = int(rng.integers(0, h - self.crop + 1))
        x = int(rng.integers(0, w - self.crop + 1))
        gt = gt[y:y + self.crop, x:x + self.crop]
        deg = deg[y:y + self.crop, x:x + self.crop]
        if rng.random() < 0.5:
            gt = np.ascontiguousarray(gt[:, ::-1, :])
            deg = np.ascontiguousarray(deg[:, ::-1, :])
        if rng.random() < 0.5:
            gt = np.ascontiguousarray(gt[::-1, :, :])
            deg = np.ascontiguousarray(deg[::-1, :, :])
        gt_t = torch.from_numpy(cv2.cvtColor(gt, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0).permute(2, 0, 1)
        dg_t = torch.from_numpy(cv2.cvtColor(deg, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0).permute(2, 0, 1)
        return dg_t, gt_t


def train_promptir_ft(args, dev):
    set_seed(args.seed)
    ds = MixedPromptIRDataset(TRAIN_DIR, crop=args.crop, samples_per_epoch=args.samples_per_epoch, seed=args.seed)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=True)

    model = load_promptir(dev)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    total_opt_steps = (len(dl) * args.epochs) // args.grad_accum
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_opt_steps), eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda")
    crit = nn.L1Loss()

    out_path = os.path.join(MODEL_DIR, "promptir_5task_ft.pth")
    t0 = time.time()
    for ep in range(args.epochs):
        ds.set_epoch(ep)
        model.train()
        opt.zero_grad()
        tot_loss = tot_n = 0.0
        for step, (deg, gt) in enumerate(dl):
            deg, gt = deg.to(dev), gt.to(dev)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                pred = model(deg)
                loss = crit(pred, gt) / args.grad_accum
            scaler.scale(loss).backward()
            tot_loss += loss.item() * args.grad_accum * deg.size(0)
            tot_n += deg.size(0)
            if (step + 1) % 100 == 0:
                print(f"  [ep {ep+1}] step {step+1}/{len(dl)} | L1 {tot_loss/tot_n:.4f} | {time.time()-t0:.1f}s")
            if (step + 1) % args.grad_accum == 0 or (step + 1) == len(dl):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad()
                sch.step()
        print(f"[PromptIR-5task FT] Ep {ep+1:02d}/{args.epochs} | L1 {tot_loss/tot_n:.4f} | LR {opt.param_groups[0]['lr']:.2e} | Elapsed {time.time()-t0:.1f}s")
        # Save periodically
        torch.save(model.state_dict(), out_path)
    print(f"Saved {out_path} | Total Time: {time.time()-t0:.1f}s")
    return out_path


def evaluate_ft(ckpt_path, dev):
    sys.path.insert(0, PROMPTIR_DIR)
    from model import PromptIR
    model = PromptIR(decoder=True)
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=False), strict=True)
    model = model.to(dev).eval()

    _, _, id_r0 = build_data(TEST_DIR, COMBOS, 50_000)
    _, _, sing_r0 = build_data(TEST_DIR, [("clean", [])] + SINGLES, 50_000)
    _, _, sh_ood = build_data(TEST_DIR, COMBOS, 80_000, fn=degrade_shifted)
    bsr_ood = build_bsrgan_random_order(TEST_DIR, 90_000)

    def eval_set(rows, label):
        ps, ss, ap = [], [], []
        for _, _, _, gt, deg, _ in rows:
            p0, s0 = calculate_metrics(gt, deg)
            out = promptir_infer(model, deg, dev, fp16=True)
            p1, s1 = calculate_metrics(gt, out)
            ap.append(p1); ps.append(p1 - p0); ss.append(s1 - s0)
        print(f"  {label:20s} | abs_PSNR={np.mean(ap):.2f} | dPSNR={np.mean(ps):+.4f} ± {np.std(ps):.4f} | dSSIM={np.mean(ss):+.4f}")
        return {"dataset": label, "abs_psnr": round(float(np.mean(ap)), 4), "d_psnr": round(float(np.mean(ps)), 4), "d_psnr_sd": round(float(np.std(ps)), 4), "d_ssim": round(float(np.mean(ss)), 4)}

    print("\n=== #3 FINE-TUNED 5-TASK PROMPTIR EVALUATION ===")
    sum_rows = [
        eval_set(id_r0, "ID_r0 (720)"),
        eval_set(sh_ood, "Shifted_OOD (720)"),
        eval_set(bsr_ood, "BSRGAN_OOD (720)"),
    ]
    # Per-condition single/clean
    s_rows = []
    for _, cn, _, gt, deg, _ in sing_r0:
        p0, s0 = calculate_metrics(gt, deg)
        out = promptir_infer(model, deg, dev, fp16=True)
        p1, s1 = calculate_metrics(gt, out)
        s_rows.append([cn, p1 - p0 if cn != "clean" else np.nan, s1 - s0])
    sdf = pd.DataFrame(s_rows, columns=["combo", "d_psnr", "d_ssim"]).groupby("combo").mean().round(4)
    print("\n  Single & Clean (120 imgs each):")
    print(sdf.to_string())
    sdf.to_csv(os.path.join(RESULTS_DIR, "fix3_promptir_5task_single.csv"))

    # Per-combo ID r0
    c_rows = []
    for _, cn, _, gt, deg, _ in id_r0:
        p0, s0 = calculate_metrics(gt, deg)
        out = promptir_infer(model, deg, dev, fp16=True)
        p1, s1 = calculate_metrics(gt, out)
        c_rows.append([cn, p1 - p0, s1 - s0])
    cdf = pd.DataFrame(c_rows, columns=["combo", "d_psnr", "d_ssim"]).groupby("combo").mean().round(4)
    print("\n  ID Per-Combo:")
    print(cdf.to_string())
    cdf.to_csv(os.path.join(RESULTS_DIR, "fix3_promptir_5task_id_combo.csv"))

    # LOL eval15
    lol_low_d = os.path.join(EXT_DIR, "lol", "lol_dataset", "eval15", "low")
    lol_hi_d = os.path.join(EXT_DIR, "lol", "lol_dataset", "eval15", "high")
    lps, lss = [], []
    for f in sorted(f for f in os.listdir(lol_low_d) if f.lower().endswith((".png", ".jpg"))):
        inp = cv2.imread(os.path.join(lol_low_d, f))
        gt = cv2.imread(os.path.join(lol_hi_d, f))
        p1, s1 = calculate_metrics(gt, promptir_infer(model, inp, dev, fp16=True))
        lps.append(p1); lss.append(s1)
    print(f"\n  LOL-v1 eval15 (15)   | PSNR={np.mean(lps):.2f} | SSIM={np.mean(lss):.4f}")
    sum_rows.append({"dataset": "LOL_eval15 (15)", "abs_psnr": round(float(np.mean(lps)), 4), "d_psnr": np.nan, "d_psnr_sd": np.nan, "d_ssim": round(float(np.mean(lss)), 4)})

    # SIDD val (all 1280 / 40 scenes)
    sidd_in_d = os.path.join(EXT_DIR, "sidd", "validation", "input")
    sidd_gt_d = os.path.join(EXT_DIR, "sidd", "validation", "groundtruth")
    srows = []
    for f in sorted(f for f in os.listdir(sidd_in_d) if f.lower().endswith(".png")):
        sc = f.split("-")[0]
        inp = cv2.imread(os.path.join(sidd_in_d, f))
        gt = cv2.imread(os.path.join(sidd_gt_d, f))
        p1, s1 = calculate_metrics(gt, promptir_infer(model, inp, dev, fp16=True))
        srows.append([sc, p1, s1])
    sidd_df = pd.DataFrame(srows, columns=["scene", "psnr", "ssim"])
    sidd_sc = sidd_df.groupby("scene")[["psnr", "ssim"]].mean()
    print(f"  SIDD val (40 scenes) | PSNR={sidd_sc['psnr'].mean():.2f} | SSIM={sidd_sc['ssim'].mean():.4f}")
    sum_rows.append({"dataset": "SIDD_val (40 scenes)", "abs_psnr": round(float(sidd_sc["psnr"].mean()), 4), "d_psnr": np.nan, "d_psnr_sd": np.nan, "d_ssim": round(float(sidd_sc["ssim"].mean()), 4)})

    pd.DataFrame(sum_rows).to_csv(os.path.join(RESULTS_DIR, "fix3_promptir_5task_summary.csv"), index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--samples-per-epoch", type=int, default=2240)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--crop", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = os.path.join(MODEL_DIR, "promptir_5task_ft.pth")
    if not args.eval_only:
        ckpt = train_promptir_ft(args, dev)
    evaluate_ft(ckpt, dev)


if __name__ == "__main__":
    main()
