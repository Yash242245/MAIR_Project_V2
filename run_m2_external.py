# run_m2_external.py - M2: External BM3D baseline, OOD low-light generalization, and real-world photos
import os
import time
import warnings
import argparse
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torchvision import models, transforms
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from degradations import degrade, center_crop_resize
from tools import calculate_metrics
from agent import schedule, apply_degradation_plan, enhance_gamma_025, _clahe_lab

warnings.filterwarnings("ignore")

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
TEST_DIR = os.path.join(PROJECT_DIR, "dataset_split", "test", "clean")
REAL_DIR = os.path.join(PROJECT_DIR, "real_images")
MODEL_DIR = os.path.join(PROJECT_DIR, "models")
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")
FIG_DIR = os.path.join(PROJECT_DIR, "paper", "figures")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(REAL_DIR, exist_ok=True)

SINGLE_CLASSES = ["blurry", "clean", "hazy", "jpeg_compressed", "low_light", "noisy"]
DEG_CLASSES = ["blurry", "hazy", "jpeg_compressed", "low_light", "noisy"]

TF = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def _gamma_lut(g):
    return np.array([((i / 255.0) ** g) * 255.0 for i in range(256)], dtype=np.uint8)


LUT_025 = _gamma_lut(0.25)
LUT_050 = _gamma_lut(0.50)


def run_bm3d_benchmark(files, n_images, size=224):
    print("\n=== M2-A: EXTERNAL BASELINE — BM3D vs GAUSS5 vs NLM (h=30) ===")
    try:
        import bm3d as _bm3d
        has_bm3d = True
    except ImportError:
        has_bm3d = False
        print("BM3D not installed. Run: pip install bm3d")

    def bm3d_fn(img_bgr):
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        den = _bm3d.bm3d_rgb(rgb, sigma_psd=45.0 / 255.0)
        den = np.clip(den * 255.0, 0, 255).astype(np.uint8)
        return cv2.cvtColor(den, cv2.COLOR_RGB2BGR)

    methods = [
        ("gauss5", lambda x: cv2.GaussianBlur(x, (5, 5), 0)),
        ("nlm_h30", lambda x: cv2.fastNlMeansDenoisingColored(x, None, 30, 30, 7, 21)),
    ]
    if has_bm3d:
        methods.append(("bm3d_s45", bm3d_fn))

    rows = []
    subset = files[:n_images]
    t_all = time.time()
    for i, f in enumerate(subset):
        gt = center_crop_resize(cv2.imread(os.path.join(TEST_DIR, f)), size)
        deg = degrade(gt, "noisy", np.random.default_rng(8000 + i))
        p0, s0 = calculate_metrics(gt, deg)
        for name, fn in methods:
            t0 = time.perf_counter()
            out = fn(deg.copy())
            ms = (time.perf_counter() - t0) * 1000.0
            p1, s1 = calculate_metrics(gt, out)
            rows.append([f, name, p1 - p0, s1 - s0, ms])
        if (i + 1) % 10 == 0 or (i + 1) == len(subset):
            print(f"  Denoise benchmark: {i + 1}/{len(subset)} ({time.time() - t_all:.1f}s)")

    df = pd.DataFrame(rows, columns=["image", "method", "psnr_gain", "ssim_gain", "time_ms"])
    summ = df.groupby("method")[["psnr_gain", "ssim_gain", "time_ms"]].agg(["mean", "std"]).round(4)
    summ.to_csv(os.path.join(RESULTS_DIR, "m2_bm3d_comparison.csv"))
    print(summ.to_string())


def run_ood_lowlight(files, size=224):
    print("\n=== M2-B: IN-DISTRIBUTION vs OOD LOW-LIGHT (120 test images) ===")
    regimes = [
        ("OOD_mild (gamma 1.5-2.5)", 1.5, 2.5),
        ("OOD_mod (gamma 2.0-3.0)", 2.0, 3.0),
        ("ID_severe (gamma 3.5-5.0)", 3.5, 5.0),
    ]
    ops = [
        ("gamma_0.25 (v2)", lambda x: cv2.LUT(x, LUT_025)),
        ("gamma_0.50", lambda x: cv2.LUT(x, LUT_050)),
        ("clahe_c2 (v1)", lambda x: _clahe_lab(x, clip=2.0, grid=8)),
        ("clahe_c4", lambda x: _clahe_lab(x, clip=4.0, grid=8)),
    ]

    rows = []
    for rname, lo, hi in regimes:
        for i, f in enumerate(files):
            gt = center_crop_resize(cv2.imread(os.path.join(TEST_DIR, f)), size)
            rng = np.random.default_rng(9100 + i)
            g = rng.uniform(lo, hi)
            deg = (np.power(gt.astype(np.float32) / 255.0, g) * 255.0).astype(np.uint8)
            p0, s0 = calculate_metrics(gt, deg)
            for oname, fn in ops:
                p1, s1 = calculate_metrics(gt, fn(deg.copy()))
                rows.append([rname, oname, p1 - p0, s1 - s0])

    df = pd.DataFrame(rows, columns=["regime", "operator", "psnr_gain", "ssim_gain"])
    summ = df.groupby(["regime", "operator"])[["psnr_gain", "ssim_gain"]].mean().round(4)
    summ.to_csv(os.path.join(RESULTS_DIR, "m2_ood_lowlight.csv"))
    print(summ.to_string())


def _nr_stats(img_bgr):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
    mean_lum = float(gray.mean())
    contrast = float(gray.std())
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return mean_lum, contrast, sharpness


def run_real_world(size=224):
    print("\n=== M2-C: REAL-WORLD PHOTOS (optional folder: real_images/) ===")
    exts = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
    real_files = sorted(f for f in os.listdir(REAL_DIR) if f.lower().endswith(exts))
    if not real_files:
        print(f"No images found in {REAL_DIR}.")
        print("Drop 5-15 real degraded photos into real_images\\ and re-run to generate real_world_grid.png.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    s_model = models.resnet18(weights=None)
    s_model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(s_model.fc.in_features, 6))
    s_model.load_state_dict(torch.load(os.path.join(MODEL_DIR, "degradation_classifier.pth"), map_location=device, weights_only=True))
    s_model.to(device).eval()

    ml_model = models.resnet18(weights=None)
    ml_model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(ml_model.fc.in_features, 5))
    ml_model.load_state_dict(torch.load(os.path.join(MODEL_DIR, "degradation_classifier_multilabel.pth"), map_location=device, weights_only=True))
    ml_model.to(device).eval()

    def predict(model, img, classes, multilabel=False):
        x = TF(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).unsqueeze(0).to(device)
        with torch.no_grad():
            logits = model(x)
            p = torch.sigmoid(logits)[0] if multilabel else torch.softmax(logits, 1)[0]
        return {c: float(v) for c, v in zip(classes, p.cpu().numpy())}

    real_files = real_files[:16]
    # Compact 4x4 paired view if >8, otherwise 1 image per row
    fig, axes = plt.subplots(len(real_files), 3, figsize=(6.6, 1.85 * len(real_files)), dpi=140)
    if len(real_files) == 1:
        axes = np.expand_dims(axes, axis=0)

    rows = []
    for r, fname in enumerate(real_files):
        raw = cv2.imread(os.path.join(REAL_DIR, fname))
        if raw is None:
            continue
        img = center_crop_resize(raw, size)
        s_p = predict(s_model, img, SINGLE_CLASSES, False)
        m_p = predict(ml_model, img, DEG_CLASSES, True)
        gate_clean = (max(s_p, key=s_p.get) == "clean")
        plan = [] if gate_clean else schedule(m_p, threshold=0.6, order_mode="fixed")

        # v2 output (gamma=0.25 if low_light) vs CLAHE alternative for low_light
        res_v2, _ = apply_degradation_plan(img, plan, use_retry=False, profile="v2")
        res_clahe = img.copy()
        for c in plan:
            if c == "low_light":
                res_clahe = _clahe_lab(res_clahe, clip=3.0, grid=8)
            else:
                res_clahe, _ = apply_degradation_plan(res_clahe, [c], use_retry=False, profile="v2")

        l0, c0, sh0 = _nr_stats(img)
        l1, c1, sh1 = _nr_stats(res_v2)
        l2, c2, sh2 = _nr_stats(res_clahe)
        rows.append([fname, "+".join(plan) or "clean", l0, c0, sh0, l1, c1, sh1, l2, c2, sh2])

        plan_txt = "clean" if not plan else "+".join(plan)
        for col, (im, title) in enumerate([
            (img, f"{fname[:-4]} (in)"),
            (res_v2, f"v2 [{plan_txt}]"),
            (res_clahe, "CLAHE alt."),
        ]):
            axes[r, col].imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            axes[r, col].set_xticks([])
            axes[r, col].set_yticks([])
            axes[r, col].set_xlabel(title, fontsize=6.5)

    out_png = os.path.join(FIG_DIR, "real_world_grid.png")
    plt.tight_layout()
    plt.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)

    rdf = pd.DataFrame(rows, columns=[
        "image", "plan", "lum_in", "std_in", "lap_in",
        "lum_v2", "std_v2", "lap_v2", "lum_clahe", "std_clahe", "lap_clahe",
    ]).round(2)
    rdf.to_csv(os.path.join(RESULTS_DIR, "m2_real_world_stats.csv"), index=False)
    print(rdf.to_string(index=False))
    print("Saved:", out_png)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-bm3d", type=int, default=30, help="Images for BM3D vs Gauss5 vs NLM (30 recommended).")
    args = parser.parse_args()

    files = sorted(f for f in os.listdir(TEST_DIR) if f.lower().endswith((".png", ".jpg", ".jpeg")))
    run_bm3d_benchmark(files, args.n_bm3d)
    run_ood_lowlight(files)
    run_real_world()


if __name__ == "__main__":
    main()
