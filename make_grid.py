# make_grid.py - Qualitative grids: single-deg, multi-deg comparison, and honest failure cases
import os
import warnings
import argparse
import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tools import calculate_metrics
from agent import schedule, apply_degradation_plan
from degradations import degrade, center_crop_resize

warnings.filterwarnings("ignore")

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_TEST_DIR = os.path.join(PROJECT_DIR, "dataset_split", "test", "clean")
MODEL_DIR = os.path.join(PROJECT_DIR, "models")
OUT_DIR = os.path.join(PROJECT_DIR, "paper", "figures")
os.makedirs(OUT_DIR, exist_ok=True)

SINGLE_CLASSES = ["blurry", "clean", "hazy", "jpeg_compressed", "low_light", "noisy"]
DEG_CLASSES = ["blurry", "hazy", "jpeg_compressed", "low_light", "noisy"]

SHORT = {
    "blurry": "blur",
    "hazy": "haze",
    "jpeg_compressed": "jpeg",
    "low_light": "low",
    "noisy": "noise",
}

MULTI_COMBOS = [
    ("blurry+noisy", ["blurry", "noisy"]),
    ("hazy+jpeg_compressed", ["hazy", "jpeg_compressed"]),
    ("low_light+noisy", ["low_light", "noisy"]),
    ("low_light+noisy+jpeg_compressed", ["low_light", "noisy", "jpeg_compressed"]),
    ("low_light+hazy", ["low_light", "hazy"]),
    ("blurry+jpeg_compressed", ["blurry", "jpeg_compressed"]),
]

TF = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def load_resnet18(ckpt_path, num_classes, device):
    model = models.resnet18(weights=None)
    model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.fc.in_features, num_classes))
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    return model.to(device).eval()


def predict_probs(model, img_bgr, classes, device, multilabel=False):
    x = TF(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(x)
        p = torch.sigmoid(logits)[0] if multilabel else torch.softmax(logits, 1)[0]
    return {c: float(v) for c, v in zip(classes, p.cpu().numpy())}


def fmt_plan(plan):
    return "none" if not plan else "->".join(SHORT.get(d, d) for d in plan)


def save_single_grid(files, test_dir, ml_model, device, size, tau_ml):
    show = ["noisy", "hazy", "low_light", "blurry", "jpeg_compressed"]
    titles = ["Noisy", "Hazy", "Low-light", "Blurry", "JPEG"]
    fig, axes = plt.subplots(2, len(show), figsize=(10.5, 4.6), dpi=150)

    for j, (kind, title) in enumerate(zip(show, titles)):
        gt = center_crop_resize(cv2.imread(os.path.join(test_dir, files[j])), size)
        deg = degrade(gt, kind, np.random.default_rng(500 + j))
        probs = predict_probs(ml_model, deg, DEG_CLASSES, device, multilabel=True)
        plan = schedule(probs, threshold=tau_ml, order_mode="fixed")
        res, _ = apply_degradation_plan(deg, plan, use_retry=False, profile="v2")
        p0, s0 = calculate_metrics(gt, deg)
        p1, s1 = calculate_metrics(gt, res)

        axes[0, j].imshow(cv2.cvtColor(deg, cv2.COLOR_BGR2RGB))
        axes[0, j].set_title(title, fontsize=9)
        axes[0, j].set_xlabel(f"Deg: {p0:.2f} dB | {s0:.2f}", fontsize=7)
        axes[1, j].imshow(cv2.cvtColor(res, cv2.COLOR_BGR2RGB))
        axes[1, j].set_xlabel(f"Res: {p1:.2f} dB | {s1:.2f}\n[{fmt_plan(plan)}]", fontsize=6.5)
        for i in range(2):
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])

    out = os.path.join(OUT_DIR, "results_grid.png")
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out)


def save_multi_grid(files, test_dir, s_model, ml_model, device, size, tau_s, tau_ml):
    fig, axes = plt.subplots(len(MULTI_COMBOS), 4, figsize=(8.8, 13.0), dpi=150)
    col_titles = ["Degraded Input", "Single+Rule (v2)", "ML+Rule (v2, ours)", "Ground Truth"]

    for r, (name, kinds) in enumerate(MULTI_COMBOS):
        img_idx = r % len(files)
        gt = center_crop_resize(cv2.imread(os.path.join(test_dir, files[img_idx])), size)
        rng = np.random.default_rng(5000 + img_idx * 100 + r + 6)
        deg = gt.copy()
        for k in kinds:
            deg = degrade(deg, k, rng)

        s_probs = predict_probs(s_model, deg, SINGLE_CLASSES, device, multilabel=False)
        m_probs = predict_probs(ml_model, deg, DEG_CLASSES, device, multilabel=True)
        plan_s = schedule(s_probs, threshold=tau_s, order_mode="fixed")
        plan_m = schedule(m_probs, threshold=tau_ml, order_mode="fixed")

        res_s, _ = apply_degradation_plan(deg, plan_s, use_retry=False, profile="v2")
        res_m, _ = apply_degradation_plan(deg, plan_m, use_retry=False, profile="v2")

        p0, _ = calculate_metrics(gt, deg)
        ps, _ = calculate_metrics(gt, res_s)
        pm, _ = calculate_metrics(gt, res_m)

        panels = [
            (deg, f"{p0:.2f} dB"),
            (res_s, f"{ps:.2f} dB [{fmt_plan(plan_s)}]"),
            (res_m, f"{pm:.2f} dB [{fmt_plan(plan_m)}]"),
            (gt, "Reference"),
        ]
        for c, (im, label) in enumerate(panels):
            axes[r, c].imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
            axes[r, c].set_xlabel(label, fontsize=6.5)
            if r == 0:
                axes[r, c].set_title(col_titles[c], fontsize=8.5)
        axes[r, 0].set_ylabel(fmt_plan(kinds), fontsize=7.5)

    out = os.path.join(OUT_DIR, "results_multi_grid.png")
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out)


def save_failure_grid(files, test_dir, ml_model, device, size, tau_ml):
    # Find up to 2 genuine clean false positives across all test clean images
    clean_fps = []
    for f in files:
        gt = center_crop_resize(cv2.imread(os.path.join(test_dir, f)), size)
        probs = predict_probs(ml_model, gt, DEG_CLASSES, device, multilabel=True)
        plan = schedule(probs, threshold=tau_ml, order_mode="fixed")
        if plan:
            res, _ = apply_degradation_plan(gt, plan, use_retry=False, profile="v2")
            p1, s1 = calculate_metrics(gt, res)
            clean_fps.append((f, gt, res, plan, p1, s1))
        if len(clean_fps) == 2:
            break

    # Also add representative blurry+jpeg and blurry+noisy hard cases
    hard_cases = []
    for idx, (label, kinds) in enumerate([
        ("Hard: blur+jpeg", ["blurry", "jpeg_compressed"]),
        ("Hard: blur+noise", ["blurry", "noisy"]),
    ]):
        gt = center_crop_resize(cv2.imread(os.path.join(test_dir, files[idx])), size)
        rng = np.random.default_rng(7000 + idx)
        deg = gt.copy()
        for k in kinds:
            deg = degrade(deg, k, rng)
        probs = predict_probs(ml_model, deg, DEG_CLASSES, device, multilabel=True)
        plan = schedule(probs, threshold=tau_ml, order_mode="fixed")
        res, _ = apply_degradation_plan(deg, plan, use_retry=False, profile="v2")
        p0, s0 = calculate_metrics(gt, deg)
        p1, s1 = calculate_metrics(gt, res)
        hard_cases.append((label, deg, res, plan, p0, p1, s1))

    n_cols = len(clean_fps) + len(hard_cases)
    fig, axes = plt.subplots(2, n_cols, figsize=(2.4 * n_cols, 4.8), dpi=150)

    col = 0
    for f, gt, res, plan, p1, s1 in clean_fps:
        axes[0, col].imshow(cv2.cvtColor(gt, cv2.COLOR_BGR2RGB))
        axes[0, col].set_title(f"Clean FP ({f[:8]})", fontsize=7.5)
        axes[0, col].set_xlabel("Input: clean (inf dB)", fontsize=6.5)
        axes[1, col].imshow(cv2.cvtColor(res, cv2.COLOR_BGR2RGB))
        axes[1, col].set_xlabel(f"Out: {p1:.1f} dB | {s1:.2f}\n[{fmt_plan(plan)}]", fontsize=6.3)
        col += 1

    for label, deg, res, plan, p0, p1, s1 in hard_cases:
        axes[0, col].imshow(cv2.cvtColor(deg, cv2.COLOR_BGR2RGB))
        axes[0, col].set_title(label, fontsize=7.5)
        axes[0, col].set_xlabel(f"Deg: {p0:.2f} dB", fontsize=6.5)
        axes[1, col].imshow(cv2.cvtColor(res, cv2.COLOR_BGR2RGB))
        axes[1, col].set_xlabel(f"Out: {p1:.2f} dB | {s1:.2f}\n[{fmt_plan(plan)}]", fontsize=6.3)
        col += 1

    for r in range(2):
        for c in range(n_cols):
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])

    out = os.path.join(OUT_DIR, "results_failures.png")
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-dir", default=DEFAULT_TEST_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--tau-single", type=float, default=0.2)
    parser.add_argument("--tau-ml", type=float, default=0.5)
    args = parser.parse_args()

    s_name = "degradation_classifier.pth" if args.seed == 42 else f"degradation_classifier_seed{args.seed}.pth"
    m_name = (
        "degradation_classifier_multilabel.pth"
        if args.seed == 42
        else f"degradation_classifier_multilabel_seed{args.seed}.pth"
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    s_model = load_resnet18(os.path.join(MODEL_DIR, s_name), len(SINGLE_CLASSES), device)
    ml_model = load_resnet18(os.path.join(MODEL_DIR, m_name), len(DEG_CLASSES), device)

    files = sorted(
        f for f in os.listdir(args.test_dir)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    )
    if len(files) < 5:
        raise SystemExit(f"Need at least 5 images in {args.test_dir}")

    save_single_grid(files, args.test_dir, ml_model, device, args.size, args.tau_ml)
    save_multi_grid(files, args.test_dir, s_model, ml_model, device, args.size, args.tau_single, args.tau_ml)
    save_failure_grid(files, args.test_dir, ml_model, device, args.size, args.tau_ml)
    print("\nAll qualitative grids generated successfully.")


if __name__ == "__main__":
    main()