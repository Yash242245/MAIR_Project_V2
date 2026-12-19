# run_revision_fixes.py - Solves M3, M4, M5, M6, M7 across all 3 seeds (42, 43, 44)
import os
import time
import warnings
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision
import skimage
import scipy
from scipy.stats import wilcoxon
from torchvision import models, transforms

from degradations import degrade, center_crop_resize
from tools import calculate_metrics
from agent import (
    schedule,
    apply_degradation_plan,
    order_degradations,
    denoise_nlm30,
    sharpen_s3_a2,
    jpeg_bilateral,
    enhance_gamma_025,
    dehaze_dcp_w95_t15,
    denoise_gauss5,
)

warnings.filterwarnings("ignore")

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
VAL_DIR = os.path.join(PROJECT_DIR, "dataset_split", "val", "clean")
TEST_DIR = os.path.join(PROJECT_DIR, "dataset_split", "test", "clean")
MODEL_DIR = os.path.join(PROJECT_DIR, "models")
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

SEEDS = [42, 43, 44]
SIZE = 224
SINGLE_CLASSES = ["blurry", "clean", "hazy", "jpeg_compressed", "low_light", "noisy"]
DEG_CLASSES = ["blurry", "hazy", "jpeg_compressed", "low_light", "noisy"]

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

TEST_MULTI = [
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


def load_resnet18(path, n_cls, device):
    m = models.resnet18(weights=None)
    m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.fc.in_features, n_cls))
    m.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return m.to(device).eval()


def infer_probs(model, img_bgr, classes, device, multilabel=False):
    x = TF(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(x)
        p = torch.sigmoid(logits)[0] if multilabel else torch.softmax(logits, dim=1)[0]
    return {c: float(v) for c, v in zip(classes, p.cpu().numpy())}


def holm_bonferroni(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    rmax = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        rmax = max(rmax, val)
        adj[idx] = rmax
    return adj.tolist()


def eval_set_metrics(y_true, y_pred):
    exact = float((y_true == y_pred).all(axis=1).mean())
    f1s = []
    for k in range(y_true.shape[1]):
        tp = int((y_true[:, k] & y_pred[:, k]).sum())
        fp = int(((1 - y_true[:, k]) & y_pred[:, k]).sum())
        fn = int((y_true[:, k] & (1 - y_pred[:, k])).sum())
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1s.append(2 * p * r / (p + r) if (p + r) > 0 else 0.0)
    return float(np.mean(f1s)), exact


def apply_smart_plan(img, plan, suppress_only=False):
    """M3 conflict-aware rule: skip unsharp when noisy or jpeg_compressed co-occur.
    If suppress_only=False, also swap gauss5 -> nlm30 when blurry+noisy co-occur.
    """
    out = img.copy()
    has_blur = "blurry" in plan
    has_noise = "noisy" in plan
    has_jpeg = "jpeg_compressed" in plan
    for c in plan:
        if c == "blurry" and (has_noise or has_jpeg):
            continue  # avoid amplifying noise / JPEG blocks
        if c == "jpeg_compressed":
            out = jpeg_bilateral(out)
        elif c == "noisy":
            out = denoise_nlm30(out) if (not suppress_only and has_blur) else denoise_gauss5(out)
        elif c == "blurry":
            out = sharpen_s3_a2(out)
        elif c == "low_light":
            out = enhance_gamma_025(out)
        elif c == "hazy":
            out = dehaze_dcp_w95_t15(out)
    return out


def main():
    print("=== SOFTWARE VERSIONS (for reproducibility) ===")
    print(f"torch={torch.__version__}, torchvision={torchvision.__version__}, "
          f"cv2={cv2.__version__}, skimage={skimage.__version__}, "
          f"scipy={scipy.__version__}, numpy={np.__version__}, pandas={pd.__version__}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    val_files = sorted(f for f in os.listdir(VAL_DIR) if f.lower().endswith((".png", ".jpg", ".jpeg")))
    test_files = sorted(f for f in os.listdir(TEST_DIR) if f.lower().endswith((".png", ".jpg", ".jpeg")))
    print(f"Val clean images: {len(val_files)} | Test clean images: {len(test_files)}")

    # Pre-build deterministic val & test images once in RAM
    val_samples = []
    for i, f in enumerate(val_files):
        gt = center_crop_resize(cv2.imread(os.path.join(VAL_DIR, f)), SIZE)
        for j, (cname, kinds) in enumerate(VAL_COMBOS):
            rng = np.random.default_rng(10_000 + i * 100 + j)
            deg = gt.copy()
            for k in kinds:
                deg = degrade(deg, k, rng)
            y = np.array([1 if c in kinds else 0 for c in DEG_CLASSES], dtype=int)
            val_samples.append((cname, deg, y))

    test_clean = [center_crop_resize(cv2.imread(os.path.join(TEST_DIR, f)), SIZE) for f in test_files]
    test_multi = []
    for i, f in enumerate(test_files):
        gt = test_clean[i]
        for ci, (cname, kinds) in enumerate(TEST_MULTI):
            rng = np.random.default_rng(5000 + i * 100 + ci)
            deg = gt.copy()
            for k in kinds:
                deg = degrade(deg, k, rng)
            p0, s0 = calculate_metrics(gt, deg)
            test_multi.append((f, cname, kinds, gt, deg, p0, s0))

    # GPU warm-up
    dummy = torch.zeros(1, 3, 224, 224, device=device)

    all_tau_val = []
    frozen_summary = []
    tp_breakdown = []
    per_class_rows = []
    cluster_stats = []
    ablation_rows = []

    for seed in SEEDS:
        t0 = time.time()
        s_ckpt = os.path.join(MODEL_DIR, "degradation_classifier.pth" if seed == 42 else f"degradation_classifier_seed{seed}.pth")
        m_ckpt = os.path.join(MODEL_DIR, "degradation_classifier_multilabel.pth" if seed == 42 else f"degradation_classifier_multilabel_seed{seed}.pth")
        s_model = load_resnet18(s_ckpt, len(SINGLE_CLASSES), device)
        ml_model = load_resnet18(m_ckpt, len(DEG_CLASSES), device)

        with torch.no_grad():
            _ = s_model(dummy)
            _ = ml_model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()

        # --- M6: Validation τ sweep (ZERO test leakage!) ---
        vy_true = np.vstack([y for _, _, y in val_samples])
        v_probs = np.array([
            [infer_probs(ml_model, deg, DEG_CLASSES, device, True)[c] for c in DEG_CLASSES]
            for _, deg, _ in val_samples
        ])
        best_tau, best_f1 = 0.5, -1.0
        for tau in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
            vy_pred = (v_probs >= tau).astype(int)
            mf1, ex = eval_set_metrics(vy_true, vy_pred)
            clean_mask = (vy_true.sum(axis=1) == 0)
            c_fpr = float((vy_pred[clean_mask].sum(axis=1) > 0).mean())
            all_tau_val.append({"seed": seed, "tau": tau, "val_macro_f1": mf1, "val_exact": ex, "val_clean_fpr": c_fpr})
            if mf1 > best_f1:
                best_f1, best_tau = mf1, tau

        # --- M7: Clean control — compare τ=0.5, val-selected best_tau, and 2-stage Clean Gate ---
        clean_gate_fp = clean_tau_fp = clean_best_fp = 0
        clean_gate_ssim, clean_tau_ssim, clean_best_ssim = [], [], []
        clean_gate_psnr_fp, clean_tau_psnr_fp, clean_best_psnr_fp = [], [], []

        for gt in test_clean:
            s_p = infer_probs(s_model, gt, SINGLE_CLASSES, device, False)
            m_p = infer_probs(ml_model, gt, DEG_CLASSES, device, True)
            s_top = max(s_p, key=s_p.get)

            for tag, plan, fp_ctr, ssim_l, psnr_l in [
                ("t05", schedule(m_p, 0.5), 0, clean_tau_ssim, clean_tau_psnr_fp),
                ("tbest", schedule(m_p, best_tau), 0, clean_best_ssim, clean_best_psnr_fp),
                ("gate", [] if s_top == "clean" else schedule(m_p, best_tau), 0, clean_gate_ssim, clean_gate_psnr_fp),
            ]:
                rest, _ = apply_degradation_plan(gt, plan, use_retry=False, profile="v2")
                p1, s1 = calculate_metrics(gt, rest)
                ssim_l.append(s1)
                if plan:
                    psnr_l.append(p1)
                    if tag == "t05":
                        clean_tau_fp += 1
                    elif tag == "tbest":
                        clean_best_fp += 1
                    else:
                        clean_gate_fp += 1

        frozen_summary.append({
            "seed": seed, "val_best_tau": best_tau,
            "clean_fpr_t05": clean_tau_fp / len(test_clean),
            "clean_ssim_t05": float(np.mean(clean_tau_ssim)),
            "clean_fp_psnr_t05": float(np.mean(clean_tau_psnr_fp)) if clean_tau_psnr_fp else np.nan,
            "clean_fpr_tbest": clean_best_fp / len(test_clean),
            "clean_ssim_tbest": float(np.mean(clean_best_ssim)),
            "clean_fp_psnr_tbest": float(np.mean(clean_best_psnr_fp)) if clean_best_psnr_fp else np.nan,
            "clean_fpr_gate": clean_gate_fp / len(test_clean),
            "clean_ssim_gate": float(np.mean(clean_gate_ssim)),
            "clean_fp_psnr_gate": float(np.mean(clean_gate_psnr_fp)) if clean_gate_psnr_fp else np.nan,
        })

        # --- Multi-degradation test: M3, M4, M5, M6 ---
        ty_true, ty_pred_05 = [], []
        tp_pair = pred_pair = tp_triple = pred_triple = fp_triple_from_pair = 0
        seed_rows = []

        for f, cname, kinds, gt, deg, p0, s0 in test_multi:
            s_p = infer_probs(s_model, deg, SINGLE_CLASSES, device, False)
            m_p = infer_probs(ml_model, deg, DEG_CLASSES, device, True)
            s_top = max(s_p, key=s_p.get)

            p_single_rule = schedule(s_p, 0.2, "fixed")
            p_ml_05 = schedule(m_p, 0.5, "fixed")
            p_ml_rev = schedule(m_p, 0.5, "reverse")
            p_ml_prob = schedule(m_p, 0.5, "prob_desc")
            p_ml_best = schedule(m_p, best_tau, "fixed")
            p_ml_gate = [] if s_top == "clean" else p_ml_best
            p_oracle = order_degradations(kinds, order_mode="fixed")

            # M4 exact TP vs predicted counts (at τ=0.5)
            yt = np.array([1 if c in kinds else 0 for c in DEG_CLASSES], dtype=int)
            yp = np.array([1 if c in p_ml_05 else 0 for c in DEG_CLASSES], dtype=int)
            ty_true.append(yt)
            ty_pred_05.append(yp)

            if len(p_ml_05) == 2:
                pred_pair += 1
            if len(p_ml_05) == 3:
                pred_triple += 1
                if len(kinds) == 2:
                    fp_triple_from_pair += 1
            if len(kinds) == 2 and (yt == yp).all():
                tp_pair += 1
            if len(kinds) == 3 and (yt == yp).all():
                tp_triple += 1

            # Evaluate all methods
            configs = [
                ("single_rule_v2", apply_degradation_plan(deg, p_single_rule, use_retry=False, profile="v2")[0]),
                ("ml_rule_t05", apply_degradation_plan(deg, p_ml_05, use_retry=False, profile="v2")[0]),
                ("ml_rule_tbest", apply_degradation_plan(deg, p_ml_best, use_retry=False, profile="v2")[0]),
                ("ml_gate_tbest", apply_degradation_plan(deg, p_ml_gate, use_retry=False, profile="v2")[0]),
                ("ml_reverse_t05", apply_degradation_plan(deg, p_ml_rev, use_retry=False, profile="v2")[0]),
                ("ml_prob_desc_t05", apply_degradation_plan(deg, p_ml_prob, use_retry=False, profile="v2")[0]),
                ("ml_suppress_unsharp", apply_smart_plan(deg, p_ml_05, suppress_only=True)),
                ("ml_smart_nlm", apply_smart_plan(deg, p_ml_05, suppress_only=False)),
                ("oracle_v2", apply_degradation_plan(deg, p_oracle, use_retry=False, profile="v2")[0]),
            ]
            for mname, rest in configs:
                p1, s1 = calculate_metrics(gt, rest)
                seed_rows.append([f, cname, mname, p1 - p0, s1 - s0])

        tp_breakdown.append({
            "seed": seed,
            "tp_exact_pairs_of_600": tp_pair,
            "pred_2tool_plans": pred_pair,
            "tp_exact_triples_of_120": tp_triple,
            "pred_3tool_plans": pred_triple,
            "fp_3tool_from_pairs": fp_triple_from_pair,
        })

        # Per-class P/R/F1 on multi-deg test (M4 / m7)
        yt_arr, yp_arr = np.vstack(ty_true), np.vstack(ty_pred_05)
        for k, cname in enumerate(DEG_CLASSES):
            tp = int((yt_arr[:, k] & yp_arr[:, k]).sum())
            fp = int(((1 - yt_arr[:, k]) & yp_arr[:, k]).sum())
            fn = int((yt_arr[:, k] & (1 - yp_arr[:, k])).sum())
            pr = tp / (tp + fp) if (tp + fp) else 0.0
            rc = tp / (tp + fn) if (tp + fn) else 0.0
            f1 = 2 * pr * rc / (pr + rc) if (pr + rc) else 0.0
            per_class_rows.append({"seed": seed, "class": cname, "precision": pr, "recall": rc, "f1": f1, "fp": fp, "fn": fn})

        sdf = pd.DataFrame(seed_rows, columns=["image", "combo", "method", "psnr_gain", "ssim_gain"])
        for mname, grp in sdf.groupby("method"):
            ablation_rows.append({
                "seed": seed, "method": mname,
                "psnr_gain": grp["psnr_gain"].mean(),
                "ssim_gain": grp["ssim_gain"].mean(),
            })

        # Cluster-level paired Wilcoxon (N=120 independent source images!)
        img_mean_p = sdf.groupby(["image", "method"])["psnr_gain"].mean().unstack()
        img_mean_s = sdf.groupby(["image", "method"])["ssim_gain"].mean().unstack()
        comps = [c for c in img_mean_p.columns if c != "ml_rule_t05"]
        raw_pp, raw_ps, s_stats = [], [], []
        for c in comps:
            dp = (img_mean_p["ml_rule_t05"] - img_mean_p[c]).values
            ds = (img_mean_s["ml_rule_t05"] - img_mean_s[c]).values
            wp, pp = (0.0, 1.0) if np.allclose(dp, 0) else wilcoxon(dp)
            ws, ps = (0.0, 1.0) if np.allclose(ds, 0) else wilcoxon(ds)
            raw_pp.append(float(pp))
            raw_ps.append(float(ps))
            s_stats.append({
                "seed": seed, "compared_to": c, "n_clusters": len(dp),
                "diff_psnr": round(float(dp.mean()), 4), "W_psnr": float(wp), "p_psnr_raw": float(pp),
                "diff_ssim": round(float(ds.mean()), 4), "W_ssim": float(ws), "p_ssim_raw": float(ps),
            })
        adj_pp = holm_bonferroni(raw_pp)
        adj_ps = holm_bonferroni(raw_ps)
        for r, ap, as_ in zip(s_stats, adj_pp, adj_ps):
            r["p_psnr_holm"] = round(ap, 6)
            r["p_ssim_holm"] = round(as_, 6)
            r["p_psnr_raw"] = round(r["p_psnr_raw"], 6)
            r["p_ssim_raw"] = round(r["p_ssim_raw"], 6)
        cluster_stats.extend(s_stats)

        print(f"Finished seed {seed} in {time.time() - t0:.1f}s (val_best_tau={best_tau})")

    # Save & print all summary tables
    val_tau_df = pd.DataFrame(all_tau_val).groupby("tau")[["val_macro_f1", "val_exact", "val_clean_fpr"]].agg(["mean", "std"]).round(4)
    val_tau_df.to_csv(os.path.join(RESULTS_DIR, "revision_val_tau_sweep.csv"))
    print("\n=== M6: VALIDATION τ SWEEP (3-seed mean ± std, 1440 val samples/seed) ===")
    print(val_tau_df.to_string())

    fz_df = pd.DataFrame(frozen_summary).round(4)
    fz_df.to_csv(os.path.join(RESULTS_DIR, "revision_clean_gate.csv"), index=False)
    print("\n=== M7: CLEAN CONTROL — τ=0.5 vs VAL-BEST τ vs TWO-STAGE ARGMAX GATE ===")
    print(fz_df.to_string(index=False))

    tp_df = pd.DataFrame(tp_breakdown)
    tp_df.to_csv(os.path.join(RESULTS_DIR, "revision_tp_counts.csv"), index=False)
    print("\n=== M4: EXACT TP COUNTS vs PREDICTED COUNTS (600 pairs, 120 triples) ===")
    print(tp_df.to_string(index=False))

    pc_df = pd.DataFrame(per_class_rows).groupby("class")[["precision", "recall", "f1", "fp", "fn"]].mean().round(4)
    pc_df.to_csv(os.path.join(RESULTS_DIR, "revision_per_class_f1.csv"))
    print("\n=== M4/m7: PER-CLASS MULTI-LABEL F1 ON MULTI-DEG TEST (3-seed mean) ===")
    print(pc_df.to_string())

    ab_df = pd.DataFrame(ablation_rows).groupby("method")[["psnr_gain", "ssim_gain"]].agg(["mean", "std"]).round(4)
    ab_df.to_csv(os.path.join(RESULTS_DIR, "revision_conflict_ablations.csv"))
    print("\n=== M3/M7: CONFLICT-AWARE & GATE ABLATIONS (3-seed mean ± std) ===")
    print(ab_df.to_string())

    st_df = pd.DataFrame(cluster_stats)
    st_df.to_csv(os.path.join(RESULTS_DIR, "revision_cluster_wilcoxon_n120.csv"), index=False)
    print("\n=== M5/M6: CLUSTER-LEVEL WILCOXON (N=120 SOURCE IMAGES, vs ml_rule_t05) ===")
    print(st_df[st_df["seed"] == 42].to_string(index=False))
    print("\nAll revision CSVs saved to:", RESULTS_DIR)


if __name__ == "__main__":
    main()