# eval_realblur_j.py (#2)
# Zero-shot evaluation on extracted RealBlur-J (234 scenes, 4,913 pairs; zero overlap with any training set).
# Uses official RealBlur_J_test_list.txt if present; otherwise evaluates deterministic 50-scene (~1,000 pair)
# OR all 234 scenes (default: all 234 scenes for fast models, 234-scene 1st-4-pairs = 936 pairs for PromptIR).
import os
import sys
import time
import argparse
import warnings

import cv2
import numpy as np
import pandas as pd
import torch

warnings.filterwarnings("ignore")

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_DIR)

from tools import calculate_metrics
from agent import DEG_ORDER, sharpen_s3_a2, enhance_gamma_025
from run_q1_revision import DEG_CLASSES, load_resnet18, model_path, load_promptir, promptir_tiled, cluster_boot_ci
from train_indoor_detector import infer_batch as ind_infer_batch, apply_ops as ind_apply_ops, infer_5patch

RB_ROOT = r"D:\MAIR_external\realblur\RealBlur-J_ECC_IMCORR_centroid_itensity_ref"
TEST_LIST = r"D:\MAIR_external\realblur\RealBlur_J_test_list.txt"
MODEL_DIR = os.path.join(PROJECT_DIR, "models")
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")
EXT_DIR = r"C:\MAIR_data\external"
PROMPTIR_DIR = os.path.join(EXT_DIR, "promptir")


def collect_pairs(max_per_scene=0, max_scenes=0):
    pairs = []
    if os.path.exists(TEST_LIST) and os.path.getsize(TEST_LIST) > 5000:
        print(f"Using official test list: {TEST_LIST}")
        base = os.path.dirname(RB_ROOT)
        with open(TEST_LIST, "r") as fh:
            for line in fh:
                parts = line.strip().split()
                if len(parts) >= 2:
                    gt_p = os.path.join(base, parts[0].replace("/", os.sep))
                    bl_p = os.path.join(base, parts[1].replace("/", os.sep))
                    if os.path.exists(gt_p) and os.path.exists(bl_p):
                        sc = parts[0].split("/")[1] if "/" in parts[0] else os.path.basename(os.path.dirname(os.path.dirname(gt_p)))
                        pairs.append((sc, bl_p, gt_p))
        if pairs:
            return pairs, "official_test_list"

    scenes = sorted(d for d in os.listdir(RB_ROOT) if os.path.isdir(os.path.join(RB_ROOT, d)))
    if max_scenes > 0:
        # Evenly spaced across all 234 scenes
        idxs = np.linspace(0, len(scenes) - 1, min(max_scenes, len(scenes)), dtype=int)
        scenes = [scenes[i] for i in idxs]
    for sc in scenes:
        gt_d = os.path.join(RB_ROOT, sc, "gt")
        bl_d = os.path.join(RB_ROOT, sc, "blur")
        if not (os.path.isdir(gt_d) and os.path.isdir(bl_d)):
            continue
        gts = sorted(f for f in os.listdir(gt_d) if f.startswith("gt_") and f.endswith(".png"))
        if max_per_scene > 0:
            gts = gts[:max_per_scene]
        for gf in gts:
            bf = gf.replace("gt_", "blur_")
            gp, bp = os.path.join(gt_d, gf), os.path.join(bl_d, bf)
            if os.path.exists(bp):
                pairs.append((sc, bp, gp))
    return pairs, f"all_scenes_capped_{max_per_scene}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-per-scene", type=int, default=4, help="4 per scene across 234 scenes ≈ 936 pairs (matches official 980-pair scale)")
    ap.add_argument("--skip-promptir", action="store_true")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pairs, tag = collect_pairs(max_per_scene=args.max_per_scene)
    scenes = sorted(set(p[0] for p in pairs))
    print(f"RealBlur-J [{tag}]: {len(pairs)} pairs across {len(scenes)} scenes | Device: {dev}")

    # Load models
    m_orig = load_resnet18(model_path("bce_mixed", 42), 5, dev)
    m_ind = load_resnet18(os.path.join(MODEL_DIR, "indoor_bce_mixed_seed42.pth"), 5, dev)
    tau_orig, tau_ind = 0.65, 0.60

    pir_zs = None
    pir_ft = None
    if not args.skip_promptir:
        pir_zs = load_promptir(dev)
        ft_path = os.path.join(MODEL_DIR, "promptir_5task_ft.pth")
        if os.path.exists(ft_path):
            sys.path.insert(0, PROMPTIR_DIR)
            from model import PromptIR
            pir_ft = PromptIR(decoder=True)
            pir_ft.load_state_dict(torch.load(ft_path, map_location="cpu", weights_only=False), strict=True)
            pir_ft = pir_ft.to(dev).eval()
            print("Loaded fine-tuned 5-task PromptIR:", ft_path)

    rows = []
    t0 = time.time()
    for i, (sc, bp, gp) in enumerate(pairs):
        bl = cv2.imread(bp)
        gt = cv2.imread(gp)
        if bl is None or gt is None:
            continue
        p0, s0 = calculate_metrics(gt, bl)
        pu, su = calculate_metrics(gt, sharpen_s3_a2(bl))
        pg, sg = calculate_metrics(gt, enhance_gamma_025(bl))

        # Original bce_mixed (resize-224)
        po = ind_infer_batch(m_orig, [bl], dev)[0]
        plo = sorted([c for c, v in zip(DEG_CLASSES, po) if v >= tau_orig], key=DEG_ORDER.index)
        oo_p, oo_s = calculate_metrics(gt, ind_apply_ops(bl, plo, False, True))

        # Indoor-retrained bce_mixed (resize-224 & 5-patch mean, adaptive gamma)
        pi_r = ind_infer_batch(m_ind, [bl], dev)[0]
        pli_r = sorted([c for c, v in zip(DEG_CLASSES, pi_r) if v >= tau_ind], key=DEG_ORDER.index)
        oi_p, oi_s = calculate_metrics(gt, ind_apply_ops(bl, pli_r, True, True))

        pi_5 = infer_5patch(m_ind, bl, dev, mode="mean")
        pli_5 = sorted([c for c, v in zip(DEG_CLASSES, pi_5) if v >= tau_ind], key=DEG_ORDER.index)
        o5_p, o5_s = calculate_metrics(gt, ind_apply_ops(bl, pli_5, True, True))

        r = {
            "scene": sc, "blur_path": os.path.basename(bp),
            "hit_blur_orig": int("blurry" in plo), "fp_ll_orig": int("low_light" in plo),
            "hit_blur_ind": int("blurry" in pli_r), "fp_ll_ind": int("low_light" in pli_r),
            "hit_blur_ind5": int("blurry" in pli_5), "fp_ll_ind5": int("low_light" in pli_5),
            "in_p": p0, "in_s": s0,
            "unsharp_p": pu, "unsharp_s": su,
            "gam_p": pg, "gam_s": sg,
            "orig_p": oo_p, "orig_s": oo_s,
            "ind_p": oi_p, "ind_s": oi_s,
            "ind5_p": o5_p, "ind5_s": o5_s,
        }
        if pir_zs is not None:
            pz_o = promptir_tiled(pir_zs, bl, dev, tile=512, overlap=32, fp16=True)
            r["pir_zs_p"], r["pir_zs_s"] = calculate_metrics(gt, pz_o)
        if pir_ft is not None:
            pf_o = promptir_tiled(pir_ft, bl, dev, tile=512, overlap=32, fp16=True)
            r["pir_ft_p"], r["pir_ft_s"] = calculate_metrics(gt, pf_o)
        rows.append(r)

        if (i + 1) % 150 == 0 or (i + 1) == len(pairs):
            print(f"  RealBlur-J: {i+1}/{len(pairs)} ({time.time()-t0:.1f}s)")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS_DIR, "fix2_realblur_j_full.csv"), index=False)
    sc_df = df.groupby("scene").mean(numeric_only=True)
    print(f"\n=== #2 REALBLUR-J SUMMARY ({len(df)} pairs across {len(sc_df)} scenes) ===")
    print(f"  Detection -> Orig: blur={df['hit_blur_orig'].mean()*100:.1f}% ll={df['fp_ll_orig'].mean()*100:.1f}% | Indoor: blur={df['hit_blur_ind'].mean()*100:.1f}% ll={df['fp_ll_ind'].mean()*100:.1f}% | Indoor-5p: blur={df['hit_blur_ind5'].mean()*100:.1f}% ll={df['fp_ll_ind5'].mean()*100:.1f}%")
    for lbl, pk, sk in [
        ("Input", "in_p", "in_s"),
        ("always_unsharp", "unsharp_p", "unsharp_s"),
        ("always_gamma_0.25", "gam_p", "gam_s"),
        ("Orig bce_mixed", "orig_p", "orig_s"),
        ("Indoor bce_mixed", "ind_p", "ind_s"),
        ("Indoor 5-patch", "ind5_p", "ind5_s"),
        ("PromptIR (3-task zs)", "pir_zs_p", "pir_zs_s"),
        ("PromptIR (5-task ft)", "pir_ft_p", "pir_ft_s"),
    ]:
        if pk in sc_df.columns:
            dm, lo, hi = cluster_boot_ci((sc_df[pk] - sc_df["in_p"]).values, 10000, 42)
            print(f"  {lbl:22s}: PSNR={sc_df[pk].mean():.2f} ({dm:+.2f} [{lo:+.2f},{hi:+.2f}]) | SSIM={sc_df[sk].mean():.4f}")


if __name__ == "__main__":
    main()
