# run_extra_benchmarks.py
# Resolves remaining partially/mostly resolved reviewer items:
#   - M3: 3-seed (42, 43, 44) 2x2 factorial (Loss x Training Data) with val-tuned tau*
#   - M7: Formal TOST equivalence tests for the clean gate + 3-realization TRUE Oracle (M1)
#   - M5: Pretrained PromptIR (35.6M) head-to-head on 720 pairs + single/clean + 224/512/2K timing
#   - M6: Paired real-world evaluation (LOL eval15, SIDD val) + NR-IQA (NIQE, MUSIQ) on real_images
import os
import sys
import glob
import time
import argparse
import warnings
from itertools import permutations, combinations

import cv2
import numpy as np
import pandas as pd
import scipy.io as sio
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats
from torchvision import models, transforms
from sklearn.metrics import f1_score

warnings.filterwarnings("ignore")

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_DIR)

from degradations import degrade, center_crop_resize
from tools import calculate_metrics
from agent import (
    DEG_ORDER,
    jpeg_bilateral,
    denoise_gauss5,
    denoise_nlm30,
    sharpen_s3_a2,
    enhance_gamma_025,
    dehaze_dcp_w95_t15,
)

DATA_ROOT = r"C:\MAIR_data\dataset_split" if os.path.isdir(r"C:\MAIR_data\dataset_split") else os.path.join(PROJECT_DIR, "dataset_split")
FULL_2K_DIR = os.path.join(PROJECT_DIR, "clean_images")
VAL_DIR = os.path.join(DATA_ROOT, "val", "clean")
TEST_DIR = os.path.join(DATA_ROOT, "test", "clean")
MODEL_DIR = os.path.join(PROJECT_DIR, "models")
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")
REAL_DIR = os.path.join(PROJECT_DIR, "real_images")
EXT_DIR = r"C:\MAIR_data\external"
PROMPTIR_DIR = os.path.join(EXT_DIR, "promptir")

os.makedirs(RESULTS_DIR, exist_ok=True)

SINGLE_CLASSES = ["blurry", "clean", "hazy", "jpeg_compressed", "low_light", "noisy"]
DEG_CLASSES = ["blurry", "hazy", "jpeg_compressed", "low_light", "noisy"]
NON_CLEAN_IDX = [SINGLE_CLASSES.index(c) for c in DEG_CLASSES]
SEEDS = [42, 43, 44]
SIZE = 224

OPS_V2 = {
    "jpeg_compressed": jpeg_bilateral,
    "noisy": denoise_gauss5,
    "blurry": sharpen_s3_a2,
    "low_light": enhance_gamma_025,
    "hazy": dehaze_dcp_w95_t15,
}

COMBOS = [
    ("blurry+noisy", ["blurry", "noisy"]),
    ("hazy+jpeg_compressed", ["hazy", "jpeg_compressed"]),
    ("low_light+noisy", ["low_light", "noisy"]),
    ("low_light+noisy+jpeg_compressed", ["low_light", "noisy", "jpeg_compressed"]),
    ("low_light+hazy", ["low_light", "hazy"]),
    ("blurry+jpeg_compressed", ["blurry", "jpeg_compressed"]),
]

VAL_COMBOS = [
    ("clean", []),
    ("blurry", ["blurry"]),
    ("hazy", ["hazy"]),
    ("jpeg_compressed", ["jpeg_compressed"]),
    ("low_light", ["low_light"]),
    ("noisy", ["noisy"]),
] + COMBOS

TF = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def load_resnet18(path, n_cls, dev):
    m = models.resnet18(weights=None)
    m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.fc.in_features, n_cls))
    m.load_state_dict(torch.load(path, map_location=dev, weights_only=True))
    return m.to(dev).eval()


def infer_batch(model, imgs_bgr, dev, multilabel=False, drop_clean=False, batch_size=64):
    outs = []
    for i in range(0, len(imgs_bgr), batch_size):
        chunk = [TF(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)) for im in imgs_bgr[i:i + batch_size]]
        x = torch.stack(chunk).to(dev)
        with torch.no_grad():
            logits = model(x)
            p = torch.sigmoid(logits) if multilabel else torch.softmax(logits, dim=1)
        arr = p.cpu().numpy()
        outs.append(arr)
    full = np.vstack(outs)
    if drop_clean:
        return full[:, NON_CLEAN_IDX], full
    return full, full


def infer_one(model, img_bgr, dev, multilabel=False, drop_clean=False):
    x = TF(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)).unsqueeze(0).to(dev)
    with torch.no_grad():
        logits = model(x)
        p = torch.sigmoid(logits)[0] if multilabel else torch.softmax(logits, dim=1)[0]
    arr = p.cpu().numpy()
    if drop_clean:
        return arr[NON_CLEAN_IDX], arr
    return arr, arr


def apply_seq(img, seq, suppress_unsharp=False, smart_nlm=False):
    out = img.copy()
    has_blur = "blurry" in seq
    has_noise = "noisy" in seq
    has_jpeg = "jpeg_compressed" in seq
    for c in seq:
        if suppress_unsharp and c == "blurry" and (has_noise or has_jpeg):
            continue
        if smart_nlm and c == "noisy" and has_blur:
            out = denoise_nlm30(out)
        else:
            out = OPS_V2[c](out)
    return out


def build_split_data(folder, combos, seed_offset):
    files = sorted(f for f in os.listdir(folder) if f.lower().endswith((".png", ".jpg", ".jpeg")))
    clean_imgs = [center_crop_resize(cv2.imread(os.path.join(folder, f)), SIZE) for f in files]
    rows = []
    for i, (f, gt) in enumerate(zip(files, clean_imgs)):
        for j, (cname, kinds) in enumerate(combos):
            rng = np.random.default_rng(seed_offset + i * 100 + j)
            deg = gt.copy()
            for k in kinds:
                deg = degrade(deg, k, rng)
            y = np.zeros(len(DEG_CLASSES), dtype=int)
            for k in kinds:
                y[DEG_CLASSES.index(k)] = 1
            rows.append((f, cname, kinds, gt, deg, y))
    return files, clean_imgs, rows


def tune_tau(probs, ys):
    best_tau, best_f1, best_ex = 0.5, -1.0, 0.0
    taus = np.round(np.arange(0.05, 0.91, 0.05), 2)
    for t in taus:
        yp = (probs >= t).astype(int)
        mf1 = float(f1_score(ys, yp, average="macro", zero_division=0))
        ex = float((ys == yp).all(axis=1).mean())
        if mf1 > best_f1:
            best_f1, best_tau, best_ex = mf1, float(t), ex
    return best_tau, best_f1, best_ex


def tost_paired(diffs, margin, alpha=0.05):
    """Paired Two One-Sided Tests (TOST) for equivalence within [-margin, +margin]."""
    d = np.asarray(diffs, dtype=np.float64)
    n = len(d)
    mean = float(np.mean(d))
    sd = float(np.std(d, ddof=1))
    se = sd / np.sqrt(n)
    t_crit = float(stats.t.ppf(1.0 - alpha, df=n - 1))
    ci90_lo = mean - t_crit * se
    ci90_hi = mean + t_crit * se
    if se == 0.0:
        equiv = (-margin < mean < margin)
        p_lo = 0.0 if mean > -margin else 1.0
        p_hi = 0.0 if mean < margin else 1.0
    else:
        t_lo = (mean - (-margin)) / se
        t_hi = (margin - mean) / se
        p_lo = float(1.0 - stats.t.cdf(t_lo, df=n - 1))
        p_hi = float(1.0 - stats.t.cdf(t_hi, df=n - 1))
        equiv = (max(p_lo, p_hi) < alpha)
    return {
        "n": n,
        "mean": round(mean, 5),
        "sd": round(sd, 5),
        "margin": margin,
        "ci90": f"[{ci90_lo:+.5f}, {ci90_hi:+.5f}]",
        "p_lower": float(p_lo),
        "p_upper": float(p_hi),
        "p_tost": float(max(p_lo, p_hi)),
        "equivalent": bool(equiv),
    }


def model_path(cell, seed):
    if cell == "softmax_single":
        return os.path.join(MODEL_DIR, "degradation_classifier.pth" if seed == 42 else f"degradation_classifier_seed{seed}.pth")
    if cell == "bce_single":
        return os.path.join(MODEL_DIR, f"control_bce_single_seed{seed}.pth")
    if cell == "softmax_mixed":
        return os.path.join(MODEL_DIR, f"control_softmax_mixed_seed{seed}.pth")
    if cell == "bce_mixed":
        return os.path.join(MODEL_DIR, "degradation_classifier_multilabel.pth" if seed == 42 else f"degradation_classifier_multilabel_seed{seed}.pth")
    raise ValueError(cell)


# ===================== PART 1: M3 (3-seed 2x2 factorial) + M7 (TOST) + M1 (3-real TRUE Oracle) =====================
def run_m3_m7_m1(dev):
    print("\n=== [M3] 3-SEED 2x2 FACTORIAL (LOSS x TRAINING DATA, SEEDS 42/43/44) ===")
    _, _, val_rows = build_split_data(VAL_DIR, VAL_COMBOS, 10_000)
    _, _, id_r0 = build_split_data(TEST_DIR, COMBOS, 50_000)

    val_imgs = [r[4] for r in val_rows]
    val_y = np.vstack([r[5] for r in val_rows])
    id_imgs = [r[4] for r in id_r0]
    id_y = np.vstack([r[5] for r in id_r0])

    cells = [
        ("softmax_single", 6, False, True),
        ("bce_single", 5, True, False),
        ("softmax_mixed", 6, False, True),
        ("bce_mixed", 5, True, False),
    ]

    m3_rows = []
    tau_map = {}
    for seed in SEEDS:
        for cname, n_cls, is_ml, drop_clean in cells:
            p = model_path(cname, seed)
            if not os.path.exists(p):
                print(f"  [SKIP missing] {p}")
                continue
            mdl = load_resnet18(p, n_cls, dev)
            vp, _ = infer_batch(mdl, val_imgs, dev, is_ml, drop_clean)
            tp, _ = infer_batch(mdl, id_imgs, dev, is_ml, drop_clean)
            tau, vf1, vex = tune_tau(vp, val_y)
            if cname == "bce_mixed":
                tau_map[seed] = tau
            yp = (tp >= tau).astype(int)
            ex = float((id_y == yp).all(axis=1).mean())
            mf1 = float(f1_score(id_y, yp, average="micro", zero_division=0))
            mac = float(f1_score(id_y, yp, average="macro", zero_division=0))
            m3_rows.append({
                "cell": cname, "seed": seed, "val_tau": tau,
                "val_macro_f1": round(vf1, 4), "val_exact": round(vex, 4),
                "id_exact": round(ex, 4), "id_micro_f1": round(mf1, 4), "id_macro_f1": round(mac, 4),
            })
            print(f"  {cname:15s} s{seed} | val tau*={tau:.2f} (F1={vf1:.4f}) | ID exact={ex:.4f}, microF1={mf1:.4f}")

    m3df = pd.DataFrame(m3_rows)
    m3df.to_csv(os.path.join(RESULTS_DIR, "extra_m3_factorial_3seed.csv"), index=False)
    print("\n--- M3 3-Seed Summary (mean ± std) ---")
    print(m3df.groupby("cell")[["val_tau", "val_macro_f1", "id_exact", "id_micro_f1", "id_macro_f1"]].agg(["mean", "std"]).round(4).to_string())

    # ---- M1: TRUE Brute-Force Oracle across ALL 3 realizations ----
    print("\n=== [M1] TRUE BRUTE-FORCE ORACLE ACROSS ALL 3 REALIZATIONS ===")
    real_rows = []
    oracle_r_means = []
    for r_idx, offset in enumerate([50_000, 60_000, 70_000]):
        _, _, id_r = build_split_data(TEST_DIR, COMBOS, offset)
        t0 = time.time()
        to_p, to_s, nv_p, nv_s, os_p, os_s = [], [], [], [], [], []
        for f, cn, kinds, gt, deg, _ in id_r:
            p0, s0 = calculate_metrics(gt, deg)
            # NaiveOracle & Oracle+Suppress
            po_seq = sorted(kinds, key=DEG_ORDER.index)
            pn, sn = calculate_metrics(gt, apply_seq(deg, po_seq, False))
            ps, ss = calculate_metrics(gt, apply_seq(deg, po_seq, True))
            nv_p.append(pn - p0); nv_s.append(sn - s0)
            os_p.append(ps - p0); os_s.append(ss - s0)
            # Brute force over all non-empty subsets & permutations of true kinds
            best_dp, best_ds = 0.0, 0.0
            for rlen in range(1, len(kinds) + 1):
                for sub in combinations(kinds, rlen):
                    for perm in permutations(sub):
                        pp, spp = calculate_metrics(gt, apply_seq(deg, perm, False))
                        if (pp - p0) > best_dp:
                            best_dp, best_ds = pp - p0, spp - s0
            to_p.append(best_dp); to_s.append(best_ds)
            real_rows.append([r_idx, f, cn, pn - p0, sn - s0, ps - p0, ss - s0, best_dp, best_ds])
        oracle_r_means.append({
            "real": r_idx,
            "naive_psnr": round(float(np.mean(nv_p)), 4),
            "naive_ssim": round(float(np.mean(nv_s)), 4),
            "oracle_sup_psnr": round(float(np.mean(os_p)), 4),
            "oracle_sup_ssim": round(float(np.mean(os_s)), 4),
            "true_oracle_psnr": round(float(np.mean(to_p)), 4),
            "true_oracle_ssim": round(float(np.mean(to_s)), 4),
        })
        print(f"  Real {r_idx}: Naive={np.mean(nv_p):+.4f}/{np.mean(nv_s):+.4f} | Oracle+Sup={np.mean(os_p):+.4f}/{np.mean(os_s):+.4f} | TRUE={np.mean(to_p):+.4f}/{np.mean(to_s):+.4f} ({time.time()-t0:.1f}s)")

    odf = pd.DataFrame(oracle_r_means)
    odf.to_csv(os.path.join(RESULTS_DIR, "extra_m1_true_oracle_3real.csv"), index=False)
    print("\n--- M1 3-Realization Summary (mean ± std across realizations) ---")
    print(odf.drop(columns=["real"]).agg(["mean", "std"]).round(4).to_string())

    # ---- M7: Formal TOST Equivalence Tests for the Clean Gate (all 3 seeds, N=120 source images) ----
    print("\n=== [M7] FORMAL TOST EQUIVALENCE TESTS FOR CLEAN GATE (N=120, alpha=0.05) ===")
    rdf = pd.DataFrame(real_rows, columns=["real", "image", "combo", "nv_p", "nv_s", "os_p", "os_s", "to_p", "to_s"])
    # Compare ML+Gate+Suppress vs ML+Suppress (isolating ONLY the clean gate!) on degraded images AND clean images
    clean_files = sorted(f for f in os.listdir(TEST_DIR) if f.lower().endswith((".png", ".jpg", ".jpeg")))
    clean_imgs = [center_crop_resize(cv2.imread(os.path.join(TEST_DIR, f)), SIZE) for f in clean_files]

    tost_rows = []
    # Also compute ML+Gate+Suppress vs TRUE Oracle across all 3 seeds (3-realization mean!)
    to_by_img = rdf.groupby("image")[["to_p", "to_s"]].mean()

    for seed in SEEDS:
        tau = tau_map.get(seed, 0.6)
        sm = load_resnet18(model_path("softmax_single", seed), 6, dev)
        mm = load_resnet18(model_path("bce_mixed", seed), 5, dev)

        # Clean images (120) — SSIM diff between gated and ungated (PSNR is inf for identical clean)
        clean_ssim_diffs = []
        clean_fp_gate = 0
        clean_fp_ml = 0
        _, sp_clean = infer_batch(sm, clean_imgs, dev, False, False)
        mp_clean, _ = infer_batch(mm, clean_imgs, dev, True, False)
        for gt, spf, mp in zip(clean_imgs, sp_clean, mp_clean):
            plan_m = sorted([c for c, v in zip(DEG_CLASSES, mp) if v >= tau], key=DEG_ORDER.index)
            gate_clean = (int(np.argmax(spf)) == SINGLE_CLASSES.index("clean"))
            plan_g = [] if gate_clean else plan_m
            if plan_m:
                clean_fp_ml += 1
            if plan_g:
                clean_fp_gate += 1
            _, sm_out = calculate_metrics(gt, apply_seq(gt, plan_m, True))
            _, sg_out = calculate_metrics(gt, apply_seq(gt, plan_g, True))
            clean_ssim_diffs.append(sg_out - sm_out)

        # Degraded ID images (all 3 realizations, averaged per source image N=120)
        deg_rows = []
        for r_idx, offset in enumerate([50_000, 60_000, 70_000]):
            _, _, id_r = build_split_data(TEST_DIR, COMBOS, offset)
            imgs_r = [x[4] for x in id_r]
            _, sp_r = infer_batch(sm, imgs_r, dev, False, False)
            mp_r, _ = infer_batch(mm, imgs_r, dev, True, False)
            for (f, cn, kinds, gt, deg, _), spf, mp in zip(id_r, sp_r, mp_r):
                p0, s0 = calculate_metrics(gt, deg)
                plan_m = sorted([c for c, v in zip(DEG_CLASSES, mp) if v >= tau], key=DEG_ORDER.index)
                gate_clean = (int(np.argmax(spf)) == SINGLE_CLASSES.index("clean"))
                plan_g = [] if gate_clean else plan_m
                if gate_clean and plan_m:
                    pm, smv = calculate_metrics(gt, apply_seq(deg, plan_m, True))
                    pg, sgv = p0, s0
                    deg_rows.append([f, pg - p0, sgv - s0, pm - p0, smv - s0, 1])
                else:
                    pm, smv = calculate_metrics(gt, apply_seq(deg, plan_m, True))
                    deg_rows.append([f, pm - p0, smv - s0, pm - p0, smv - s0, 0])

        ddf = pd.DataFrame(deg_rows, columns=["image", "g_p", "g_s", "m_p", "m_s", "gated"])
        d_img = ddf.groupby("image")[["g_p", "g_s", "m_p", "m_s"]].mean()
        n_gated_pairs = int(ddf["gated"].sum())

        t_dp = tost_paired((d_img["g_p"] - d_img["m_p"]).values, margin=0.10, alpha=0.05)
        t_ds = tost_paired((d_img["g_s"] - d_img["m_s"]).values, margin=0.005, alpha=0.05)
        t_cs = tost_paired(clean_ssim_diffs, margin=0.02, alpha=0.05)

        # ML+Gate+Suppress minus TRUE Oracle (3-realization mean, N=120)
        diff_to_p = (d_img["g_p"] - to_by_img["to_p"]).values
        diff_to_s = (d_img["g_s"] - to_by_img["to_s"]).values
        rng_b = np.random.default_rng(seed)
        bp = [np.mean(rng_b.choice(diff_to_p, len(diff_to_p), replace=True)) for _ in range(10000)]
        bs = [np.mean(rng_b.choice(diff_to_s, len(diff_to_s), replace=True)) for _ in range(10000)]

        tost_rows.append({
            "seed": seed, "tau": tau, "gated_of_2160": n_gated_pairs,
            "clean_fp_ml": clean_fp_ml, "clean_fp_gate": clean_fp_gate,
            "deg_dPSNR_mean": t_dp["mean"], "deg_dPSNR_ci90": t_dp["ci90"], "deg_p_tost_0.1dB": round(t_dp["p_tost"], 6), "deg_P_equiv": t_dp["equivalent"],
            "deg_dSSIM_mean": t_ds["mean"], "deg_dSSIM_ci90": t_ds["ci90"], "deg_p_tost_0.005": round(t_ds["p_tost"], 6), "deg_S_equiv": t_ds["equivalent"],
            "clean_dSSIM_mean": t_cs["mean"], "clean_dSSIM_ci90": t_cs["ci90"],
            "vs_TRUE_oracle_dP": round(float(np.mean(diff_to_p)), 4),
            "vs_TRUE_oracle_CI95": f"[{np.percentile(bp,2.5):+.4f}, {np.percentile(bp,97.5):+.4f}]",
            "vs_TRUE_oracle_dS": round(float(np.mean(diff_to_s)), 4),
        })

    tost_df = pd.DataFrame(tost_rows)
    tost_df.to_csv(os.path.join(RESULTS_DIR, "extra_m7_tost_gate.csv"), index=False)
    print(tost_df.to_string(index=False))


# ===================== PART 2: M5 (PromptIR 35.6M + Native 2K Timing) =====================
def load_promptir(dev):
    sys.path.insert(0, PROMPTIR_DIR)
    from model import PromptIR
    m = PromptIR(decoder=True)
    sd = torch.load(os.path.join(PROMPTIR_DIR, "promptir.ckpt"), map_location="cpu", weights_only=False)
    m.load_state_dict(sd, strict=True)
    return m.to(dev).eval()


def run_promptir_img(model, img_bgr, dev):
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    h, w = rgb.shape[:2]
    t = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(dev)
    pad_h = (8 - h % 8) % 8
    pad_w = (8 - w % 8) % 8
    if pad_h or pad_w:
        t = F.pad(t, (0, pad_w, 0, pad_h), mode="reflect")
    with torch.no_grad():
        out = model(t)
    out = out[:, :, :h, :w].clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
    return cv2.cvtColor((out * 255.0).round().astype(np.uint8), cv2.COLOR_RGB2BGR)


def run_m5_promptir(dev):
    print("\n=== [M5] PROMPTIR (35.6M) ZERO-SHOT ON UNIFIED TEST SET ===")
    pir = load_promptir(dev)

    # Warm-up
    dummy = np.zeros((224, 224, 3), dtype=np.uint8)
    for _ in range(5):
        _ = run_promptir_img(pir, dummy, dev)
    if dev.type == "cuda":
        torch.cuda.synchronize()

    # Single + clean (120 each) and Multi (720 pairs, realization 0)
    _, _, single_rows = build_split_data(TEST_DIR, VAL_COMBOS[:6], 50_000)
    _, _, multi_r0 = build_split_data(TEST_DIR, COMBOS, 50_000)

    s_res = []
    for i, (f, cn, kinds, gt, deg, _) in enumerate(single_rows):
        p0, s0 = calculate_metrics(gt, deg)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = run_promptir_img(pir, deg, dev)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
        p1, s1 = calculate_metrics(gt, out)
        s_res.append([f, cn, p1 - p0 if cn != "clean" else np.nan, s1 - s0, ms])
    sdf = pd.DataFrame(s_res, columns=["image", "combo", "psnr_gain", "ssim_gain", "time_ms"])
    sdf.to_csv(os.path.join(RESULTS_DIR, "extra_m5_promptir_single.csv"), index=False)
    print("\n--- PromptIR Single & Clean (120 images/class) ---")
    print(sdf.groupby("combo")[["psnr_gain", "ssim_gain", "time_ms"]].agg(["mean", "std"]).round(4).to_string())

    m_res = []
    t_start = time.time()
    for i, (f, cn, kinds, gt, deg, _) in enumerate(multi_r0):
        p0, s0 = calculate_metrics(gt, deg)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = run_promptir_img(pir, deg, dev)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
        p1, s1 = calculate_metrics(gt, out)
        m_res.append([f, cn, p1 - p0, s1 - s0, ms])
        if (i + 1) % 180 == 0:
            print(f"  PromptIR multi: {i+1}/720 ({time.time()-t_start:.1f}s)")
    mdf = pd.DataFrame(m_res, columns=["image", "combo", "psnr_gain", "ssim_gain", "time_ms"])
    mdf.to_csv(os.path.join(RESULTS_DIR, "extra_m5_promptir_multi.csv"), index=False)
    print("\n--- PromptIR Multi-Degradation Overall (720 pairs, Realization 0) ---")
    print(mdf[["psnr_gain", "ssim_gain", "time_ms"]].agg(["mean", "std"]).round(4).to_string())
    print("\n--- PromptIR Per-Combo ---")
    print(mdf.groupby("combo")[["psnr_gain", "ssim_gain", "time_ms"]].mean().round(4).to_string())

    # Native 2K (full DIV2K) + 512 + 224 timing comparison
    print("\n=== [M5] SCALING TIMING: 224x224 vs 512x512 vs NATIVE 2K (DIV2K) ===")
    sm = load_resnet18(model_path("softmax_single", 42), 6, dev)
    mm = load_resnet18(model_path("bce_mixed", 42), 5, dev)
    full_files = sorted(f for f in os.listdir(FULL_2K_DIR) if f.lower().endswith((".png", ".jpg", ".jpeg")))[:15]
    full_imgs = [cv2.imread(os.path.join(FULL_2K_DIR, f)) for f in full_files]
    print(f"Loaded {len(full_imgs)} native 2K images, sample shape: {full_imgs[0].shape}")

    t_rows = []
    for label, imgs in [
        ("224x224", [center_crop_resize(im, 224) for im in full_imgs]),
        ("512x512", [center_crop_resize(im, 512) for im in full_imgs]),
        (f"2K ({full_imgs[0].shape[1]}x{full_imgs[0].shape[0]})", full_imgs),
    ]:
        # Warm-up
        for _ in range(3):
            _ = infer_one(sm, imgs[0], dev, False, False)
            _ = infer_one(mm, imgs[0], dev, True, False)
        if dev.type == "cuda":
            torch.cuda.synchronize()

        for pname in ["ML+Rule (1xResNet+v2)", "ML+Gate+Suppress (2xResNet+v2)", "ML+Gate+SmartNLM (blur+noise)", "PromptIR (35.6M, fp32)"]:
            vals = []
            status = "ok"
            peak_mb = 0.0
            if pname.startswith("PromptIR"):
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                try:
                    # warm-up 1
                    _ = run_promptir_img(pir, imgs[0], dev)
                    if dev.type == "cuda":
                        torch.cuda.synchronize()
                    for im in imgs[:10]:
                        t0 = time.perf_counter()
                        _ = run_promptir_img(pir, im, dev)
                        if dev.type == "cuda":
                            torch.cuda.synchronize()
                        vals.append((time.perf_counter() - t0) * 1000.0)
                    if dev.type == "cuda":
                        peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
                except RuntimeError as e:
                    status = "OOM" if "memory" in str(e).lower() else f"ERR:{e}"
                    if dev.type == "cuda":
                        torch.cuda.empty_cache()
            else:
                for im in imgs:
                    if dev.type == "cuda":
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    if pname.startswith("ML+Rule"):
                        _ = infer_one(mm, im, dev, True, False)
                        _ = apply_seq(im, ["jpeg_compressed", "noisy", "low_light", "hazy"], True, False)
                    elif "SmartNLM" in pname:
                        _ = infer_one(sm, im, dev, False, False)
                        _ = infer_one(mm, im, dev, True, False)
                        _ = apply_seq(im, ["noisy", "blurry"], True, True)
                    else:
                        _ = infer_one(sm, im, dev, False, False)
                        _ = infer_one(mm, im, dev, True, False)
                        _ = apply_seq(im, ["jpeg_compressed", "noisy", "low_light", "hazy"], True, False)
                    if dev.type == "cuda":
                        torch.cuda.synchronize()
                    vals.append((time.perf_counter() - t0) * 1000.0)
            t_rows.append({
                "res": label, "pipeline": pname, "status": status,
                "mean_ms": round(float(np.mean(vals)), 2) if vals else np.nan,
                "std_ms": round(float(np.std(vals)), 2) if vals else np.nan,
                "peak_vram_mb": round(peak_mb, 1) if peak_mb > 0 else np.nan,
            })
            print(f"  {label:16s} | {pname:30s} | {status} | {np.mean(vals) if vals else float('nan'):.2f} ms | VRAM={peak_mb:.0f} MB")

    tdf = pd.DataFrame(t_rows)
    tdf.to_csv(os.path.join(RESULTS_DIR, "extra_m5_timing_2k.csv"), index=False)


# ===================== PART 3: M6 (Full Paired LOL eval15 + SIDD val + NIQE/MUSIQ) =====================
def _find_lol_eval15(root):
    # Locate eval15/low and eval15/high anywhere inside root
    for dirpath, dirnames, _ in os.walk(root):
        if os.path.basename(dirpath).lower() == "eval15":
            low = os.path.join(dirpath, "low")
            high = os.path.join(dirpath, "high")
            if os.path.isdir(low) and os.path.isdir(high):
                return low, high
    return None, None


def _load_sidd_val(root, max_patches=200):
    # Support either .mat files (official SIDD ValidationNoisyBlocksSrgb.mat + ValidationGtBlocksSrgb.mat)
    # or paired png folders (input/noisy and gt/clean)
    noisy_mat = glob.glob(os.path.join(root, "**", "*ValidationNoisyBlocksSrgb*.mat"), recursive=True)
    gt_mat = glob.glob(os.path.join(root, "**", "*ValidationGtBlocksSrgb*.mat"), recursive=True)
    if noisy_mat and gt_mat:
        n_arr = sio.loadmat(noisy_mat[0])["ValidationNoisyBlocksSrgb"]  # (40, 32, 256, 256, 3) RGB uint8
        g_arr = sio.loadmat(gt_mat[0])["ValidationGtBlocksSrgb"]
        n_flat = n_arr.reshape(-1, *n_arr.shape[2:])
        g_flat = g_arr.reshape(-1, *g_arr.shape[2:])
        step = max(1, len(n_flat) // max_patches) if max_patches else 1
        idxs = list(range(0, len(n_flat), step))[:max_patches]
        pairs = [(f"sidd_{i:04d}", cv2.cvtColor(n_flat[i], cv2.COLOR_RGB2BGR), cv2.cvtColor(g_flat[i], cv2.COLOR_RGB2BGR)) for i in idxs]
        return pairs, len(n_flat)
    # Prefer explicit validation/input + validation/groundtruth directories
    inp_dir = os.path.join(root, "validation", "input")
    gt_dir = os.path.join(root, "validation", "groundtruth")
    if os.path.isdir(inp_dir) and os.path.isdir(gt_dir):
        inp_files = {f: os.path.join(inp_dir, f) for f in os.listdir(inp_dir) if f.lower().endswith((".png", ".jpg"))}
        gt_files = {f: os.path.join(gt_dir, f) for f in os.listdir(gt_dir) if f.lower().endswith((".png", ".jpg"))}
        common = sorted(set(inp_files) & set(gt_files))
        step = max(1, len(common) // max_patches) if (max_patches and common) else 1
        idxs = common[::step][:max_patches] if max_patches else common
        return [(k, cv2.imread(inp_files[k]), cv2.imread(gt_files[k])) for k in idxs], len(common)
    # Fallback: search for png/jpg paired dirs
    all_imgs = glob.glob(os.path.join(root, "**", "*.png"), recursive=True) + glob.glob(os.path.join(root, "**", "*.jpg"), recursive=True)
    noisy_d = {}
    gt_d = {}
    for p in all_imgs:
        pl = p.lower()
        name = os.path.basename(p)
        if any(k in pl for k in ["noisy", "input", "lq"]):
            noisy_d[name] = p
        elif any(k in pl for k in ["gt", "clean", "target", "sharp", "high"]):
            gt_d[name] = p
    common = sorted(set(noisy_d) & set(gt_d))
    if not common:
        # try matching by folder structure
        noisy_fs = sorted(noisy_d.values())
        gt_fs = sorted(gt_d.values())
        if len(noisy_fs) and len(noisy_fs) == len(gt_fs):
            step = max(1, len(noisy_fs) // max_patches)
            idxs = list(range(0, len(noisy_fs), step))[:max_patches]
            return [(os.path.basename(noisy_fs[i]), cv2.imread(noisy_fs[i]), cv2.imread(gt_fs[i])) for i in idxs], len(noisy_fs)
    step = max(1, len(common) // max_patches) if common else 1
    idxs = common[::step][:max_patches]
    return [(k, cv2.imread(noisy_d[k]), cv2.imread(gt_d[k])) for k in idxs], len(common)


def run_m6_real(dev, max_sidd=200):
    import pyiqa
    print("\n=== [M6] PAIRED REAL-WORLD BENCHMARKS (LOL eval15, SIDD val) + NIQE/MUSIQ ===")
    sm = load_resnet18(model_path("softmax_single", 42), 6, dev)
    mm = load_resnet18(model_path("bce_mixed", 42), 5, dev)
    tau = 0.6
    pir = load_promptir(dev)

    print("Loading pyiqa NIQE and MUSIQ metrics...")
    niqe_fn = pyiqa.create_metric("niqe", device=dev)
    musiq_fn = pyiqa.create_metric("musiq", device=dev)

    def nr_scores(img_bgr):
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        t = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(dev)
        with torch.no_grad():
            nq = float(niqe_fn(t).item())
            mq = float(musiq_fn(t).item())
        return nq, mq

    def run_ours(img_bgr):
        _, spf = infer_one(sm, img_bgr, dev, False, False)
        mp, _ = infer_one(mm, img_bgr, dev, True, False)
        gate_clean = (int(np.argmax(spf)) == SINGLE_CLASSES.index("clean"))
        plan = [] if gate_clean else sorted([c for c, v in zip(DEG_CLASSES, mp) if v >= tau], key=DEG_ORDER.index)
        return apply_seq(img_bgr, plan, True, False), plan, gate_clean

    summary_rows = []

    # 1) LOL-v1 eval15 (all 15 paired real low-light images)
    lol_root = os.path.join(EXT_DIR, "lol")
    low_d, high_d = _find_lol_eval15(lol_root)
    if low_d:
        files = sorted(f for f in os.listdir(low_d) if f.lower().endswith((".png", ".jpg")))
        print(f"\n--- LOL-v1 eval15 ({len(files)} pairs) ---")
        rows = []
        for f in files:
            inp = cv2.imread(os.path.join(low_d, f))
            gt = cv2.imread(os.path.join(high_d, f))
            p0, s0 = calculate_metrics(gt, inp)
            out_ours, plan, gc = run_ours(inp)
            out_gam = enhance_gamma_025(inp)
            out_pir = run_promptir_img(pir, inp, dev)
            po, so = calculate_metrics(gt, out_ours)
            pg, sg = calculate_metrics(gt, out_gam)
            pp, sp = calculate_metrics(gt, out_pir)
            hit_ll = int("low_light" in plan)
            rows.append([f, hit_ll, int(gc), "+".join(plan) or "clean", p0, s0, po, so, pg, sg, pp, sp])
        ldf = pd.DataFrame(rows, columns=["image", "hit_low_light", "gated_clean", "plan", "in_psnr", "in_ssim", "ours_psnr", "ours_ssim", "gam025_psnr", "gam025_ssim", "promptir_psnr", "promptir_ssim"])
        ldf.to_csv(os.path.join(RESULTS_DIR, "extra_m6_lol_eval15.csv"), index=False)
        print(f"Detection hit (low_light): {ldf['hit_low_light'].sum()}/{len(ldf)} | Gated clean: {ldf['gated_clean'].sum()}/{len(ldf)}")
        print(ldf[["in_psnr", "in_ssim", "ours_psnr", "ours_ssim", "gam025_psnr", "gam025_ssim", "promptir_psnr", "promptir_ssim"]].mean().round(4).to_string())
        for m, pk, sk in [("Input", "in_psnr", "in_ssim"), ("Ours (ML+Gate+Sup)", "ours_psnr", "ours_ssim"), ("Gamma 0.25", "gam025_psnr", "gam025_ssim"), ("PromptIR (35.6M)", "promptir_psnr", "promptir_ssim")]:
            summary_rows.append({"dataset": f"LOL-eval15 (n={len(ldf)})", "method": m, "psnr": round(float(ldf[pk].mean()), 4), "ssim": round(float(ldf[sk].mean()), 4), "hit": f"{int(ldf['hit_low_light'].sum())}/{len(ldf)}" if "Ours" in m else "-"})
    else:
        print(f"[SKIP] LOL eval15 not found under {lol_root}")

    # 2) SIDD validation (paired real smartphone noise patches)
    sidd_root = os.path.join(EXT_DIR, "sidd")
    pairs, total_n = _load_sidd_val(sidd_root, max_patches=max_sidd)
    if pairs:
        print(f"\n--- SIDD Validation ({len(pairs)} sampled of {total_n} total patches) ---")
        rows = []
        for idx, (name, inp, gt) in enumerate(pairs):
            p0, s0 = calculate_metrics(gt, inp)
            out_ours, plan, gc = run_ours(inp)
            out_g5 = denoise_gauss5(inp)
            out_pir = run_promptir_img(pir, inp, dev)
            po, so = calculate_metrics(gt, out_ours)
            pg, sg = calculate_metrics(gt, out_g5)
            pp, sp = calculate_metrics(gt, out_pir)
            hit_n = int("noisy" in plan)
            rows.append([name, hit_n, int(gc), "+".join(plan) or "clean", p0, s0, po, so, pg, sg, pp, sp])
            if (idx + 1) % 200 == 0 or (idx + 1) == len(pairs):
                print(f"  SIDD: {idx+1}/{len(pairs)}")
        sdf = pd.DataFrame(rows, columns=["patch", "hit_noisy", "gated_clean", "plan", "in_psnr", "in_ssim", "ours_psnr", "ours_ssim", "gauss5_psnr", "gauss5_ssim", "promptir_psnr", "promptir_ssim"])
        sdf.to_csv(os.path.join(RESULTS_DIR, "extra_m6_sidd_val.csv"), index=False)
        print(f"Detection hit (noisy): {sdf['hit_noisy'].sum()}/{len(sdf)} | Gated clean: {sdf['gated_clean'].sum()}/{len(sdf)}")
        print(sdf[["in_psnr", "in_ssim", "ours_psnr", "ours_ssim", "gauss5_psnr", "gauss5_ssim", "promptir_psnr", "promptir_ssim"]].mean().round(4).to_string())
        for m, pk, sk in [("Input", "in_psnr", "in_ssim"), ("Ours (ML+Gate+Sup)", "ours_psnr", "ours_ssim"), ("Gauss5", "gauss5_psnr", "gauss5_ssim"), ("PromptIR (35.6M)", "promptir_psnr", "promptir_ssim")]:
            summary_rows.append({"dataset": f"SIDD-val (n={len(sdf)}/{total_n})", "method": m, "psnr": round(float(sdf[pk].mean()), 4), "ssim": round(float(sdf[sk].mean()), 4), "hit": f"{int(sdf['hit_noisy'].sum())}/{len(sdf)}" if "Ours" in m else "-"})
    else:
        print(f"[SKIP] SIDD val not found under {sidd_root}")

    # 3) No-reference NIQE (↓) and MUSIQ (↑) on all 16 real_images/ (especially RTTS haze & RealBlur)
    print(f"\n--- NR-IQA (NIQE ↓, MUSIQ ↑) on {REAL_DIR} ---")
    nr_rows = []
    for fname in sorted(f for f in os.listdir(REAL_DIR) if f.lower().endswith((".png", ".jpg", ".jpeg"))):
        ds = fname.split("_")[0]
        img = cv2.imread(os.path.join(REAL_DIR, fname))
        # Resize max side 1024 for fast consistent MUSIQ/NIQE + PromptIR VRAM safety
        h, w = img.shape[:2]
        if max(h, w) > 800:
            scale = 800.0 / max(h, w)
            img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        out_ours, plan, gc = run_ours(img)
        try:
            out_pir = run_promptir_img(pir, img, dev)
        except RuntimeError:
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            out_pir = None

        nq_in, mq_in = nr_scores(img)
        nq_o, mq_o = nr_scores(out_ours)
        nq_p, mq_p = nr_scores(out_pir) if out_pir is not None else (np.nan, np.nan)
        nr_rows.append({
            "file": fname, "dataset": ds, "plan": "+".join(plan) or "clean", "gated_clean": int(gc),
            "in_niqe": round(nq_in, 4), "ours_niqe": round(nq_o, 4), "promptir_niqe": round(nq_p, 4) if not np.isnan(nq_p) else np.nan,
            "in_musiq": round(mq_in, 2), "ours_musiq": round(mq_o, 2), "promptir_musiq": round(mq_p, 2) if not np.isnan(mq_p) else np.nan,
        })
    nrdf = pd.DataFrame(nr_rows)
    nrdf.to_csv(os.path.join(RESULTS_DIR, "extra_m6_real_nriqa.csv"), index=False)
    print(nrdf.groupby("dataset")[["in_niqe", "ours_niqe", "promptir_niqe", "in_musiq", "ours_musiq", "promptir_musiq"]].mean().round(3).to_string())

    if summary_rows:
        pd.DataFrame(summary_rows).to_csv(os.path.join(RESULTS_DIR, "extra_m6_paired_summary.csv"), index=False)
    print("\nALL EXTRA BENCHMARK OUTPUTS SAVED TO:", RESULTS_DIR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["m3_m7_m1", "m5", "m6", "all"], default="all")
    ap.add_argument("--max-sidd", type=int, default=0, help="0 = all 1280 SIDD val patches")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {dev} | Part: {args.part}")
    if args.part in ("m3_m7_m1", "all"):
        run_m3_m7_m1(dev)
    if args.part in ("m5", "all"):
        run_m5_promptir(dev)
    if args.part in ("m6", "all"):
        run_m6_real(dev, max_sidd=args.max_sidd)


if __name__ == "__main__":
    main()
