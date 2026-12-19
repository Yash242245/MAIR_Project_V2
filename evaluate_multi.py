# evaluate_multi.py - Full fair evaluation, ablations, planning metrics, runtime & stats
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

from tools import calculate_metrics
from degradations import degrade, center_crop_resize
from agent import (
    schedule,
    apply_degradation_plan,
    run_agent_iterative,
    order_degradations,
)

warnings.filterwarnings("ignore")

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_TEST_DIR = os.path.join(PROJECT_DIR, "dataset_split", "test", "clean")
MODEL_DIR = os.path.join(PROJECT_DIR, "models")
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

SINGLE_CLASSES = ["blurry", "clean", "hazy", "jpeg_compressed", "low_light", "noisy"]
DEG_CLASSES = ["blurry", "hazy", "jpeg_compressed", "low_light", "noisy"]

SINGLE_CASES = {
    "clean": [],
    "blurry": ["blurry"],
    "hazy": ["hazy"],
    "jpeg_compressed": ["jpeg_compressed"],
    "low_light": ["low_light"],
    "noisy": ["noisy"],
}

MULTI_COMBOS = {
    "blurry+noisy": ["blurry", "noisy"],
    "hazy+jpeg_compressed": ["hazy", "jpeg_compressed"],
    "low_light+noisy": ["low_light", "noisy"],
    "low_light+noisy+jpeg_compressed": ["low_light", "noisy", "jpeg_compressed"],
    "low_light+hazy": ["low_light", "hazy"],
    "blurry+jpeg_compressed": ["blurry", "jpeg_compressed"],
}

TF = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def load_resnet18(ckpt_path: str, num_classes: int, device):
    model = models.resnet18(weights=None)
    model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.fc.in_features, num_classes))
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    return model.to(device).eval()


def predict_probs(model, img_bgr, classes, device, multilabel=False):
    x = TF(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)).unsqueeze(0).to(device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        logits = model(x)
        probs = torch.sigmoid(logits)[0] if multilabel else torch.softmax(logits, dim=1)[0]
    if device.type == "cuda":
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0
    arr = probs.cpu().numpy()
    return {c: float(v) for c, v in zip(classes, arr)}, ms


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj.tolist()


def set_metrics(true_list, pred_list):
    """Sample-level precision, recall, F1, exact match over 5 degradation labels."""
    y_true = np.zeros((len(true_list), len(DEG_CLASSES)), dtype=int)
    y_pred = np.zeros((len(pred_list), len(DEG_CLASSES)), dtype=int)
    for i, (t, p) in enumerate(zip(true_list, pred_list)):
        for c in t:
            if c in DEG_CLASSES:
                y_true[i, DEG_CLASSES.index(c)] = 1
        for c in p:
            if c in DEG_CLASSES:
                y_pred[i, DEG_CLASSES.index(c)] = 1

    exact = float((y_true == y_pred).all(axis=1).mean())
    tp = int((y_true & y_pred).sum())
    fp = int(((1 - y_true) & y_pred).sum())
    fn = int((y_true & (1 - y_pred)).sum())
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

    # Macro F1 across the 5 degradation labels
    f1s = []
    for k in range(len(DEG_CLASSES)):
        tk = int((y_true[:, k] & y_pred[:, k]).sum())
        fk_p = int(((1 - y_true[:, k]) & y_pred[:, k]).sum())
        fk_n = int((y_true[:, k] & (1 - y_pred[:, k])).sum())
        pk = tk / (tk + fk_p) if (tk + fk_p) > 0 else 0.0
        rk = tk / (tk + fk_n) if (tk + fk_n) > 0 else 0.0
        f1s.append(2 * pk * rk / (pk + rk) if (pk + rk) > 0 else 0.0)
    return {
        "micro_precision": round(prec, 4),
        "micro_recall": round(rec, 4),
        "micro_f1": round(f1, 4),
        "macro_f1": round(float(np.mean(f1s)), 4),
        "exact_match": round(exact, 4),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-dir", default=DEFAULT_TEST_DIR)
    parser.add_argument("--n", type=int, default=120, help="Number of clean test images (max 120).")
    parser.add_argument("--seed", type=int, default=42, help="Model checkpoint seed (42/43/44).")
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--tau-single", type=float, default=0.2)
    parser.add_argument("--tau-ml", type=float, default=0.5)
    parser.add_argument("--skip-v1", action="store_true", help="Skip slow v1 NLM h=30 baseline.")
    parser.add_argument("--with-llm", action="store_true", help="Also run LLM planner on multi-deg using multi-label probs.")
    args = parser.parse_args()

    if not os.path.isdir(args.test_dir):
        raise SystemExit(f"Folder not found: {args.test_dir}")

    s_name = "degradation_classifier.pth" if args.seed == 42 else f"degradation_classifier_seed{args.seed}.pth"
    m_name = (
        "degradation_classifier_multilabel.pth"
        if args.seed == 42
        else f"degradation_classifier_multilabel_seed{args.seed}.pth"
    )
    single_ckpt = os.path.join(MODEL_DIR, s_name)
    ml_ckpt = os.path.join(MODEL_DIR, m_name)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Seed: {args.seed} | N_IMAGES: {args.n}")
    single_model = load_resnet18(single_ckpt, len(SINGLE_CLASSES), device)
    ml_model = load_resnet18(ml_ckpt, len(DEG_CLASSES), device)

    def ml_classify_only(img):
        p, _ = predict_probs(ml_model, img, DEG_CLASSES, device, multilabel=True)
        return p

    if args.with_llm:
        from llm_scheduler import llm_plan_detailed

    files = sorted(
        f for f in os.listdir(args.test_dir)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    )[:args.n]
    print(f"Evaluating on {len(files)} clean test source images...")

    all_cases = []
    for name, kinds in SINGLE_CASES.items():
        all_cases.append(("single" if kinds else "clean", name, kinds))
    for name, kinds in MULTI_COMBOS.items():
        all_cases.append(("multi", name, kinds))

    rows = []
    tau_cache = []  # for instant τ sweep on multi-label probabilities
    llm_rows = []

    t_start = time.time()
    for i, fname in enumerate(files):
        gt = center_crop_resize(cv2.imread(os.path.join(args.test_dir, fname)), args.size)
        for ci, (group, combo, kinds) in enumerate(all_cases):
            rng_deg = np.random.default_rng(5000 + i * 100 + ci)
            deg = gt.copy()
            for k in kinds:
                deg = degrade(deg, k, rng_deg)

            p0, s0 = calculate_metrics(gt, deg)
            s_probs, s_inf_ms = predict_probs(single_model, deg, SINGLE_CLASSES, device, multilabel=False)
            m_probs, m_inf_ms = predict_probs(ml_model, deg, DEG_CLASSES, device, multilabel=True)

            tau_cache.append((group, combo, kinds, m_probs))

            # Build fair plans (all use_retry=False)
            top = max(s_probs, key=s_probs.get)
            plan_s_arg = [] if top == "clean" else [top]
            plan_s_rule = schedule(s_probs, threshold=args.tau_single, order_mode="fixed")
            plan_ml_fixed = schedule(m_probs, threshold=args.tau_ml, order_mode="fixed")
            plan_oracle = order_degradations(kinds, order_mode="fixed")

            runs = [
                ("single_argmax", "v2", plan_s_arg, s_inf_ms, "single"),
                ("single_rule_v2", "v2", plan_s_rule, s_inf_ms, "rule"),
                ("ml_rule_v2", "v2", plan_ml_fixed, m_inf_ms, "rule"),
                ("oracle_v2", "v2", plan_oracle, 0.0, "oracle"),
            ]
            if not args.skip_v1:
                runs.append(("single_rule_v1", "v1", plan_s_rule, s_inf_ms, "rule"))
                runs.append(("oracle_v1", "v1", plan_oracle, 0.0, "oracle"))

            if group == "multi":
                plan_ml_rev = schedule(m_probs, threshold=args.tau_ml, order_mode="reverse")
                plan_ml_prob = schedule(m_probs, threshold=args.tau_ml, order_mode="prob_desc")
                plan_ml_rand = schedule(
                    m_probs, threshold=args.tau_ml, order_mode="random",
                    rng=np.random.default_rng(9000 + i * 100 + ci),
                )
                runs.extend([
                    ("ml_reverse_v2", "v2", plan_ml_rev, m_inf_ms, "rule"),
                    ("ml_prob_desc_v2", "v2", plan_ml_prob, m_inf_ms, "rule"),
                    ("ml_random_v2", "v2", plan_ml_rand, m_inf_ms, "rule"),
                ])

            for method, profile, plan, inf_ms, src in runs:
                t0 = time.perf_counter()
                rest, _ = apply_degradation_plan(deg, plan, use_retry=False, profile=profile)
                tool_ms = (time.perf_counter() - t0) * 1000.0
                p1, s1 = calculate_metrics(gt, rest)
                rows.append([
                    fname, group, combo, "+".join(kinds), method, profile,
                    "+".join(plan), len(plan), src, p0, s0, p1, s1, inf_ms, tool_ms,
                ])

            # Iterative re-classification (multi-label)
            t0 = time.perf_counter()
            rest_it, plan_it, _ = run_agent_iterative(
                deg, ml_classify_only, threshold=args.tau_ml,
                max_steps=5, order_mode="fixed", use_retry=False, profile="v2",
            )
            iter_ms = (time.perf_counter() - t0) * 1000.0
            p1, s1 = calculate_metrics(gt, rest_it)
            rows.append([
                fname, group, combo, "+".join(kinds), "ml_iter_v2", "v2",
                "+".join(plan_it), len(plan_it), "iterative", p0, s0, p1, s1, 0.0, iter_ms,
            ])

            # Optional LLM planner on multi-degradation inputs using multi-label probs
            if args.with_llm and group == "multi":
                res = llm_plan_detailed(m_probs, threshold=args.tau_ml)
                t0 = time.perf_counter()
                rest_l, _ = apply_degradation_plan(deg, res["plan"], use_retry=False, profile="v2")
                tool_ms = (time.perf_counter() - t0) * 1000.0
                p1, s1 = calculate_metrics(gt, rest_l)
                rows.append([
                    fname, group, combo, "+".join(kinds), "ml_llm_v2", "v2",
                    "+".join(res["plan"]), len(res["plan"]), res["source"],
                    p0, s0, p1, s1, m_inf_ms + res["latency_ms"], tool_ms,
                ])
                llm_rows.append([
                    fname, combo, "+".join(plan_ml_fixed), "+".join(res["plan"]),
                    res["source"], res["model"], res["latency_ms"],
                    res["prompt_tokens"], res["completion_tokens"], res["reason"],
                ])

        if (i + 1) % 20 == 0 or (i + 1) == len(files):
            print(f"Processed {i + 1}/{len(files)} images ({time.time() - t_start:.1f}s)")

    df = pd.DataFrame(rows, columns=[
        "image", "group", "combo", "true_set", "method", "profile",
        "plan", "n_tools", "source", "psnr_before", "ssim_before",
        "psnr_after", "ssim_after", "infer_ms", "tool_ms",
    ])
    df["total_ms"] = df["infer_ms"] + df["tool_ms"]
    df_num = df.replace([np.inf, -np.inf], np.nan)
    df_num["psnr_gain"] = df_num["psnr_after"] - df_num["psnr_before"]
    df_num["ssim_gain"] = df_num["ssim_after"] - df_num["ssim_before"]

    suffix = f"seed{args.seed}"
    raw_csv = os.path.join(RESULTS_DIR, f"eval_full_{suffix}.csv")
    df_num.to_csv(raw_csv, index=False)

    # ---------- 1. Single-degradation & Clean summary ----------
    print("\n=== SINGLE-DEGRADATION & CLEAN SUMMARY ===")
    single_df = df_num[df_num["group"].isin(["single", "clean"])]
    s_sum = single_df.groupby(["method", "combo"])[
        ["psnr_before", "psnr_after", "psnr_gain", "ssim_before", "ssim_after", "ssim_gain", "total_ms"]
    ].agg(["mean", "std"]).round(4)
    s_sum.to_csv(os.path.join(RESULTS_DIR, f"eval_single_summary_{suffix}.csv"))
    print(single_df.groupby(["method", "combo"])[
        ["psnr_gain", "ssim_gain", "total_ms"]
    ].mean().round(4).to_string())

    # Clean false-positive report
    print("\n=== CLEAN CONTROL FALSE POSITIVES ===")
    clean_df = df_num[(df_num["group"] == "clean") & (~df_num["method"].str.startswith("oracle"))]
    for m, grp in clean_df.groupby("method"):
        fp_mask = grp["n_tools"] > 0
        n_fp = int(fp_mask.sum())
        fpr = n_fp / len(grp)
        fp_psnr = grp.loc[fp_mask, "psnr_after"].mean() if n_fp > 0 else np.nan
        mean_ssim = grp["ssim_after"].mean()
        print(f"  {m:16s} | FP: {n_fp:3d}/{len(grp)} ({fpr*100:5.2f}%) | Mean SSIM: {mean_ssim:.4f} | FP PSNR_after: {fp_psnr:.2f} dB")

    # ---------- 2. Multi-degradation overall & per-combo summary ----------
    multi_df = df_num[df_num["group"] == "multi"]
    print("\n=== MULTI-DEGRADATION OVERALL (mean ± std, runtime) ===")
    m_overall = multi_df.groupby("method")[
        ["psnr_gain", "ssim_gain", "n_tools", "infer_ms", "tool_ms", "total_ms"]
    ].agg(["mean", "std"]).round(4)
    m_overall.to_csv(os.path.join(RESULTS_DIR, f"eval_multi_overall_{suffix}.csv"))
    print(m_overall.to_string())

    print("\n=== MULTI-DEGRADATION PER-COMBO (mean ΔPSNR / ΔSSIM) ===")
    m_combo = multi_df.groupby(["combo", "method"])[
        ["psnr_before", "psnr_after", "psnr_gain", "ssim_before", "ssim_after", "ssim_gain"]
    ].agg(["mean", "std"]).round(4)
    m_combo.to_csv(os.path.join(RESULTS_DIR, f"eval_multi_combo_{suffix}.csv"))
    print(multi_df.groupby(["combo", "method"])[["psnr_gain", "ssim_gain"]].mean().round(4).to_string())

    # ---------- 3. Tool-count breakdown on multi-degradation ----------
    print("\n=== TOOL COUNT DISTRIBUTION ON MULTI-DEGRADATION ===")
    print(pd.crosstab(multi_df["method"], multi_df["n_tools"]).to_string())

    # ---------- 4. Planning quality metrics (all 12 cases) ----------
    print("\n=== PLANNING METRICS (all clean + single + multi cases) ===")
    plan_rows = []
    for m, grp in df_num.groupby("method"):
        if m.startswith("oracle"):
            continue
        t_list = [s.split("+") if s else [] for s in grp["true_set"].fillna("")]
        p_list = [s.split("+") if s else [] for s in grp["plan"].fillna("")]
        sm = set_metrics(t_list, p_list)
        multi_g = grp[grp["group"] == "multi"]
        mt = [s.split("+") if s else [] for s in multi_g["true_set"].fillna("")]
        mp = [s.split("+") if s else [] for s in multi_g["plan"].fillna("")]
        mm = set_metrics(mt, mp)
        plan_rows.append({
            "method": m,
            "all_micro_f1": sm["micro_f1"],
            "all_macro_f1": sm["macro_f1"],
            "all_exact": sm["exact_match"],
            "multi_prec": mm["micro_precision"],
            "multi_rec": mm["micro_recall"],
            "multi_micro_f1": mm["micro_f1"],
            "multi_exact": mm["exact_match"],
        })
    plan_df = pd.DataFrame(plan_rows)
    plan_df.to_csv(os.path.join(RESULTS_DIR, f"eval_planning_metrics_{suffix}.csv"), index=False)
    print(plan_df.to_string(index=False))

    # ---------- 5. Paired Wilcoxon tests vs ml_rule_v2 on multi-degradation ----------
    print("\n=== PAIRED WILCOXON TESTS (vs ml_rule_v2 on multi-degradation ΔPSNR & ΔSSIM) ===")
    try:
        from scipy.stats import wilcoxon

        pivot_p = multi_df.pivot(index=["image", "combo"], columns="method", values="psnr_gain")
        pivot_s = multi_df.pivot(index=["image", "combo"], columns="method", values="ssim_gain")
        comps = [c for c in pivot_p.columns if c != "ml_rule_v2"]
        raw_pp, raw_ps, stat_rows = [], [], []
        for c in comps:
            dp = (pivot_p["ml_rule_v2"] - pivot_p[c]).dropna().values
            ds = (pivot_s["ml_rule_v2"] - pivot_s[c]).dropna().values
            pp = 1.0 if np.allclose(dp, 0) else float(wilcoxon(dp).pvalue)
            ps = 1.0 if np.allclose(ds, 0) else float(wilcoxon(ds).pvalue)
            raw_pp.append(pp)
            raw_ps.append(ps)
            stat_rows.append({
                "compared_to": c,
                "n_pairs": len(dp),
                "mean_diff_psnr_db": round(float(dp.mean()), 4),
                "p_psnr_raw": pp,
                "mean_diff_ssim": round(float(ds.mean()), 4),
                "p_ssim_raw": ps,
            })
        adj_pp = holm_bonferroni(raw_pp)
        adj_ps = holm_bonferroni(raw_ps)
        for r, ap, as_ in zip(stat_rows, adj_pp, adj_ps):
            r["p_psnr_holm"] = round(ap, 6)
            r["p_ssim_holm"] = round(as_, 6)
            r["p_psnr_raw"] = round(r["p_psnr_raw"], 6)
            r["p_ssim_raw"] = round(r["p_ssim_raw"], 6)
        stat_df = pd.DataFrame(stat_rows)
        stat_df.to_csv(os.path.join(RESULTS_DIR, f"eval_stats_{suffix}.csv"), index=False)
        print(stat_df.to_string(index=False))
    except ImportError:
        print("scipy not installed (optional: pip install scipy). Skipping Wilcoxon tests.")

    # ---------- 6. Fast τ sensitivity sweep (reuses cached probabilities) ----------
    tau_rows = []
    for tau in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
        t_all, p_all = [], []
        t_mul, p_mul = [], []
        clean_fp = clean_n = 0
        for group, combo, kinds, m_probs in tau_cache:
            pred = [c for c, v in m_probs.items() if v >= tau]
            t_all.append(kinds)
            p_all.append(pred)
            if group == "multi":
                t_mul.append(kinds)
                p_mul.append(pred)
            elif group == "clean":
                clean_n += 1
                if pred:
                    clean_fp += 1
        sm = set_metrics(t_all, p_all)
        mm = set_metrics(t_mul, p_mul)
        tau_rows.append({
            "tau": tau,
            "all_macro_f1": sm["macro_f1"],
            "all_exact": sm["exact_match"],
            "multi_prec": mm["micro_precision"],
            "multi_rec": mm["micro_recall"],
            "multi_f1": mm["micro_f1"],
            "multi_exact": mm["exact_match"],
            "clean_fpr": round(clean_fp / clean_n, 4) if clean_n else 0.0,
        })
    tau_df = pd.DataFrame(tau_rows)
    tau_df.to_csv(os.path.join(RESULTS_DIR, f"tau_sweep_{suffix}.csv"), index=False)
    print("\n=== MULTI-LABEL THRESHOLD (τ) SWEEP ===")
    print(tau_df.to_string(index=False))

    # ---------- 7. Optional LLM scheduling log ----------
    if llm_rows:
        ldf = pd.DataFrame(llm_rows, columns=[
            "image", "combo", "rule_plan", "llm_plan", "source",
            "model", "latency_ms", "prompt_tokens", "completion_tokens", "reason",
        ])
        ldf.to_csv(os.path.join(RESULTS_DIR, f"llm_multi_log_{suffix}.csv"), index=False)
        ok = ldf[ldf["source"] == "llm"]
        agree = float((ok["rule_plan"] == ok["llm_plan"]).mean()) if len(ok) else 0.0
        order_diff = float(
            (ok.apply(lambda r: sorted(r["rule_plan"].split("+")) == sorted(r["llm_plan"].split("+"))
                      and r["rule_plan"] != r["llm_plan"], axis=1)).mean()
        ) if len(ok) else 0.0
        print(f"\n=== LLM SCHEDULER SUMMARY (multi-degradation) ===")
        print(f"LLM succeeded: {len(ok)}/{len(ldf)} | Exact match with rule: {agree:.4f} | Same set, different order: {order_diff:.4f}")
        if len(ok):
            print(f"Mean latency: {ok['latency_ms'].mean():.1f} ms | Mean tokens: {(ok['prompt_tokens']+ok['completion_tokens']).mean():.1f}")

    print(f"\nAll CSVs saved to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()