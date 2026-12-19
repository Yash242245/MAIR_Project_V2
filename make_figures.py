import os
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")
OUT_DIR = os.path.join(PROJECT_DIR, "paper", "figures")
ALT_DIR = os.path.join(PROJECT_DIR, "figures")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(ALT_DIR, exist_ok=True)

SHORT_LABELS = {
    "single_rule_v1": "Single\n(v1)",
    "single_argmax": "Argmax\n(v2)",
    "single_rule_v2": "Single+τ\n(v2)",
    "ml_iter_v2": "ML+Iter\n(v2)",
    "ml_rule_v2": "ML+Rule\n(ours)",
    "ml_reverse_v2": "ML+Rev",
    "oracle_v2": "Oracle\n(v2)",
}

LEGEND_LABELS = {
    "single_rule_v1": "Single+Rule (v1)",
    "single_argmax": "Argmax (v2)",
    "single_rule_v2": "Single+Rule (v2)",
    "ml_iter_v2": "ML+Iterative (v2)",
    "ml_rule_v2": "ML+Rule (ours)",
    "ml_reverse_v2": "ML+Reverse (v2)",
    "oracle_v2": "Oracle (v2)",
}

METHOD_COLORS = {
    "single_rule_v1": "#9aa5b1",
    "single_argmax": "#7b9ec2",
    "single_rule_v2": "#4f81bd",
    "ml_iter_v2": "#d97757",
    "ml_rule_v2": "#1f5aa6",
    "ml_reverse_v2": "#8b6fb0",
    "oracle_v2": "#2e8b57",
}

COMBO_LABELS = {
    "blurry+jpeg_compressed": "Blur+JPEG",
    "blurry+noisy": "Blur+Noise",
    "hazy+jpeg_compressed": "Haze+JPEG",
    "low_light+hazy": "Low+Haze",
    "low_light+noisy": "Low+Noise",
    "low_light+noisy+jpeg_compressed": "Low+Noise\n+JPEG",
}

SINGLE_ORDER = ["noisy", "hazy", "low_light", "blurry", "jpeg_compressed"]
SINGLE_LABELS = ["Noisy", "Hazy", "Low-light", "Blurry", "JPEG"]


def save_both(fig, filename):
    fig.savefig(os.path.join(OUT_DIR, filename), dpi=220, bbox_inches="tight")
    fig.savefig(os.path.join(ALT_DIR, filename), dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", os.path.join(OUT_DIR, filename))


def _ci95(series):
    vals = series.dropna().values
    if len(vals) <= 1:
        return 0.0
    return 1.96 * float(np.std(vals, ddof=1)) / np.sqrt(len(vals))


def make_architecture():
    fig, ax = plt.subplots(figsize=(8.6, 2.7), dpi=220)
    ax.set_xlim(0, 108)
    ax.set_ylim(0, 32)
    ax.axis("off")

    boxes = [
        (1, 11, 13, 13, "Degraded\ninput\n(224x224)", "#f1f5f9", "#475569"),
        (18, 11, 17, 13, "Perception\nResNet-18 (BCE)\n5-logit sigmoid", "#e8eef6", "#1f5aa6"),
        (39, 11, 17, 13, "Scheduler\nThreshold (τ)\n+ fixed order", "#e8eef6", "#1f5aa6"),
        (60, 11, 18, 13, "Experts (v2)\nBilateral, Gauss5,\nUnsharp, Gamma,\nDCP dehazing", "#e6f4ea", "#2e8b57"),
        (82, 11, 13, 13, "Sequential\nexecutor", "#fef3c7", "#b45309"),
        (98, 11, 9, 13, "Restored\noutput", "#f1f5f9", "#475569"),
    ]
    for x, y, w, h, text, fc, ec in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35", fc=fc, ec=ec, lw=1.2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=6.8)

    ax.add_patch(FancyBboxPatch((39, 1.5), 17, 6.0, boxstyle="round,pad=0.3",
                                fc="#f3e8ff", ec="#7e22ce", lw=1.0, ls="--"))
    ax.text(47.5, 4.5, "Optional LLM planner\n(Groq API + fallback)", ha="center", va="center", fontsize=5.8)

    for x0, x1 in [(14.4, 17.6), (35.4, 38.6), (56.4, 59.6), (78.4, 81.6), (95.4, 97.6)]:
        ax.add_patch(FancyArrowPatch((x0, 17.5), (x1, 17.5), arrowstyle="->",
                                     mutation_scale=10, color="#333333", lw=1.1))

    ax.add_patch(FancyArrowPatch((45.5, 10.6), (45.5, 7.9), arrowstyle="->",
                                 mutation_scale=8, color="#7e22ce", lw=0.9, ls="--"))
    ax.add_patch(FancyArrowPatch((49.5, 7.9), (49.5, 10.6), arrowstyle="->",
                                 mutation_scale=8, color="#7e22ce", lw=0.9, ls="--"))

    ax.text(37.0, 26.2, "probabilities", ha="center", va="bottom", fontsize=6.0, color="#334155")
    ax.text(58.0, 26.2, "ordered plan", ha="center", va="bottom", fontsize=6.0, color="#334155")
    ax.text(88.5, 26.2, "step-by-step", ha="center", va="bottom", fontsize=6.0, color="#334155")
    ax.plot([37.0, 37.0], [18.3, 25.8], color="#94a3b8", lw=0.6)
    ax.plot([58.0, 58.0], [18.3, 25.8], color="#94a3b8", lw=0.6)
    ax.plot([88.5, 88.5], [24.4, 25.8], color="#94a3b8", lw=0.6)

    plt.tight_layout()
    save_both(fig, "architecture.png")


def make_single_deg_gain(df):
    s_df = df[df["group"] == "single"]
    desired = [m for m in ["single_rule_v1", "ml_rule_v2", "oracle_v2"] if m in s_df["method"].unique()]

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6), dpi=220)
    x = np.arange(len(SINGLE_ORDER))
    width = 0.25 if len(desired) == 3 else 0.34

    for j, m in enumerate(desired):
        sub = s_df[s_df["method"] == m]
        p_means = [sub[sub["combo"] == c]["psnr_gain"].mean() for c in SINGLE_ORDER]
        p_cis = [_ci95(sub[sub["combo"] == c]["psnr_gain"]) for c in SINGLE_ORDER]
        s_means = [sub[sub["combo"] == c]["ssim_gain"].mean() for c in SINGLE_ORDER]
        s_cis = [_ci95(sub[sub["combo"] == c]["ssim_gain"]) for c in SINGLE_ORDER]
        offset = (j - (len(desired) - 1) / 2) * width

        b1 = axes[0].bar(x + offset, p_means, width, yerr=p_cis, capsize=2.5,
                         label=LEGEND_LABELS.get(m, m), color=METHOD_COLORS.get(m, "#3b6ea5"),
                         error_kw={"lw": 0.8})
        axes[1].bar(x + offset, s_means, width, yerr=s_cis, capsize=2.5,
                    label=LEGEND_LABELS.get(m, m), color=METHOD_COLORS.get(m, "#3b6ea5"),
                    error_kw={"lw": 0.8})

        if m == "ml_rule_v2":
            for bar, val, ci in zip(b1, p_means, p_cis):
                y_pos = val + ci + 0.35 if val >= 0 else val - ci - 0.9
                axes[0].text(bar.get_x() + bar.get_width() / 2, y_pos,
                             f"{val:.1f}", ha="center", va="bottom", fontsize=6.2, color="#1f5aa6")

    axes[0].axhline(0, color="#333333", lw=0.7)
    axes[1].axhline(0, color="#333333", lw=0.7)
    axes[0].set_ylim(-2.2, 17.0)
    axes[1].set_ylim(-0.04, 0.56)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(SINGLE_LABELS, fontsize=8)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(SINGLE_LABELS, fontsize=8)
    axes[0].set_ylabel("Mean ΔPSNR (dB) ± 95% CI", fontsize=8)
    axes[1].set_ylabel("Mean ΔSSIM ± 95% CI", fontsize=8)
    axes[0].set_title("(a) Single-degradation PSNR gain", fontsize=9)
    axes[1].set_title("(b) Single-degradation SSIM gain", fontsize=9)
    axes[0].grid(axis="y", alpha=0.25)
    axes[1].grid(axis="y", alpha=0.25)

    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.04),
               ncol=len(desired), fontsize=7.5, frameon=False)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    save_both(fig, "single_deg_gain.png")


def make_multi_method_comparison(df, plan_df):
    m_df = df[df["group"] == "multi"]
    desired = [m for m in ["single_rule_v1", "single_argmax", "single_rule_v2",
                           "ml_iter_v2", "ml_rule_v2", "oracle_v2"]
               if m in m_df["method"].unique()]

    p_means = [m_df[m_df["method"] == m]["psnr_gain"].mean() for m in desired]
    p_cis = [_ci95(m_df[m_df["method"] == m]["psnr_gain"]) for m in desired]
    s_means = [m_df[m_df["method"] == m]["ssim_gain"].mean() for m in desired]
    s_cis = [_ci95(m_df[m_df["method"] == m]["ssim_gain"]) for m in desired]
    t_means = [m_df[m_df["method"] == m]["total_ms"].mean() for m in desired]

    exact_map = dict(zip(plan_df["method"], plan_df["multi_exact"] * 100.0))
    exacts = [100.0 if m.startswith("oracle") else exact_map.get(m, 0.0) for m in desired]
    labels = [SHORT_LABELS.get(m, m) for m in desired]
    colors = [METHOD_COLORS.get(m, "#3b6ea5") for m in desired]
    x = np.arange(len(desired))

    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.5), dpi=220)

    b0 = axes[0].bar(x, p_means, color=colors, yerr=p_cis, capsize=2.5, error_kw={"lw": 0.8})
    for bar, val, ci in zip(b0, p_means, p_cis):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + ci + 0.08,
                     f"{val:.2f}", ha="center", va="bottom", fontsize=6.5)
    axes[0].set_ylim(0, max(v + c for v, c in zip(p_means, p_cis)) + 0.55)
    axes[0].set_ylabel("Mean ΔPSNR (dB) ± 95% CI", fontsize=8)
    axes[0].set_title("(a) Multi-deg PSNR gain", fontsize=9)

    b1 = axes[1].bar(x, s_means, color=colors, yerr=s_cis, capsize=2.5, error_kw={"lw": 0.8})
    for bar, val, ci in zip(b1, s_means, s_cis):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + ci + 0.003,
                     f"{val:.3f}", ha="center", va="bottom", fontsize=6.5)
    axes[1].set_ylim(0, max(v + c for v, c in zip(s_means, s_cis)) + 0.022)
    axes[1].set_ylabel("Mean ΔSSIM ± 95% CI", fontsize=8)
    axes[1].set_title("(b) Multi-deg SSIM gain", fontsize=9)

    b2 = axes[2].bar(x, exacts, color=colors)
    for bar, ex, ms in zip(b2, exacts, t_means):
        axes[2].text(bar.get_x() + bar.get_width() / 2, ex + 2.5,
                     f"{ex:.1f}%\n({ms:.0f}ms)", ha="center", va="bottom", fontsize=6.0)
    axes[2].set_ylim(0, 122)
    axes[2].set_ylabel("Exact Match (%)", fontsize=8)
    axes[2].set_title("(c) Plan Exact Match & Latency", fontsize=9)

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=6.8)
        ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    save_both(fig, "multi_method_comparison.png")


def make_multi_combo_comparison(df):
    m_df = df[df["group"] == "multi"]
    combos = [c for c in COMBO_LABELS.keys() if c in m_df["combo"].unique()]
    desired = [m for m in ["single_rule_v2", "ml_reverse_v2", "ml_iter_v2", "ml_rule_v2", "oracle_v2"]
               if m in m_df["method"].unique()]

    x = np.arange(len(combos))
    width = 0.8 / max(1, len(desired))
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.8), dpi=220)

    for j, m in enumerate(desired):
        sub = m_df[m_df["method"] == m]
        pm = [sub[sub["combo"] == c]["psnr_gain"].mean() for c in combos]
        sm = [sub[sub["combo"] == c]["ssim_gain"].mean() for c in combos]
        offset = (j - (len(desired) - 1) / 2) * width
        axes[0].bar(x + offset, pm, width, label=LEGEND_LABELS.get(m, m), color=METHOD_COLORS.get(m, "#3b6ea5"))
        axes[1].bar(x + offset, sm, width, label=LEGEND_LABELS.get(m, m), color=METHOD_COLORS.get(m, "#3b6ea5"))

    for ax, ylabel, title in [
        (axes[0], "Mean ΔPSNR (dB)", "(a) Per-combination PSNR gain"),
        (axes[1], "Mean ΔSSIM", "(b) Per-combination SSIM gain"),
    ]:
        ax.axhline(0, color="#333333", lw=0.7)
        ax.set_xticks(x)
        ax.set_xticklabels([COMBO_LABELS[c] for c in combos], fontsize=7.0)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.set_title(title, fontsize=9)
        ax.grid(axis="y", alpha=0.25)

    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.04),
               ncol=len(desired), fontsize=7.3, frameon=False)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    save_both(fig, "multi_combo_comparison.png")


def make_tau_sweep(tau_df):
    fig, ax1 = plt.subplots(figsize=(5.8, 3.6), dpi=220)
    t = tau_df["tau"].values

    ax1.plot(t, tau_df["all_macro_f1"], "o-", color="#1f5aa6", lw=1.6, label="All Macro-F1")
    ax1.plot(t, tau_df["multi_exact"], "s-", color="#2e8b57", lw=1.6, label="Multi Exact Match")
    ax1.plot(t, tau_df["multi_rec"], "^--", color="#6aa89a", lw=1.3, label="Multi Recall")
    ax1.set_xlabel("Confidence threshold τ", fontsize=8.5)
    ax1.set_ylabel("Score", fontsize=8.5)
    ax1.set_ylim(0.70, 1.03)
    ax1.grid(alpha=0.25)

    ax2 = ax1.twinx()
    ax2.plot(t, tau_df["clean_fpr"] * 100.0, "d:", color="#d9534f", lw=1.5, label="Clean FPR (%)")
    ax2.set_ylabel("Clean False-Positive Rate (%)", fontsize=8.5, color="#d9534f")
    ax2.tick_params(axis="y", labelcolor="#d9534f")
    ax2.set_ylim(0, 16)

    ax1.axvline(0.5, color="#64748b", ls="--", lw=0.9, alpha=0.7)
    ax1.text(0.492, 0.715, "τ=0.5\n(default)", fontsize=6.0, color="#475569", ha="right")
    ax1.axvline(0.6, color="#1f5aa6", ls=":", lw=1.0, alpha=0.8)
    ax1.text(0.608, 0.715, "τ=0.6\n(best)", fontsize=6.0, color="#1f5aa6", ha="left")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    fig.legend(lines1 + lines2, labels1 + labels2, loc="upper center",
               bbox_to_anchor=(0.5, 1.05), ncol=4, fontsize=6.8, frameon=False)
    ax1.set_title("Multi-label threshold sensitivity", fontsize=9, pad=18)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    save_both(fig, "tau_sweep.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=43)
    args = parser.parse_args()

    make_architecture()

    full_csv = os.path.join(RESULTS_DIR, f"eval_full_seed{args.seed}.csv")
    plan_csv = os.path.join(RESULTS_DIR, f"eval_planning_metrics_seed{args.seed}.csv")
    tau_csv = os.path.join(RESULTS_DIR, f"tau_sweep_seed{args.seed}.csv")

    df = pd.read_csv(full_csv)
    plan_df = pd.read_csv(plan_csv)
    tau_df = pd.read_csv(tau_csv)

    make_single_deg_gain(df)
    make_multi_method_comparison(df, plan_df)
    make_multi_combo_comparison(df)
    make_tau_sweep(tau_df)
    print("\nAll figures regenerated cleanly (seed", args.seed, ").")


if __name__ == "__main__":
    main()