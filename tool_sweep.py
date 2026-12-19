# tool_sweep.py
import os
import time
import warnings
import argparse
import cv2
import numpy as np
import pandas as pd

from tools import calculate_metrics
from degradations import degrade, center_crop_resize

warnings.filterwarnings("ignore")

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_VAL_DIR = os.path.join(PROJECT_DIR, "dataset_split", "val", "clean")
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


# ---------- Classical tool helpers ----------

def nlm(h: int):
    return lambda x: cv2.fastNlMeansDenoisingColored(x, None, h, h, 7, 21)


def unsharp(sigma: float, amt: float):
    def _fn(x):
        blur = cv2.GaussianBlur(x, (0, 0), sigma)
        return cv2.addWeighted(x, 1.0 + amt, blur, -amt, 0)
    return _fn


def clahe_lab(clip: float, grid: int = 8):
    def _fn(x):
        lab = cv2.cvtColor(x, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid)).apply(l)
        return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
    return _fn


def gamma_correct(gamma: float):
    lut = np.array([((i / 255.0) ** gamma) * 255.0 for i in range(256)], dtype=np.uint8)
    return lambda x: cv2.LUT(x, lut)


def gamma_then_clahe(gamma: float, clip: float = 2.0, grid: int = 8):
    g_fn = gamma_correct(gamma)
    c_fn = clahe_lab(clip, grid)
    return lambda x: c_fn(g_fn(x))


def guided_filter(guide: np.ndarray, src: np.ndarray, r: int = 20, eps: float = 1e-3):
    k = (2 * r + 1, 2 * r + 1)
    mean_I = cv2.boxFilter(guide, cv2.CV_64F, k)
    mean_p = cv2.boxFilter(src, cv2.CV_64F, k)
    mean_Ip = cv2.boxFilter(guide * src, cv2.CV_64F, k)
    cov_Ip = mean_Ip - mean_I * mean_p
    mean_II = cv2.boxFilter(guide * guide, cv2.CV_64F, k)
    var_I = mean_II - mean_I * mean_I
    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I
    mean_a = cv2.boxFilter(a, cv2.CV_64F, k)
    mean_b = cv2.boxFilter(b, cv2.CV_64F, k)
    return mean_a * guide + mean_b


def dehaze_dcp(omega: float = 0.95, t0: float = 0.1, patch: int = 15, r: int = 20, eps: float = 1e-3):
    def _fn(img_bgr):
        I = img_bgr.astype(np.float64) / 255.0
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (patch, patch))
        dark = cv2.erode(np.min(I, axis=2), kernel)

        flat_dark = dark.ravel()
        n_top = max(1, flat_dark.size // 1000)
        top_idx = np.argsort(flat_dark)[-n_top:]
        A = np.maximum(I.reshape(-1, 3)[top_idx].max(axis=0), 1e-3)

        norm_I = I / A
        dark_norm = cv2.erode(np.min(norm_I, axis=2), kernel)
        t_est = 1.0 - omega * dark_norm

        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float64) / 255.0
        t = np.clip(guided_filter(gray, t_est, r=r, eps=eps), t0, 1.0)
        J = (I - A) / t[..., None] + A
        return np.clip(J * 255.0, 0, 255).astype(np.uint8)
    return _fn


def deblur_wiener(ksize: int = 13, sigma: float = 4.0, nsr: float = 0.01):
    def _fn(img_bgr):
        pad = ksize
        padded = cv2.copyMakeBorder(img_bgr, pad, pad, pad, pad, cv2.BORDER_REFLECT)
        hp, wp = padded.shape[:2]

        g1d = cv2.getGaussianKernel(ksize, sigma)
        psf = g1d @ g1d.T
        psf = psf / psf.sum()

        psf_pad = np.zeros((hp, wp), dtype=np.float64)
        psf_pad[:ksize, :ksize] = psf
        psf_pad = np.roll(psf_pad, -(ksize // 2), axis=0)
        psf_pad = np.roll(psf_pad, -(ksize // 2), axis=1)

        H = np.fft.fft2(psf_pad)
        W = np.conj(H) / (np.abs(H) ** 2 + nsr)

        out = np.empty_like(padded, dtype=np.float64)
        for c in range(3):
            F = np.fft.fft2(padded[:, :, c].astype(np.float64) / 255.0)
            out[:, :, c] = np.real(np.fft.ifft2(F * W)) * 255.0

        out = out[pad:-pad, pad:-pad]
        return np.clip(out, 0, 255).astype(np.uint8)
    return _fn


def build_variants():
    noisy_tools = {
        "nlm_h10": nlm(10),
        "nlm_h20": nlm(20),
        "nlm_h30": nlm(30),
        "nlm_h40": nlm(40),
        "bilateral_9_75": lambda x: cv2.bilateralFilter(x, 9, 75, 75),
        "bilateral_15_100": lambda x: cv2.bilateralFilter(x, 15, 100, 100),
        "median3": lambda x: cv2.medianBlur(x, 3),
        "median5": lambda x: cv2.medianBlur(x, 5),
        "gauss5": lambda x: cv2.GaussianBlur(x, (5, 5), 0),
    }

    try:
        import bm3d as _bm3d

        def _bm3d_fn(x):
            rgb = cv2.cvtColor(x, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            den = _bm3d.bm3d_rgb(rgb, sigma_psd=45.0 / 255.0)
            den = np.clip(den * 255.0, 0, 255).astype(np.uint8)
            return cv2.cvtColor(den, cv2.COLOR_RGB2BGR)

        noisy_tools["bm3d_s45"] = _bm3d_fn
        print("BM3D detected: included in noisy sweep.")
    except ImportError:
        print("BM3D not installed (optional: pip install bm3d). Skipping.")

    return {
        "noisy": noisy_tools,
        "blurry": {
            "unsharp_s2_a1.5": unsharp(2, 1.5),
            "unsharp_s3_a1.0": unsharp(3, 1.0),
            "unsharp_s3_a1.5": unsharp(3, 1.5),
            "unsharp_s3_a2.0": unsharp(3, 2.0),
            "unsharp_s5_a1.5": unsharp(5, 1.5),
            "unsharp_s5_a2.0": unsharp(5, 2.0),
            "wiener_k13_s4_n0.01": deblur_wiener(13, 4.0, 0.01),
            "wiener_k13_s4_n0.02": deblur_wiener(13, 4.0, 0.02),
            "wiener_k13_s4_n0.05": deblur_wiener(13, 4.0, 0.05),
        },
        "jpeg_compressed": {
            "unsharp_1.3": lambda x: cv2.addWeighted(x, 1.3, cv2.GaussianBlur(x, (3, 3), 0), -0.3, 0),
            "bilateral_5_50": lambda x: cv2.bilateralFilter(x, 5, 50, 50),
            "bilateral_9_75": lambda x: cv2.bilateralFilter(x, 9, 75, 75),
            "gauss3": lambda x: cv2.GaussianBlur(x, (3, 3), 0),
            "gauss5": lambda x: cv2.GaussianBlur(x, (5, 5), 0),
            "nlm_h5": nlm(5),
            "nlm_h10": nlm(10),
            "nlm_h15": nlm(15),
        },
        "low_light": {
            "clahe_lab_c2": clahe_lab(2.0, 8),
            "clahe_lab_c3": clahe_lab(3.0, 8),
            "clahe_lab_c4": clahe_lab(4.0, 8),
            "clahe_lab_c5": clahe_lab(5.0, 8),
            "gamma_0.25": gamma_correct(0.25),
            "gamma_0.30": gamma_correct(0.30),
            "gamma_0.35": gamma_correct(0.35),
            "gamma_0.30_clahe2": gamma_then_clahe(0.30, 2.0, 8),
        },
        "hazy": {
            "clahe_lab_c2": clahe_lab(2.0, 8),
            "clahe_lab_c3": clahe_lab(3.0, 8),
            "clahe_lab_c4": clahe_lab(4.0, 8),
            "dcp_w0.90_t0.10": dehaze_dcp(0.90, 0.10, 15, 20, 1e-3),
            "dcp_w0.95_t0.10": dehaze_dcp(0.95, 0.10, 15, 20, 1e-3),
            "dcp_w0.95_t0.15": dehaze_dcp(0.95, 0.15, 15, 20, 1e-3),
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--val-dir", default=DEFAULT_VAL_DIR)
    parser.add_argument("--n", type=int, default=30, help="Number of validation clean images (max 120).")
    parser.add_argument("--size", type=int, default=224)
    args = parser.parse_args()

    if not os.path.isdir(args.val_dir):
        raise SystemExit(f"Folder not found: {args.val_dir}")

    variants = build_variants()
    files = sorted(
        f for f in os.listdir(args.val_dir)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    )[:args.n]
    print(f"Sweeping {len(files)} validation images across {len(variants)} degradations...")

    rows = []
    for i, fname in enumerate(files):
        gt = center_crop_resize(cv2.imread(os.path.join(args.val_dir, fname)), args.size)
        for k_idx, (kind, tools) in enumerate(variants.items()):
            deg = degrade(gt, kind, np.random.default_rng(2000 + i * 10 + k_idx))
            p0, s0 = calculate_metrics(gt, deg)
            for name, fn in tools.items():
                t0 = time.perf_counter()
                out_img = fn(deg.copy())
                ms = (time.perf_counter() - t0) * 1000.0
                p1, s1 = calculate_metrics(gt, out_img)
                rows.append([fname, kind, name, p1 - p0, s1 - s0, ms])
        if (i + 1) % 5 == 0 or (i + 1) == len(files):
            print(f"Processed {i + 1}/{len(files)}")

    df = pd.DataFrame(rows, columns=["image", "degradation", "tool", "psnr_gain", "ssim_gain", "time_ms"])
    summary = (
        df.groupby(["degradation", "tool"])[["psnr_gain", "ssim_gain", "time_ms"]]
        .agg(["mean", "std"])
    )
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary = summary.round(4).reset_index()
    summary = summary.sort_values(["degradation", "ssim_gain_mean"], ascending=[True, False])

    out_csv = os.path.join(RESULTS_DIR, "tool_sweep.csv")
    summary.to_csv(out_csv, index=False)

    print("\n=== FULL VALIDATION SWEEP (sorted by SSIM gain) ===")
    print(summary.to_string(index=False))

    # Single consistent selection rule: maximize mean ΔSSIM
    winners_ssim = summary.loc[summary.groupby("degradation")["ssim_gain_mean"].idxmax()]
    winners_psnr = summary.loc[summary.groupby("degradation")["psnr_gain_mean"].idxmax()]

    winners_csv = os.path.join(RESULTS_DIR, "tool_sweep_winners.csv")
    winners_ssim.to_csv(winners_csv, index=False)

    print("\n=== WINNERS BY ΔSSIM (recommended consistent rule) ===")
    print(winners_ssim[["degradation", "tool", "psnr_gain_mean", "ssim_gain_mean", "time_ms_mean"]].to_string(index=False))
    print("\n=== WINNERS BY ΔPSNR (for comparison) ===")
    print(winners_psnr[["degradation", "tool", "psnr_gain_mean", "ssim_gain_mean", "time_ms_mean"]].to_string(index=False))
    print(f"\nSaved: {out_csv}")
    print(f"Saved: {winners_csv}")


if __name__ == "__main__":
    main()