# agent.py - MAIR-inspired agent: principled tool registry, order modes,
# fair expert execution, and iterative re-classification
import cv2
import numpy as np


# ---------- Classical expert implementations ----------

def jpeg_bilateral(image):
    return cv2.bilateralFilter(image, 5, 50, 50)


def denoise_gauss5(image):
    return cv2.GaussianBlur(image, (5, 5), 0)


def denoise_nlm30(image):
    return cv2.fastNlMeansDenoisingColored(image, None, 30, 30, 7, 21)


def sharpen_s3_a2(image):
    blurred = cv2.GaussianBlur(image, (0, 0), 3)
    return cv2.addWeighted(image, 3.0, blurred, -2.0, 0)


def deblur_wiener(image, ksize=13, sigma=4.0, nsr=0.02):
    pad = ksize
    padded = cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_REFLECT)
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

    return np.clip(out[pad:-pad, pad:-pad], 0, 255).astype(np.uint8)


def _clahe_lab(image, clip=2.0, grid=8):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid)).apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


_GAMMA_025_LUT = np.array([((i / 255.0) ** 0.25) * 255.0 for i in range(256)], dtype=np.uint8)
_GAMMA_030_LUT = np.array([((i / 255.0) ** 0.30) * 255.0 for i in range(256)], dtype=np.uint8)


def enhance_gamma_025(image):
    return cv2.LUT(image, _GAMMA_025_LUT)


def enhance_gamma_030_clahe2(image):
    return _clahe_lab(cv2.LUT(image, _GAMMA_030_LUT), clip=2.0, grid=8)


def enhance_low_light_clahe2(image):
    return _clahe_lab(image, clip=2.0, grid=8)


def dehaze_clahe2(image):
    return _clahe_lab(image, clip=2.0, grid=8)


def _guided_filter(guide, src, r=20, eps=1e-3):
    k = (2 * r + 1, 2 * r + 1)
    mean_I = cv2.boxFilter(guide, cv2.CV_64F, k)
    mean_p = cv2.boxFilter(src, cv2.CV_64F, k)
    mean_Ip = cv2.boxFilter(guide * src, cv2.CV_64F, k)
    cov_Ip = mean_Ip - mean_I * mean_p
    mean_II = cv2.boxFilter(guide * guide, cv2.CV_64F, k)
    var_I = mean_II - mean_I * mean_I
    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I
    return cv2.boxFilter(a, cv2.CV_64F, k) * guide + cv2.boxFilter(b, cv2.CV_64F, k)


def _dehaze_dcp(image, omega=0.95, t0=0.15, patch=15, r=20, eps=1e-3):
    I = image.astype(np.float64) / 255.0
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (patch, patch))
    dark = cv2.erode(np.min(I, axis=2), kernel)

    flat = dark.ravel()
    n_top = max(1, flat.size // 1000)
    idx = np.argsort(flat)[-n_top:]
    A = np.maximum(I.reshape(-1, 3)[idx].max(axis=0), 1e-3)

    t_est = 1.0 - omega * cv2.erode(np.min(I / A, axis=2), kernel)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float64) / 255.0
    t = np.clip(_guided_filter(gray, t_est, r=r, eps=eps), t0, 1.0)
    J = (I - A) / t[..., None] + A
    return np.clip(J * 255.0, 0, 255).astype(np.uint8)


def dehaze_dcp_w95_t15(image):
    return _dehaze_dcp(image, omega=0.95, t0=0.15)


def dehaze_dcp_w90_t10(image):
    return _dehaze_dcp(image, omega=0.90, t0=0.10)


# ---------- Stage & order definitions ----------

STAGE_ORDER = ["compression", "imaging", "scene"]
DEG_ORDER = ["jpeg_compressed", "noisy", "blurry", "low_light", "hazy"]

# Primary tool = index 0 (chosen by max avg normalized ΔPSNR + ΔSSIM on val sweep).
# Secondary tool = index 1 (used only when use_retry=True).
TOOL_REGISTRY_V2 = {
    "jpeg_bilateral": {"fn": jpeg_bilateral, "stage": "compression",
        "fixes": "jpeg_compressed", "description": "Bilateral filter (d=5, sigma=50/50)"},
    "denoise_gauss5": {"fn": denoise_gauss5, "stage": "imaging",
        "fixes": "noisy", "description": "Gaussian filter (5x5)"},
    "denoise_nlm30": {"fn": denoise_nlm30, "stage": "imaging",
        "fixes": "noisy", "description": "Non-local means (h=30, hColor=30)"},
    "sharpen_s3_a2": {"fn": sharpen_s3_a2, "stage": "imaging",
        "fixes": "blurry", "description": "Unsharp mask (sigma=3, amount=2.0)"},
    "deblur_wiener": {"fn": deblur_wiener, "stage": "imaging",
        "fixes": "blurry", "description": "Wiener deconvolution (k=13, sigma=4, nsr=0.02)"},
    "enhance_gamma_025": {"fn": enhance_gamma_025, "stage": "scene",
        "fixes": "low_light", "description": "Inverse gamma correction (gamma=0.25)"},
    "enhance_gamma_030_clahe2": {"fn": enhance_gamma_030_clahe2, "stage": "scene",
        "fixes": "low_light", "description": "Gamma 0.30 + CLAHE (clip=2.0, 8x8)"},
    "dehaze_dcp_w95_t15": {"fn": dehaze_dcp_w95_t15, "stage": "scene",
        "fixes": "hazy", "description": "Dark Channel Prior (omega=0.95, t0=0.15)"},
    "dehaze_dcp_w90_t10": {"fn": dehaze_dcp_w90_t10, "stage": "scene",
        "fixes": "hazy", "description": "Dark Channel Prior (omega=0.90, t0=0.10)"},
}

# Original v1 toolset kept for before/after ablation
TOOL_REGISTRY_V1 = {
    "jpeg_bilateral": {"fn": jpeg_bilateral, "stage": "compression",
        "fixes": "jpeg_compressed", "description": "Bilateral filter (d=5, sigma=50/50)"},
    "denoise_nlm30": {"fn": denoise_nlm30, "stage": "imaging",
        "fixes": "noisy", "description": "Non-local means (h=30, hColor=30)"},
    "sharpen_s3_a2": {"fn": sharpen_s3_a2, "stage": "imaging",
        "fixes": "blurry", "description": "Unsharp mask (sigma=3, amount=2.0)"},
    "enhance_low_light_clahe2": {"fn": enhance_low_light_clahe2, "stage": "scene",
        "fixes": "low_light", "description": "CLAHE (clip=2.0, 8x8)"},
    "dehaze_clahe2": {"fn": dehaze_clahe2, "stage": "scene",
        "fixes": "hazy", "description": "CLAHE (clip=2.0, 8x8)"},
}

# Default exported registry (used by llm_scheduler.py)
TOOL_REGISTRY = TOOL_REGISTRY_V2


def get_registry(profile="v2"):
    if profile == "v1":
        return TOOL_REGISTRY_V1
    if profile == "v2":
        return TOOL_REGISTRY_V2
    raise ValueError(f"Unknown profile: {profile}")


def candidates_for(degradation, profile="v2"):
    reg = get_registry(profile)
    return [n for n, t in reg.items() if t["fixes"] == degradation]


def stage_of(degradation, profile="v2"):
    return get_registry(profile)[candidates_for(degradation, profile)[0]]["stage"]


def order_degradations(found, probs=None, order_mode="fixed", rng=None):
    found = list(dict.fromkeys(found))
    if order_mode == "fixed":
        return sorted(found, key=DEG_ORDER.index)
    if order_mode == "reverse":
        return sorted(found, key=DEG_ORDER.index, reverse=True)
    if order_mode == "prob_desc":
        if probs is None:
            return sorted(found, key=DEG_ORDER.index)
        return sorted(found, key=lambda c: probs.get(c, 0.0), reverse=True)
    if order_mode == "random":
        out = list(found)
        if rng is None:
            rng = np.random.default_rng()
        rng.shuffle(out)
        return out
    raise ValueError(f"Unknown order_mode: {order_mode}")


def schedule(probs, threshold=0.2, order_mode="fixed", rng=None):
    found = [c for c, p in probs.items() if c != "clean" and p >= threshold]
    return order_degradations(found, probs=probs, order_mode=order_mode, rng=rng)


def expert(image, degradation, classify_fn=None, use_retry=False, profile="v2"):
    reg = get_registry(profile)
    cands = candidates_for(degradation, profile)

    if (not use_retry) or (len(cands) == 1) or (classify_fn is None):
        name = cands[0]
        return reg[name]["fn"](image.copy()), [(name, None)]

    log = []
    best = image
    best_p = classify_fn(image).get(degradation, 0.0)
    for name in cands:
        result = reg[name]["fn"](image.copy())
        p = classify_fn(result).get(degradation, 0.0)
        log.append((name, round(p, 3)))
        if p < best_p:
            best, best_p = result, p
        if p < 0.5:
            break
    return best, log


def apply_degradation_plan(image, plan, classify_fn=None, use_retry=False, profile="v2"):
    restored = image.copy()
    full_log = []
    for degradation in plan:
        restored, log = expert(restored, degradation, classify_fn=classify_fn,
                               use_retry=use_retry, profile=profile)
        full_log.append((degradation, log))
    return restored, full_log


def run_agent(image, classify_fn, threshold=0.2, order_mode="fixed",
              use_retry=False, profile="v2", rng=None):
    probs = classify_fn(image)
    plan = schedule(probs, threshold=threshold, order_mode=order_mode, rng=rng)
    restored, full_log = apply_degradation_plan(
        image, plan, classify_fn=classify_fn, use_retry=use_retry, profile=profile
    )
    return restored, plan, full_log


def run_agent_iterative(image, classify_fn, threshold=0.5, max_steps=5,
                        order_mode="fixed", use_retry=False, profile="v2", rng=None):
    """Re-classify after each expert step so masked degradations can emerge."""
    restored = image.copy()
    applied = []
    full_log = []
    for _ in range(max_steps):
        probs = classify_fn(restored)
        pending = [c for c, p in probs.items()
                   if c != "clean" and p >= threshold and c not in applied]
        if not pending:
            break
        ordered = order_degradations(pending, probs=probs, order_mode=order_mode, rng=rng)
        next_deg = ordered[0]
        restored, log = expert(restored, next_deg, classify_fn=classify_fn,
                               use_retry=use_retry, profile=profile)
        applied.append(next_deg)
        full_log.append((next_deg, log))
    return restored, applied, full_log


# Backward compatibility
def get_restoration_plan(predicted_class, profile="v2"):
    if predicted_class == "clean":
        return []
    return [candidates_for(predicted_class, profile)[0]]


def apply_restoration_plan(image, restoration_plan, profile="v2"):
    reg = get_registry(profile)
    restored = image.copy()
    for name in restoration_plan:
        restored = reg[name]["fn"](restored)
    return restored