# degradations.py
import cv2
import numpy as np


def center_crop_resize(image, size=224):
    h, w = image.shape[:2]
    side = min(h, w)
    top, left = (h - side) // 2, (w - side) // 2
    crop = image[top:top + side, left:left + side]
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)


def degrade(img, kind, rng=None):
    rng = rng if rng is not None else np.random.default_rng()
    if kind == "clean":
        return img.copy()
    if kind == "noisy":
        sigma = rng.uniform(30, 60)
        noise = rng.normal(0, sigma, img.shape)
        return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if kind == "blurry":
        k = int(rng.choice([11, 13, 15, 17]))
        return cv2.GaussianBlur(img, (k, k), rng.uniform(3.0, 5.0))
    if kind == "low_light":
        gamma = rng.uniform(3.5, 5.0)
        return (np.power(img.astype(np.float32) / 255.0, gamma) * 255).astype(np.uint8)
    if kind == "hazy":
        t = rng.uniform(0.20, 0.40)
        A = np.array([0.90, 0.93, 0.97])
        hazy = img.astype(np.float32) / 255.0 * t + A * (1 - t)
        return np.clip(hazy * 255, 0, 255).astype(np.uint8)
    if kind == "jpeg_compressed":
        q = int(rng.integers(5, 12))
        _, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
        return cv2.imdecode(enc, cv2.IMREAD_COLOR)
    raise ValueError(kind)