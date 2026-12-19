import os, cv2, numpy as np, random

P = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(P, "dataset_split", "test", "clean")
OUT = os.path.join(P, "multi_test")
os.makedirs(OUT, exist_ok=True)


def low_light(img):
    return np.clip(img.astype(np.float32) * 0.35, 0, 255).astype(np.uint8)

def haze(img):
    return np.clip(img.astype(np.float32) * 0.6 + 255 * 0.4, 0, 255).astype(np.uint8)

def noise(img):
    n = np.random.normal(0, 20, img.shape)
    return np.clip(img.astype(np.float32) + n, 0, 255).astype(np.uint8)

def blur(img):
    return cv2.GaussianBlur(img, (9, 9), 3)

def jpeg(img):
    _, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 20])
    return cv2.imdecode(enc, 1)


COMBOS = {
    "noisy_lowlight": [low_light, noise],
    "blurry_noisy": [blur, noise],
    "hazy_jpeg": [haze, jpeg],
    "lowlight_noisy_jpeg": [low_light, noise, jpeg],
}

random.seed(0); np.random.seed(0)
files = sorted(os.listdir(SRC))[:5]
for f in files:
    img = cv2.imread(os.path.join(SRC, f))
    img = cv2.resize(img, (512, 512))
    cv2.imwrite(os.path.join(OUT, f"{f[:-4]}_original.png"), img)
    for name, fns in COMBOS.items():
        d = img.copy()
        for fn in fns:
            d = fn(d)
        cv2.imwrite(os.path.join(OUT, f"{f[:-4]}_{name}.png"), d)
print("Saved to", OUT)