
import os
import cv2
import numpy as np

CLEAN_DIR = "clean_images"
OUTPUT_DIR = "dataset"
IMAGE_SIZE = 224
MAX_IMAGES = 800

CLASSES = [
    "clean",
    "noisy",
    "blurry",
    "low_light",
    "hazy",
    "jpeg_compressed"
]

for class_name in CLASSES:
    os.makedirs(os.path.join(OUTPUT_DIR, class_name), exist_ok=True)


def center_crop_resize(image, size):
    height, width = image.shape[:2]
    side = min(height, width)

    top = (height - side) // 2
    left = (width - side) // 2

    cropped = image[top:top + side, left:left + side]
    return cv2.resize(cropped, (size, size), interpolation=cv2.INTER_AREA)


def add_gaussian_noise(image):
    sigma = np.random.uniform(30, 60)
    noise = np.random.normal(0, sigma, image.shape)
    return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def add_blur(image):
    kernel_size = int(np.random.choice([11, 13, 15, 17]))
    sigma = np.random.uniform(3.0, 5.0)
    return cv2.GaussianBlur(image, (kernel_size, kernel_size), sigma)


def make_low_light(image):
    gamma = np.random.uniform(3.5, 5.0)
    dark = np.power(image.astype(np.float32) / 255.0, gamma)
    return (dark * 255).astype(np.uint8)


def make_hazy(image):
    image_float = image.astype(np.float32) / 255.0
    transmission = np.random.uniform(0.20, 0.40)
    atmospheric_light = np.array([0.90, 0.93, 0.97])

    hazy = (
        image_float * transmission
        + atmospheric_light * (1 - transmission)
    )

    return np.clip(hazy * 255, 0, 255).astype(np.uint8)


def make_jpeg_compressed(image):
    quality = int(np.random.randint(5, 12))
    success, encoded = cv2.imencode(
        ".jpg",
        image,
        [cv2.IMWRITE_JPEG_QUALITY, quality]
    )

    return cv2.imdecode(encoded, cv2.IMREAD_COLOR)


def process_image(image_path, index):
    image = cv2.imread(image_path)

    if image is None:
        return False

    image = center_crop_resize(image, IMAGE_SIZE)

    outputs = {
        "clean": image,
        "noisy": add_gaussian_noise(image),
        "blurry": add_blur(image),
        "low_light": make_low_light(image),
        "hazy": make_hazy(image),
        "jpeg_compressed": make_jpeg_compressed(image)
    }

    for class_name, result in outputs.items():
        output_path = os.path.join(
            OUTPUT_DIR,
            class_name,
            f"{class_name}_{index:04d}.png"
        )

        cv2.imwrite(output_path, result)

    return True


def main():
    images = sorted(
        file for file in os.listdir(CLEAN_DIR)
        if file.lower().endswith((".png", ".jpg", ".jpeg"))
    )[:MAX_IMAGES]

    print(f"Using {len(images)} clean images.")

    for index, image_name in enumerate(images):
        process_image(os.path.join(CLEAN_DIR, image_name), index)

        if (index + 1) % 100 == 0:
            print(f"Processed {index + 1}/{len(images)} images.")

    print("Dataset creation completed.")


if __name__ == "__main__":
    main()
