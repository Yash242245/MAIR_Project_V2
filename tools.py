
# tools.py
# Image restoration functions for MAIR-inspired project

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

def load_image(image_path):
    image = cv2.imread(image_path)

    if image is None:
        raise ValueError(f"Could not load image: {image_path}")

    return image

def save_image(image, output_path):
    import os
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(output_path, image)

def denoise_image(image):
    denoised = cv2.fastNlMeansDenoisingColored(
        image,
        None,
        h=10,
        hColor=10,
        templateWindowSize=7,
        searchWindowSize=21
    )

    return denoised

def sharpen_image(image):
    blurred = cv2.GaussianBlur(image, (0, 0), 3)
    sharpened = cv2.addWeighted(image, 1.5, blurred, -0.5, 0)

    return sharpened

def dehaze_image(image):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    l = clahe.apply(l)

    lab = cv2.merge((l, a, b))
    dehazed = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    return dehazed

def enhance_low_light(image):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=3.0,
        tileGridSize=(8, 8)
    )

    l = clahe.apply(l)

    lab = cv2.merge((l, a, b))
    enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    return enhanced

def remove_jpeg_artifacts(image):
    blurred = cv2.GaussianBlur(image, (3, 3), 0)
    sharpened = cv2.addWeighted(image, 1.3, blurred, -0.3, 0)

    return sharpened

def enhance_clean_image(image):
    enhanced = cv2.detailEnhance(
        image,
        sigma_s=10,
        sigma_r=0.15
    )

    return enhanced

def calculate_metrics(original_image, restored_image):
    original_rgb = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)
    restored_rgb = cv2.cvtColor(restored_image, cv2.COLOR_BGR2RGB)

    psnr = peak_signal_noise_ratio(
        original_rgb,
        restored_rgb,
        data_range=255
    )

    ssim = structural_similarity(
        original_rgb,
        restored_rgb,
        channel_axis=2,
        data_range=255
    )

    return psnr, ssim
