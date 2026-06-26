import cv2
import numpy as np
import os

INPUT_FOLDER = "merged-dataset"
OUTPUT_FOLDER = "distorted_test_set"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

def add_fog(image, intensity=0.4):
    fog = np.full(image.shape, 255, dtype=np.uint8)
    return cv2.addWeighted(image, 1 - intensity, fog, intensity, 0)

def add_blur(image, kernel_size=5):
    return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)

def reduce_contrast(image, factor=0.5):
    mean = np.mean(image)
    return cv2.convertScaleAbs(image, alpha=factor, beta=mean * (1 - factor))

def add_noise(image, intensity=15):
    noise = np.random.normal(0, intensity, image.shape).astype(np.int16)
    noisy = image.astype(np.int16) + noise
    return np.clip(noisy, 0, 255).astype(np.uint8)

count = 0
for filename in os.listdir(INPUT_FOLDER):
    if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
        continue

    img_path = os.path.join(INPUT_FOLDER, filename)
    image = cv2.imread(img_path)
    if image is None:
        continue

    base_name = os.path.splitext(filename)[0]

    # light fog version
    fog_light = add_fog(image, intensity=0.3)
    cv2.imwrite(os.path.join(OUTPUT_FOLDER, f"{base_name}_fog_light.jpg"), fog_light)

    # heavy fog version
    fog_heavy = add_fog(image, intensity=0.6)
    cv2.imwrite(os.path.join(OUTPUT_FOLDER, f"{base_name}_fog_heavy.jpg"), fog_heavy)

    # blur version
    blurred = add_blur(image, kernel_size=7)
    cv2.imwrite(os.path.join(OUTPUT_FOLDER, f"{base_name}_blur.jpg"), blurred)

    # low contrast version
    low_contrast = reduce_contrast(image, factor=0.6)
    cv2.imwrite(os.path.join(OUTPUT_FOLDER, f"{base_name}_lowcontrast.jpg"), low_contrast)

    count += 1

print(f"Processed {count} images")
print(f"Generated {count * 4} distorted versions")