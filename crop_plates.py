from ultralytics import YOLO
import cv2
import os

# standard yolov8 — downloads automatically
model = YOLO("yolov8n.pt")

INPUT_FOLDERS = ["image-set", "images"]
OUTPUT_FOLDER = "cropped_plates_new"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

count = 0

for folder in INPUT_FOLDERS:
    if not os.path.exists(folder):
        print(f"Skipping {folder} — not found")
        continue

    for filename in os.listdir(folder):
        if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        image_path = os.path.join(folder, filename)
        image = cv2.imread(image_path)

        if image is None:
            continue

        results = model(image_path, verbose=False)

        for i, box in enumerate(results[0].boxes):
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # padding
            pad = 5
            x1 = max(0, x1 - pad)
            y1 = max(0, y1 - pad)
            x2 = min(image.shape[1], x2 + pad)
            y2 = min(image.shape[0], y2 + pad)

            crop = image[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            crop_name = f"plate_{count:05d}.jpg"
            cv2.imwrite(os.path.join(OUTPUT_FOLDER, crop_name), crop)
            count += 1

        print(f"{filename} → {count} total crops so far")

print(f"\nDone. Total crops: {count}")