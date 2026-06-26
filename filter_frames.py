
from ultralytics import YOLO
import cv2
import os
import shutil

model = YOLO("plate_detector.pt")

INPUT_FOLDER = "test_video_frames"
PLATES_FOLDER = "test_video_frames_with_plates"
CROPS_FOLDER = "video_plate_crops"

os.makedirs(PLATES_FOLDER, exist_ok=True)
os.makedirs(CROPS_FOLDER, exist_ok=True)

detected = skipped = 0

for filename in sorted(os.listdir(INPUT_FOLDER)):
    if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
        continue

    image_path = os.path.join(INPUT_FOLDER, filename)
    image = cv2.imread(image_path)
    if image is None:
        continue

    results = model(image_path, verbose=False, conf=0.3)

    if len(results[0].boxes) == 0:
        skipped += 1
        continue

    shutil.copy(image_path, os.path.join(PLATES_FOLDER, filename))

    for i, box in enumerate(results[0].boxes):
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        pad = 5
        x1, y1 = max(0, x1-pad), max(0, y1-pad)
        x2, y2 = min(image.shape[1], x2+pad), min(image.shape[0], y2+pad)
        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        cv2.imwrite(os.path.join(CROPS_FOLDER, f"{os.path.splitext(filename)[0]}_plate{i}.jpg"), crop)

    detected += 1
    print(f"Detected: {filename}")

print(f"\nFrames with plates : {detected}")
print(f"Skipped            : {skipped}")
