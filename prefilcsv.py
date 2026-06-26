import os
import csv
from transformers import AutoProcessor, PaliGemmaForConditionalGeneration
from PIL import Image
import torch
import re

MODEL_ID = "google/paligemma2-3b-mix-448"
IMAGE_FOLDER = "two-wheeler"
OUTPUT_CSV = "annotations_to_verify.csv"

print("Loading model...")
model = PaliGemmaForConditionalGeneration.from_pretrained(
    MODEL_ID, torch_dtype=torch.float16, device_map="auto"
)
processor = AutoProcessor.from_pretrained(MODEL_ID)

def extract_plate(raw_text):
    pattern = r'\b[A-Z]{2}[\s\-]?\d{1,2}[\s\-]?[A-Z]{1,3}[\s\-]?\d{1,4}\b'
    matches = re.findall(pattern, raw_text.upper())
    if matches:
        return re.sub(r'[\s\-]', '', matches[0])
    return raw_text.strip().upper()

images = [
    f for f in os.listdir(IMAGE_FOLDER)
    if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
]

with open(OUTPUT_CSV, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["original_filename", "plate", "verified"])
    writer.writeheader()

    for filename in images:
        image_path = os.path.join(IMAGE_FOLDER, filename)
        try:
            image = Image.open(image_path).convert("RGB")
            inputs = processor(
                text="<image> ocr",
                images=image,
                return_tensors="pt"
            ).to(model.device)

            output = model.generate(**inputs, max_new_tokens=50)
            raw = processor.decode(output[0], skip_special_tokens=True)
            predicted = extract_plate(raw)

        except:
            predicted = ""

        writer.writerow({
            "original_filename": filename,
            "plate": predicted,
            "verified": "no"  # you manually change this to "yes" after checking
        })
        print(f"{filename} → {predicted}")

print(f"\nCSV saved to {OUTPUT_CSV}")