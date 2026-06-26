# from transformers import AutoProcessor, PaliGemmaForConditionalGeneration
# from PIL import Image
# import torch
# import os
# import re

# MODEL_ID = "google/paligemma2-3b-mix-448"
# FRAMES_FOLDER = "video_frames"

# model = PaliGemmaForConditionalGeneration.from_pretrained(
#     MODEL_ID, torch_dtype=torch.float16, device_map="auto"
# )
# processor = AutoProcessor.from_pretrained(MODEL_ID)

# def extract_plate(raw):
#     raw = re.sub(r'(?i)\bocr\b|\bIND\b|\bINDIA\b', '', raw)
#     raw = re.sub(r'[\.\s\-\n]', '', raw).upper()
#     matches = re.findall(r'[A-Z]{2}\d{1,2}[A-Z]{1,3}\d{1,4}', raw)
#     return matches[0] if matches else ""

# images = sorted(os.listdir(FRAMES_FOLDER))[:10000]  # test first 100

# for filename in images:
#     image_path = os.path.join(FRAMES_FOLDER, filename)
#     image = Image.open(image_path).convert("RGB")

#     inputs = processor(
#         text="<image> ocr",
#         images=image,
#         return_tensors="pt"
#     ).to(model.device)

#     output = model.generate(**inputs, max_new_tokens=50)
#     raw = processor.decode(output[0], skip_special_tokens=True)
#     raw = raw.replace("ocr", "").strip()
#     predicted = extract_plate(raw)

#     print(f"{filename} → {predicted if predicted else 'NO OUTPUT'}")




from transformers import AutoProcessor, PaliGemmaForConditionalGeneration
from PIL import Image
import torch
import os
import re

MODEL_ID = "google/paligemma2-3b-mix-448"
CROPS_FOLDER = "video_plate_crops"

model = PaliGemmaForConditionalGeneration.from_pretrained(
    MODEL_ID, torch_dtype=torch.float16, device_map="auto"
)
processor = AutoProcessor.from_pretrained(MODEL_ID)

def extract_plate(raw):
    raw = re.sub(r'(?i)\bocr\b|\bIND\b|\bINDIA\b', '', raw)
    raw = re.sub(r'[\.\s\-\n]', '', raw).upper()
    matches = re.findall(r'[A-Z]{2}\d{1,2}[A-Z]{1,3}\d{1,4}', raw)
    return matches[0] if matches else ""

for filename in sorted(os.listdir(CROPS_FOLDER)):
    if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
        continue

    image = Image.open(os.path.join(CROPS_FOLDER, filename)).convert("RGB")
    inputs = processor(text="<image> ocr", images=image, return_tensors="pt").to(model.device)
    output = model.generate(**inputs, max_new_tokens=50)
    raw = processor.decode(output[0], skip_special_tokens=True).replace("ocr", "").strip()
    predicted = extract_plate(raw)

    print(f"{filename} → {predicted if predicted else 'NO OUTPUT'}")