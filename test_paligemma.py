
from transformers import AutoProcessor, PaliGemmaForConditionalGeneration
from PIL import Image
import torch
import time
import os

MODEL_ID = "google/paligemma2-3b-mix-448"

print("Loading model...")

model = PaliGemmaForConditionalGeneration.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16,
    device_map="auto"
)

processor = AutoProcessor.from_pretrained(MODEL_ID)

IMAGE_FOLDER = "two-wheeler"

for filename in os.listdir(IMAGE_FOLDER):

    if not filename.lower().endswith(
        (".jpg", ".jpeg", ".png", ".webp")
    ):
        continue

    image_path = os.path.join(IMAGE_FOLDER, filename)

    try:
        print("\n" + "=" * 60)
        print("Processing:", filename)

        image = Image.open(image_path)
        image = image.convert("RGB")

        print("Mode:", image.mode)
        print("Size:", image.size)

        prompt = "<image> Read only the vehicle registration number on the number plate. Output just the alphanumeric code, nothing else."

        inputs = processor(
            text=prompt,
            images=image,
            return_tensors="pt"
        ).to(model.device)

        start = time.time()

        output = model.generate(
            **inputs,
            max_new_tokens=50
        )

        result = processor.decode(
            output[0],
            skip_special_tokens=True
        )

        print("\nPrediction:")
        print(result)

        print(
            f"\nInference Time: {time.time() - start:.2f} sec"
        )

    except Exception as e:
        print(f"\nFailed on {filename}")
        print(f"Error: {e}")