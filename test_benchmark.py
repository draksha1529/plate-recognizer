from transformers import AutoProcessor, PaliGemmaForConditionalGeneration
from PIL import Image
import torch
import time
import os
import re
import csv
from datetime import datetime

MODEL_ID = "google/paligemma2-3b-mix-448"
IMAGE_FOLDER = "distorted_test_set"
RESULTS_FILE = f"results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"

# ── helpers ──────────────────────────────────────────────

REFUSAL_PHRASES = ["sorry", "i can't", "i cannot", "as a", "unable to"]

def is_refusal(text):
    return any(p in text.lower() for p in REFUSAL_PHRASES)

# def extract_plate(raw_text):
#     cleaned = re.sub(r'(?i)\bocr\b', '', raw_text)
#     cleaned = cleaned.replace('\n', ' ').strip()
#     cleaned = re.sub(r'[\.\s\-]', '', cleaned).upper()
    
#     pattern = r'[A-Z]{2}\d{1,2}[A-Z]{1,3}\d{1,4}'
#     matches = re.findall(pattern, cleaned)
#     if matches:
#         return matches[0]
    
#     return ""
    


def extract_plate(raw_text):
    # remove OCR prefix
    cleaned = re.sub(r'(?i)\bocr\b', '', raw_text)
    
    # remove common noise words
    cleaned = re.sub(r'(?i)\bIND\b', '', cleaned)
    cleaned = re.sub(r'(?i)\bINDIA\b', '', cleaned)
    
    # join all lines, remove spaces/dots/dashes
    cleaned = cleaned.replace('\n', ' ').strip()
    cleaned = re.sub(r'[\.\s\-]', '', cleaned).upper()

    pattern = r'[A-Z]{2}\d{1,2}[A-Z]{1,3}\d{1,4}'
    matches = re.findall(pattern, cleaned)
    if matches:
        return matches[0]

    return ""

# def ground_truth_from_filename(filename):
#     # expects filename like MH12AB1234.jpg
#     name = os.path.splitext(filename)[0]
#     return re.sub(r'[\s\-_]', '', name).upper()



# def ground_truth_from_filename(filename):
#     name = os.path.splitext(filename)[0]
#     # strip _1, _2, _123 suffix before using as ground truth
#     name = re.sub(r'_\d+$', '', name)
#     return re.sub(r'[\s\-]', '', name).upper()



def ground_truth_from_filename(filename):
    name = os.path.splitext(filename)[0]

    # strip distortion suffixes
    name = re.sub(
        r'_(fog_light|fog_heavy|blur|lowcontrast)$',
        '',
        name,
        flags=re.IGNORECASE
    )

    # strip numeric duplicate suffix like _966, _1067
    name = re.sub(r'_\d+$', '', name)

    return re.sub(r'[\s\-]', '', name).upper()
    
    
def classify_error(predicted, expected):
    if not predicted:
        return "NO_OUTPUT"
    if len(predicted) != len(expected):
        return "LENGTH_MISMATCH"
    diffs = sum(p != e for p, e in zip(predicted, expected))
    if diffs == 1:
        return "SINGLE_CHAR_ERROR"
    if diffs <= 3:
        return "PARTIAL_ERROR"
    return "COMPLETE_MISMATCH"

# ── load model ───────────────────────────────────────────

print("Loading model...")
model = PaliGemmaForConditionalGeneration.from_pretrained(
    MODEL_ID, torch_dtype=torch.float16, device_map="auto"
)
processor = AutoProcessor.from_pretrained(MODEL_ID)

# ── run benchmark ────────────────────────────────────────

results = []
total = correct = refused = failed = 0

images = [
    f for f in os.listdir(IMAGE_FOLDER)
    if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
]

print(f"Found {len(images)} images\n")

for filename in images:
    image_path = os.path.join(IMAGE_FOLDER, filename)
    expected = ground_truth_from_filename(filename)
    total += 1

    try:
        image = Image.open(image_path).convert("RGB")

        inputs = processor(
            text="<image> ocr",
            images=image,
            return_tensors="pt"
        ).to(model.device)

        start = time.time()
        output = model.generate(**inputs, max_new_tokens=100)
        elapsed = time.time() - start

        raw = processor.decode(output[0], skip_special_tokens=True)
        raw = raw.replace("ocr", "").replace("OCR", "").strip()

        if is_refusal(raw):
            refused += 1
            predicted = ""
            status = "REFUSED"
            error_type = "REFUSAL"
        else:
            predicted = extract_plate(raw)
            status = "CORRECT" if predicted == expected else "WRONG"
            error_type = "" if status == "CORRECT" else classify_error(predicted, expected)
            if status == "CORRECT":
                correct += 1

        results.append({
            "filename": filename,
            "expected": expected,
            "predicted": predicted,
            "raw_output": raw,
            "status": status,
            "error_type": error_type,
            "inference_time": round(elapsed, 2)
        })

        print(f"[{total}] {filename} | Expected: {expected} | Got: {predicted} | {status}")

    except Exception as e:
        failed += 1
        results.append({
            "filename": filename,
            "expected": expected,
            "predicted": "",
            "raw_output": str(e),
            "status": "FAILED",
            "error_type": "EXCEPTION",
            "inference_time": 0
        })
        print(f"[{total}] FAILED: {filename} — {e}")

# ── save CSV ─────────────────────────────────────────────

with open(RESULTS_FILE, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

# ── summary ──────────────────────────────────────────────

accuracy = (correct / total) * 100 if total > 0 else 0

print("\n" + "=" * 60)
print("BENCHMARK SUMMARY")
print("=" * 60)
print(f"Total images   : {total}")
print(f"Correct        : {correct}")
print(f"Accuracy       : {accuracy:.2f}%")
print(f"Refused        : {refused}")
print(f"Failed         : {failed}")

# error breakdown
from collections import Counter
error_counts = Counter(r["error_type"] for r in results if r["error_type"])
print("\nError Breakdown:")
for error_type, count in error_counts.most_common():
    print(f"  {error_type:<25} {count}")

print(f"\nFull results saved to: {RESULTS_FILE}")


# ── error examples ───────────────────────────────────────

print("\nERROR EXAMPLES (first 20):")
print("-" * 60)

errors = [r for r in results if r["status"] == "WRONG"]

for row in errors[:20]:
    print(f"File     : {row['filename']}")
    print(f"Expected : {row['expected']}")
    print(f"Got      : {row['predicted']}")
    print(f"Raw      : {row['raw_output']}")
    print(f"Type     : {row['error_type']}")
    print("-" * 60)

print(f"\nTotal errors : {len(errors)}")
print(f"Showing      : {min(20, len(errors))} examples")

print("\nQUALITY BREAKDOWN")
print("-" * 60)

small_correct = small_total = 0
large_correct = large_total = 0

for row in results:
    img_path = os.path.join(IMAGE_FOLDER, row['filename'])
    try:
        img = PILImage.open(img_path)
        w, h = img.size
        is_small = w < 100 or h < 30
    except:
        continue

    if is_small:
        small_total += 1
        if row['status'] == 'CORRECT':
            small_correct += 1
    else:
        large_total += 1
        if row['status'] == 'CORRECT':
            large_correct += 1

if large_total > 0:
    print(f"High quality (>=100x30) : {large_total} images | Accuracy: {large_correct/large_total*100:.2f}%")
if small_total > 0:
    print(f"Low quality (<100x30)   : {small_total} images | Accuracy: {small_correct/small_total*100:.2f}%")
print(f"Overall                 : {large_total+small_total} images | Accuracy: {(large_correct+small_correct)/(large_total+small_total)*100:.2f}%")
