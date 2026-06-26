import csv
import re

INPUT_CSV = "annotations_to_verify.csv"
CLEAN_CSV = "clean_plates.csv"
REVIEW_CSV = "needs_review.csv"

INDIAN_PLATE = r'\b[A-Z]{2}[\s\-\.]?\d{1,2}[\s\-\.]?[A-Z]{1,3}[\s\-\.]?\d{1,4}\b'

def extract_plate(raw):
    # remove OCR prefix and newlines
    raw = re.sub(r'(?i)ocr', '', raw)
    raw = raw.replace('\n', ' ').strip()
    
    # normalize dots/spaces/dashes
    raw = re.sub(r'[\.\s\-]', '', raw).upper()
    
    # try to match indian plate pattern
    matches = re.findall(INDIAN_PLATE, raw.upper())
    if matches:
        return re.sub(r'[\s\-\.]', '', matches[0]).upper()
    
    return None

clean_rows = []
review_rows = []

with open(INPUT_CSV, "r") as f:
    reader = csv.DictReader(f)
    for row in reader:
        raw_plate = row["plate"]
        extracted = extract_plate(raw_plate)
        
        if extracted:
            clean_rows.append({
                "original_filename": row["original_filename"],
                "plate": extracted,
                "verified": "no"
            })
        else:
            review_rows.append({
                "original_filename": row["original_filename"],
                "plate": raw_plate,  # keep original so you can manually fix
                "verified": "no"
            })

# write clean CSV
with open(CLEAN_CSV, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["original_filename", "plate", "verified"])
    writer.writeheader()
    writer.writerows(clean_rows)

# write needs review CSV
with open(REVIEW_CSV, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["original_filename", "plate", "verified"])
    writer.writeheader()
    writer.writerows(review_rows)

print(f"Clean plates     : {len(clean_rows)}")
print(f"Needs review     : {len(review_rows)}")
print(f"Clean CSV        : {CLEAN_CSV}")
print(f"Review CSV       : {REVIEW_CSV}")