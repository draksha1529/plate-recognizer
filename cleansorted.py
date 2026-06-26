import csv
import re

INPUT_CSV = "clean_plates.csv"
OUTPUT_CSV = "clean_plates_sorted.csv"

def sort_key(row):
    filename = row["original_filename"]
    # extract number inside ()
    match = re.search(r'\((\d+)\)', filename)
    if match:
        return (0, int(match.group(1)))  # bracket files first, sorted by number
    else:
        # non-bracket files like 00000182.jpg — sort by filename
        return (1, filename)

rows = []
with open(INPUT_CSV, "r") as f:
    reader = csv.DictReader(f)
    for row in reader:
        rows.append(row)

rows.sort(key=sort_key)

with open(OUTPUT_CSV, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["original_filename", "plate", "verified"])
    writer.writeheader()
    writer.writerows(rows)

print(f"Sorted {len(rows)} rows → {OUTPUT_CSV}")