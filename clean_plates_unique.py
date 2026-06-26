import csv

INPUT_CSV = "clean_plates_sorted.csv"
OUTPUT_CSV = "clean_plates_unique.csv"

seen_plates = set()
unique_rows = []
removed = 0

with open(INPUT_CSV, "r") as f:
    reader = csv.DictReader(f)
    for row in reader:
        plate = row["plate"]
        if plate not in seen_plates:
            seen_plates.add(plate)
            unique_rows.append(row)
        else:
            removed += 1

with open(OUTPUT_CSV, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["original_filename", "plate", "verified"])
    writer.writeheader()
    writer.writerows(unique_rows)

print(f"Original : 1655")
print(f"Removed  : {removed}")
print(f"Unique   : {len(unique_rows)}")
print(f"Saved to : {OUTPUT_CSV}")