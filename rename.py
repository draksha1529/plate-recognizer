import os
import csv
import shutil



INPUT_CSV = "newcrop_annotations.csv"
SOURCE_FOLDER = "cropped_plates_new"
OUTPUT_FOLDER = "final_dataset"  # same folder, adds on top of existing 815


# INPUT_CSV = "clean_plates_unique.csv"  # change this line
# SOURCE_FOLDER = "two-wheeler"
# OUTPUT_FOLDER = "final_dataset"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

duplicates = {}

with open(INPUT_CSV, "r") as f:
    reader = csv.DictReader(f)
    for row in reader:
        src = os.path.join(SOURCE_FOLDER, row["original_filename"])
        plate = row["plate"]

        # handle duplicate plate numbers
        if plate in duplicates:
            duplicates[plate] += 1
            dest_name = f"{plate}_{duplicates[plate]}.jpg"
        else:
            duplicates[plate] = 0
            dest_name = f"{plate}.jpg"

        dst = os.path.join(OUTPUT_FOLDER, dest_name)

        if os.path.exists(src):
            shutil.copy(src, dst)
            print(f"Copied: {row['original_filename']} → {dest_name}")
        else:
            print(f"NOT FOUND: {row['original_filename']}")