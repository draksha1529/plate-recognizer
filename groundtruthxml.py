import os
import csv
import xml.etree.ElementTree as ET

OUTPUT_CSV = "newcrop_annotations.csv"
count = 0
rows = []

def extract_from_folder(folder_path):
    global count
    for filename in os.listdir(folder_path):
        if not filename.endswith(".xml"):
            continue

        xml_path = os.path.join(folder_path, filename)
        tree = ET.parse(xml_path)
        root = tree.getroot()

        for i, obj in enumerate(root.findall("object")):
            plate = obj.find("name").text.strip().upper()
            plate = plate.replace(" ", "").replace(".", "")
            crop_name = f"plate_{count:05d}.jpg"
            rows.append({
                "original_filename": crop_name,
                "plate": plate,
                "verified": "yes"  # ground truth, no need to verify
            })
            count += 1

# process both folders
state_folder = "newcrop/State-wise_OLX"
for state in os.listdir(state_folder):
    state_path = os.path.join(state_folder, state)
    if os.path.isdir(state_path):
        extract_from_folder(state_path)

extract_from_folder("newcrop/video_images")

with open(OUTPUT_CSV, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["original_filename", "plate", "verified"])
    writer.writeheader()
    writer.writerows(rows)

print(f"Total annotations: {count}")
print(f"Saved to: {OUTPUT_CSV}")