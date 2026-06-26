import os
import cv2
import xml.etree.ElementTree as ET

OUTPUT_FOLDER = "cropped_plates_new2"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)
count = 0
skipped = 0

def crop_from_folder(folder_path):
    global count, skipped
    for filename in os.listdir(folder_path):
        if not filename.endswith(".xml"):
            continue

        xml_path = os.path.join(folder_path, filename)

        img_path = None
        for ext in [".png", ".jpg", ".jpeg"]:
            candidate = xml_path.replace(".xml", ext)
            if os.path.exists(candidate):
                img_path = candidate
                break

        if not img_path:
            continue

        image = cv2.imread(img_path)
        if image is None:
            continue

        tree = ET.parse(xml_path)
        root = tree.getroot()

        for i, obj in enumerate(root.findall("object")):
            plate = obj.find("name").text.strip().upper()
            plate = plate.replace(" ", "").replace(".", "").replace("-", "")

            bbox = obj.find("bndbox")
            if bbox is None:
                continue

            x1 = int(bbox.find("xmin").text)
            y1 = int(bbox.find("ymin").text)
            x2 = int(bbox.find("xmax").text)
            y2 = int(bbox.find("ymax").text)

            crop = image[y1:y2, x1:x2]
            if crop.size == 0:
                skipped += 1
                continue

            # save directly as plate number — no counter mismatch possible
            save_name = f"{plate}.jpg"
            save_path = os.path.join(OUTPUT_FOLDER, save_name)

            # handle duplicates
            if os.path.exists(save_path):
                save_name = f"{plate}_{count}.jpg"
                save_path = os.path.join(OUTPUT_FOLDER, save_name)

            cv2.imwrite(save_path, crop)
            count += 1

state_folder = "newcrop/State-wise_OLX"
for state in os.listdir(state_folder):
    state_path = os.path.join(state_folder, state)
    if os.path.isdir(state_path):
        crop_from_folder(state_path)

crop_from_folder("newcrop/video_images")

print(f"Saved  : {count}")
print(f"Skipped: {skipped}")