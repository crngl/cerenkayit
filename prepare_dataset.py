import os
import pandas as pd
import shutil

IMAGES_PATH = "kaggle_dataset/images"
CSV_PATH = "kaggle_dataset/styles.csv"
OUTPUT_PATH = "dataset"

df = pd.read_csv(CSV_PATH, on_bad_lines="skip")

allowed_categories = [
    "Shirts",
    "Tshirts",
    "Jeans",
    "Trousers",
    "Jackets",
    "Sweaters",
    "Dresses",
    "Skirts",
    "Shoes"
]

category_map = {
    "Shirts": "shirt",
    "Tshirts": "shirt",
    "Jeans": "pants",
    "Trousers": "pants",
    "Jackets": "jacket",
    "Sweaters": "jacket",
    "Dresses": "dress",
    "Skirts": "skirt",
    "Shoes": "shoes"
}

for cat in set(category_map.values()):
    os.makedirs(os.path.join(OUTPUT_PATH, cat), exist_ok=True)

count = 0

for _, row in df.iterrows():

    category = row.get("articleType")

    if category not in allowed_categories:
        continue

    image_id = str(row["id"])
    image_name = image_id + ".jpg"

    src = os.path.join(IMAGES_PATH, image_name)

    if not os.path.exists(src):
        continue

    target_category = category_map[category]

    dst = os.path.join(OUTPUT_PATH, target_category, image_name)

    shutil.copy(src, dst)

    count += 1

    if count % 1000 == 0:
        print(count, "images processed")

print("Dataset prepared:", count, "images copied")