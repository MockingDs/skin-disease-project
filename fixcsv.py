import os
import pandas as pd

BASE = "C:/skindisease/PreprocessedDataset"

df = pd.read_csv("skin_multimodal_dataset.csv")

print("🔍 Scanning dataset folders...")

image_map = {}

for root, dirs, files in os.walk(BASE):
    for file in files:
        full_path = os.path.join(root, file)

        # relative path from BASE
        rel_path = os.path.relpath(full_path, BASE)

        # normalize
        rel_path = rel_path.replace("\\", "/").strip().lower()

        image_map[rel_path] = rel_path   # 🔥 KEY CHANGE

print(f"✅ Indexed {len(image_map)} images")

# =========================
# CLEAN CSV
# =========================
df["image"] = df["image"].astype(str).str.strip().str.lower()

# =========================
# MAP
# =========================
missing = []

def map_image(path):
    if path in image_map:
        return image_map[path]
    else:
        missing.append(path)
        return None

df["image"] = df["image"].apply(map_image)

print(f"❌ Missing images: {len(missing)}")
print(f"✅ Found images: {df['image'].notna().sum()}")

# =========================
# REMOVE NULLS
# =========================
df = df.dropna(subset=["image"])

# =========================
# SAVE (FIX PERMISSION ERROR)
# =========================
output_file = "fixed_dataset_new.csv"  # 🔥 change name

df.to_csv(output_file, index=False)

print(f"✅ CSV saved as {output_file}")