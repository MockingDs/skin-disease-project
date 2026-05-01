import os
import random
import pandas as pd

random.seed(42)   # FIX 3: seed for reproducibility — same CSV every run

# ==========================
# Paths
# ==========================
disease_path = "PreprocessedDataset"
healthy_path = "Healthy_preprocessed"

# ==========================
# FIX 1 (CRITICAL): Map raw folder names → short class names
# ==========================
# The Kaggle dataset uses long folder names. These become the label values
# that go through LabelEncoder, which sorts them alphabetically and assigns
# integer indices. Android's classes[] array must match this exact sorted order.
#
# Without this mapping:
#   CSV label = "Psoriasis pictures Lichen Planus and related diseases"
#   LabelEncoder index for it = some number based on alphabetical sort of long names
#   Android classes[i] = "Psoriasis"  ← completely different index
#   Result: every prediction is mapped to the wrong class name on screen.
#
# With this mapping, all labels in the CSV are the short names, so the
# LabelEncoder alphabetical sort matches the classes[] array in Android exactly:
#   0 = Atopic Dermatitis
#   1 = Eczema
#   2 = Fungal Infection
#   3 = Healthy
#   4 = Psoriasis
#   5 = Seborrheic Keratoses
#   6 = Viral Infection
# ==========================
LABEL_MAP = {
    "Atopic Dermatitis":                                          "Atopic Dermatitis",
    "Eczema":                                                     "Eczema",
    "Psoriasis pictures Lichen Planus and related diseases":      "Psoriasis",
    "Seborrheic Keratoses and other Benign Tumors - 1.8k":        "Seborrheic Keratoses",
    "Tinea Ringworm Candidiasis and other Fungal Infections":     "Fungal Infection",
    "Warts Molluscum and other Viral Infections":                 "Viral Infection",
}

# ==========================
# Symptoms Dictionary  (keyed by SHORT label names)
# ==========================
symptoms = {
    "Atopic Dermatitis": [
        "intense itching especially at night",
        "red or brownish gray rashes",
        "dry sensitive cracked skin",
        "oozing bumps with crusting",
        "thick leathery skin from scratching"
    ],
    "Eczema": [
        "severe itching especially at night",
        "dry rough flaky skin",
        "inflamed red or dark patches",
        "small fluid filled blisters",
        "thick leathery skin due to scratching"
    ],
    "Psoriasis": [
        "thick scaly plaques with silvery scales",
        "dry cracked skin that may bleed",
        "itching burning sensation",
        "nail pitting or discoloration",
        "joint pain and stiffness"
    ],
    "Seborrheic Keratoses": [
        "stuck on waxy skin growth",
        "brown black rough warty surface",
        "itching in friction areas",
        "raised skin growth",
        "multiple clustered skin lesions"
    ],
    "Fungal Infection": [
        "intense itching and burning",
        "ring shaped red rash",
        "scaly peeling skin",
        "thick discolored brittle nails",
        "skin cracks in folds or between toes"
    ],
    "Viral Infection": [
        "small raised firm bumps",
        "pearl like bumps with central dimple",
        "itchy irritated skin lesions",
        "clusters of spreading bumps",
        "rough cauliflower like wart growth"
    ],
    # Healthy has no symptoms entry — handled separately with empty string
}

rows = []

# ==========================
# Disease Data
# ==========================
for raw_label in os.listdir(disease_path):
    class_folder = os.path.join(disease_path, raw_label)

    if not os.path.isdir(class_folder):
        continue

    # FIX 2 (CRITICAL): guard against unknown folder names instead of crashing
    if raw_label not in LABEL_MAP:
        print(f"WARNING: folder '{raw_label}' not in LABEL_MAP — skipping")
        continue

    short_label = LABEL_MAP[raw_label]

    for img in os.listdir(class_folder):
        if not os.path.isfile(os.path.join(class_folder, img)):
            continue

        # FIX 4: vary symptom count (1–3) so the model trains on
        # inputs of different lengths, matching real Android usage.
        k = random.randint(1, 3)
        symptom = " ".join(random.sample(symptoms[short_label], k))

        rows.append({
            "image":    f"{raw_label}/{img}",   # path stays as raw folder name
            "label":    short_label,            # label is now the short clean name
            "symptoms": symptom
        })

# ==========================
# Healthy Data
# ==========================
for img in os.listdir(healthy_path):
    img_path = os.path.join(healthy_path, img)
    if not os.path.isfile(img_path):
        continue

    rows.append({
        "image":    img,        # no subfolder
        "label":    "Healthy",
        "symptoms": ""          # empty — model learns that no symptoms → Healthy
    })

# ==========================
# Create CSV
# ==========================
df = pd.DataFrame(rows)
df.to_csv("skin_multimodal_dataset.csv", index=False)

# FIX 5: validate all 7 classes are present before finishing
expected_classes = sorted([
    "Atopic Dermatitis", "Eczema", "Fungal Infection",
    "Healthy", "Psoriasis", "Seborrheic Keratoses", "Viral Infection"
])
found_classes = sorted(df["label"].unique().tolist())

print(f"\nRows per class:")
print(df["label"].value_counts().to_string())

print(f"\nExpected classes: {expected_classes}")
print(f"Found classes:    {found_classes}")

missing = set(expected_classes) - set(found_classes)
if missing:
    print(f"\nERROR: missing classes: {missing}")
    print("Check that your folder names match LABEL_MAP keys above.")
else:
    print(f"\nAll 7 classes present. CSV saved successfully ({len(df)} rows).")
    print("\nAndroid classes[] order (alphabetical, copy exactly):")
    for i, c in enumerate(found_classes):
        print(f"  {i} = {c}")