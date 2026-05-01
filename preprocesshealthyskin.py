import os
import cv2
from tqdm import tqdm

# ==========================
# PATHS
# ==========================
INPUT_DIR = "healthyskin"     # your raw images
OUTPUT_DIR = "Healthy_Preprocessed" # output folder

IMG_SIZE = 224

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==========================
# PREPROCESSING (SAFE)
# ==========================
def preprocess_image(img):

    # Resize
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

    # Light denoising (preserve texture)
    img = cv2.fastNlMeansDenoisingColored(img, None, 5, 5, 7, 21)

    # Mild CLAHE (low contrast enhancement)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=1.2, tileGridSize=(8,8))
    cl = clahe.apply(l)

    limg = cv2.merge((cl, a, b))
    img = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)

    return img


# ==========================
# AUGMENTATION (SAFE)
# ==========================
def augment_images(img):

    augmented = []

    # 1. Original
    augmented.append(img)

    # 2. Horizontal flip
    augmented.append(cv2.flip(img, 1))

    # 3. Small rotations (preserve structure)
    for angle in [-10, 10]:
        M = cv2.getRotationMatrix2D((IMG_SIZE//2, IMG_SIZE//2), angle, 1)
        rotated = cv2.warpAffine(img, M, (IMG_SIZE, IMG_SIZE))
        augmented.append(rotated)

    # 4. Mild brightness
    bright = cv2.convertScaleAbs(img, alpha=1.1, beta=15)
    augmented.append(bright)

    # 5. Mild contrast
    contrast = cv2.convertScaleAbs(img, alpha=1.2, beta=0)
    augmented.append(contrast)

    return augmented


# ==========================
# PROCESS DATASET
# ==========================
print("Processing Healthy Skin Dataset...")

images = os.listdir(INPUT_DIR)

count = 0

for img_name in tqdm(images):

    img_path = os.path.join(INPUT_DIR, img_name)

    img = cv2.imread(img_path)

    if img is None:
        continue

    # Preprocess
    img = preprocess_image(img)

    # Augment
    aug_images = augment_images(img)

    # Save all augmented images
    base_name = img_name.split(".")[0]

    for i, aug in enumerate(aug_images):

        new_name = f"{base_name}_aug{i}.jpg"
        save_path = os.path.join(OUTPUT_DIR, new_name)

        cv2.imwrite(save_path, aug)
        count += 1

print(f"\n✅ Done! Total images generated: {count}")