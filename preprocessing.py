import os
import cv2
import numpy as np
from tqdm import tqdm

# ==========================
# Paths
# ==========================

INPUT_DIR = "SkinDiseaseDataset"
OUTPUT_DIR = "PreprocessedDataset"

IMG_SIZE = 224

os.makedirs(OUTPUT_DIR, exist_ok=True)

  
# ==========================
# Image Preprocessing
# ==========================

def preprocess_image(img):

    # Resize
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

    # Denoising
    img = cv2.fastNlMeansDenoisingColored(img, None, 10, 10, 7, 21)

    # CLAHE for better contrast
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)

    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))

    cl = clahe.apply(l)

    limg = cv2.merge((cl,a,b))

    img = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)

    return img


# ==========================
# Augmentations
# ==========================

def augment_images(img):

    augmented = []

    # Original
    augmented.append(img)

    # Flip
    augmented.append(cv2.flip(img,1))

    # Rotation
    for angle in [-15,15]:

        M = cv2.getRotationMatrix2D((112,112), angle, 1)

        rotated = cv2.warpAffine(img, M, (224,224))

        augmented.append(rotated)

    # Brightness
    bright = cv2.convertScaleAbs(img, alpha=1.2, beta=30)
    augmented.append(bright)

    # Contrast
    contrast = cv2.convertScaleAbs(img, alpha=1.5, beta=0)
    augmented.append(contrast)

    # Blur
    blur = cv2.GaussianBlur(img,(5,5),0)
    augmented.append(blur)

    return augmented


# ==========================
# Process Dataset
# ==========================

for class_name in os.listdir(INPUT_DIR):

    class_path = os.path.join(INPUT_DIR,class_name)

    if not os.path.isdir(class_path):
        continue

    save_class = os.path.join(OUTPUT_DIR,class_name)

    os.makedirs(save_class,exist_ok=True)

    images = os.listdir(class_path)

    print("Processing:",class_name)

    for img_name in tqdm(images):

        img_path = os.path.join(class_path,img_name)

        img = cv2.imread(img_path)

        if img is None:
            continue

        img = preprocess_image(img)

        aug_images = augment_images(img)

        for i,aug in enumerate(aug_images):

            new_name = img_name.split(".")[0] + f"_aug{i}.jpg"

            save_path = os.path.join(save_class,new_name)

            cv2.imwrite(save_path,aug)

print("Preprocessing Completed")