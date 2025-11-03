import os
import cv2
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split

def preprocess_simple_datasets(benign_dir, malignant_dir, output_dir, img_size=224):
    """
    Handles simple folder-based datasets where:
    - benign_dir contains benign images
    - malignant_dir contains malignant images
    Supports .png, .jpg, .jpeg, etc.
    """

    image_extensions = ['.png', '.jpg', '.jpeg']

    # Collect all image files from both folders
    benign_images = [p for p in Path(benign_dir).glob("*") if p.suffix.lower() in image_extensions]
    malignant_images = [p for p in Path(malignant_dir).glob("*") if p.suffix.lower() in image_extensions]

    X = benign_images + malignant_images
    y = ['benign'] * len(benign_images) + ['malignant'] * len(malignant_images)

    print(f"[INFO] Found {len(benign_images)} benign and {len(malignant_images)} malignant images.")
    if len(X) == 0:
        raise ValueError("No valid image files found. Check extensions and paths.")

    # Shuffle and split
    from sklearn.utils import shuffle
    X, y = shuffle(X, y, random_state=42)

    train_X, test_X, train_y, test_y = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    val_X, test_X, val_y, test_y = train_test_split(test_X, test_y, test_size=0.5, stratify=test_y, random_state=42)

    def save_images(images, labels, subset):
        for img_path, label in zip(images, labels):
            try:
                img = cv2.imread(str(img_path))
                if img is None:
                    continue
                img = cv2.resize(img, (img_size, img_size))
                dest = Path(output_dir)/subset/label/img_path.name
                os.makedirs(dest.parent, exist_ok=True)
                cv2.imwrite(str(dest), img)
            except Exception as e:
                print(f"[ERROR] Failed on {img_path.name}: {e}")

    for subset, imgs, labs in [('train', train_X, train_y),
                               ('val', val_X, val_y),
                               ('test', test_X, test_y)]:
        print(f"[INFO] Processing {subset}: {len(imgs)} images...")
        save_images(imgs, labs, subset)

    print("[INFO] ✅ Simple dataset preprocessing complete.")
    print(f"[INFO] Output saved to '{output_dir}'")

if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parents[3]  # goes up to 'breast-cancer-ai'
    preprocess_simple_datasets(
        benign_dir=base_dir / "data/raw/BreastCancer_Benign",
        malignant_dir=base_dir / "data/raw/BreastCancer_Malignant",
        output_dir=base_dir / "data/processed"
    )

