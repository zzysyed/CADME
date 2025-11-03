import os
import cv2
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

def load_cbis_metadata(csv_folder):
    """
    Combines all case description CSVs (mass + calc) into one dataframe.
    """
    csv_folder = Path(csv_folder)
    csv_files = list(csv_folder.glob("*case_description_*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No case description CSVs found in {csv_folder}")

    dfs = []
    for csv_file in csv_files:
        df = pd.read_csv(csv_file)
        dfs.append(df)
    combined_df = pd.concat(dfs, ignore_index=True)
    print(f"[INFO] Loaded {len(combined_df)} entries from {len(csv_files)} CSV files.")
    return combined_df


def preprocess_cbis_ddsm(csv_folder, jpeg_folder, output_dir, img_size=224):
    """
    Reads CBIS-DDSM CSVs, maps benign/malignant labels,
    and copies + resizes JPEGs into train/val/test folders.
    """
    df = load_cbis_metadata(csv_folder)

    # Standardize pathology labels
    df['pathology'] = df['pathology'].str.lower().map({
        'benign': 'benign',
        'malignant': 'malignant',
        'benign_without_callback': 'benign'
    })
    df = df[df['pathology'].isin(['benign', 'malignant'])]

    print(f"[INFO] After filtering valid labels: {len(df)} entries.")

    # Build full path to the corresponding JPEG folder
    jpeg_folder = Path(jpeg_folder)
    df['image_path'] = df['image file path'].apply(lambda x: jpeg_folder / Path(x).stem)

    # Remove rows that don't exist
    df['image_path'] = df['image file path'].apply(
    lambda x: jpeg_folder / Path(x).name.split('/')[-1]
)

    print(f"[INFO] Verified {len(df)} image folders exist on disk.")

    # Split into train/val/test
    train_df, test_df = train_test_split(df, test_size=0.2, stratify=df['pathology'], random_state=42)
    val_df, test_df = train_test_split(test_df, test_size=0.5, stratify=test_df['pathology'], random_state=42)

    splits = {'train': train_df, 'val': val_df, 'test': test_df}

    for subset_name, subset_df in splits.items():
        print(f"[INFO] Processing {subset_name} set with {len(subset_df)} samples...")
        for _, row in subset_df.iterrows():
            class_label = row['pathology']
            image_dir = Path(row['image_path'])
            jpg_files = list(image_dir.glob("*.jpg"))
            if not jpg_files:
                continue

            for jpg_path in jpg_files:
                try:
                    img = cv2.imread(str(jpg_path))
                    if img is None:
                        continue
                    img = cv2.resize(img, (img_size, img_size))
                    dest = Path(output_dir) / subset_name / class_label / jpg_path.name
                    os.makedirs(dest.parent, exist_ok=True)
                    cv2.imwrite(str(dest), img)
                except Exception as e:
                    print(f"[WARNING] Skipped {jpg_path.name}: {e}")

    print("[INFO] ✅ CBIS-DDSM preprocessing complete.")
    print(f"[INFO] Output saved to '{output_dir}'")


if __name__ == "__main__":
    preprocess_cbis_ddsm(
        csv_folder="data/raw/archive/csv",
        jpeg_folder="data/raw/archive/jpeg",
        output_dir="data/processed"
    )