import zipfile
from pathlib import Path

data_dir = Path("data/raw")

for zip_path in data_dir.glob("*.zip"):
    extract_folder = data_dir / zip_path.stem
    print(f"[INFO] Extracting {zip_path.name} → {extract_folder}")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_folder)
print("[INFO] Extraction complete.")
