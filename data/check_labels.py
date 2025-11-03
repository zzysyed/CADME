from pathlib import Path

base = Path("data/processed/train")
benign = list((base / "benign").glob("*.png"))
malignant = list((base / "malignant").glob("*.png"))

print("Train — Benign:", len(benign))
print("Train — Malignant:", len(malignant))

base = Path("data/processed/test")
benign = list((base / "benign").glob("*.png"))
malignant = list((base / "malignant").glob("*.png"))

print("Test — Benign:", len(benign))
print("Test — Malignant:", len(malignant))
