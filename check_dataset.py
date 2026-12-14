
import pandas as pd
from pathlib import Path
from PIL import Image

# Dataset location
DATA_DIR = Path(r"C:\Users\ashah\Downloads\Adaptive_FL_Healthcare_Code\Adaptive_FL_Healthcare\APTOS_Data")

csv_path = DATA_DIR / "train.csv"
image_dir = DATA_DIR / "train_images"

# Read labels
df = pd.read_csv(csv_path)

print("CSV shape:", df.shape)
print("\nColumn names:", df.columns.tolist())
print("\nFirst five records:")
print(df.head())

# Check image availability
df["image_path"] = df["id_code"].apply(
    lambda x: image_dir / f"{x}.png"
)

missing = df[~df["image_path"].apply(lambda x: x.exists())]

print("\nTotal records:", len(df))
print("Available images:", len(df) - len(missing))
print("Missing images:", len(missing))

# Check one image
if len(df) > 0:
    sample_path = df.iloc[0]["image_path"]
    if sample_path.exists():
        img = Image.open(sample_path)
        print("\nSample image size:", img.size)
        print("Sample image format:", img.format)

# Check class distribution
print("\nClass distribution:")
print(df["diagnosis"].value_counts().sort_index())
