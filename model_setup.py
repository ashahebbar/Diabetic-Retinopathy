
import torch
import torch.nn as nn
import pandas as pd

from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

# -------------------------------------------------
# 1. Configuration
# -------------------------------------------------

DATA_DIR = Path(
    r"C:\Users\ashah\Downloads\Adaptive_FL_Healthcare_Code\Adaptive_FL_Healthcare\APTOS_Data"
)

IMAGE_DIR = DATA_DIR / "train_images"
PARTITION_DIR = DATA_DIR / "client_partitions"

IMAGE_SIZE = 224
BATCH_SIZE = 8
NUM_CLASSES = 5

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", DEVICE)

if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


# -------------------------------------------------
# 2. Image transformations
# -------------------------------------------------

train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

eval_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# -------------------------------------------------
# 3. Custom APTOS dataset
# -------------------------------------------------

class APTOSDataset(Dataset):

    def __init__(self, dataframe, image_dir, transform=None):
        self.df = dataframe.reset_index(drop=True)
        self.image_dir = Path(image_dir)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):

        row = self.df.iloc[index]

        image_path = self.image_dir / (
            str(row["id_code"]) + ".png"
        )

        image = Image.open(image_path).convert("RGB")
        label = int(row["diagnosis"])

        if self.transform:
            image = self.transform(image)

        return image, label


# -------------------------------------------------
# 4. Load training and validation data
# -------------------------------------------------

client_df = pd.read_csv(
    PARTITION_DIR / "client_1.csv"
)

validation_df = pd.read_csv(
    DATA_DIR / "validation.csv"
)

train_dataset = APTOSDataset(
    client_df,
    IMAGE_DIR,
    train_transform
)

validation_dataset = APTOSDataset(
    validation_df,
    IMAGE_DIR,
    eval_transform
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

validation_loader = DataLoader(
    validation_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# -------------------------------------------------
# 5. Calculate class weights
#    Use training data only
# -------------------------------------------------

all_train_df = pd.concat([
    pd.read_csv(PARTITION_DIR / f"client_{i}.csv")
    for i in range(1, 6)
], ignore_index=True)

class_counts = (
    all_train_df["diagnosis"]
    .value_counts()
    .reindex(range(NUM_CLASSES), fill_value=0)
)

class_weights = (
    len(all_train_df) /
    (NUM_CLASSES * class_counts)
)

class_weights = torch.tensor(
    class_weights.values,
    dtype=torch.float32
).to(DEVICE)

print("\nTraining class counts:")
print(class_counts)

print("\nClass weights:")
print(class_weights)


# -------------------------------------------------
# 6. Create ResNet18
# -------------------------------------------------

weights = models.ResNet18_Weights.DEFAULT

model = models.resnet18(weights=weights)

# Replace final classification layer
input_features = model.fc.in_features

model.fc = nn.Linear(
    input_features,
    NUM_CLASSES
)

model = model.to(DEVICE)

print("\nResNet18 model created successfully.")


# -------------------------------------------------
# 7. Loss function and optimizer
# -------------------------------------------------

criterion = nn.CrossEntropyLoss(
    weight=class_weights
)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.0001
)


# -------------------------------------------------
# 8. Test one training batch
# -------------------------------------------------

images, labels = next(iter(train_loader))

images = images.to(DEVICE)
labels = labels.to(DEVICE)

outputs = model(images)

loss = criterion(outputs, labels)

print("\n========== MODEL TEST ==========")
print("Image batch shape:", images.shape)
print("Label batch shape:", labels.shape)
print("Output shape:", outputs.shape)
print("Initial loss:", loss.item())

print("\nResNet18 pipeline test successful.")
