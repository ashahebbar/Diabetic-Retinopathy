
import torch
import torch.nn as nn
import pandas as pd

from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from sklearn.metrics import accuracy_score, f1_score

# ------------------------------------------------
# Configuration
# ------------------------------------------------

DATA_DIR = Path(
    r"C:\Users\ashah\Downloads\Adaptive_FL_Healthcare_Code\Adaptive_FL_Healthcare\APTOS_Data"
)

IMAGE_DIR = DATA_DIR / "train_images"
PARTITION_DIR = DATA_DIR / "client_partitions"

BATCH_SIZE = 8
NUM_CLASSES = 5
EPOCHS = 1
LEARNING_RATE = 0.0001

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", DEVICE)

# ------------------------------------------------
# Dataset
# ------------------------------------------------

class APTOSDataset(Dataset):

    def __init__(self, dataframe, transform=None):
        self.df = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):

        row = self.df.iloc[index]

        image_path = IMAGE_DIR / (
            str(row["id_code"]) + ".png"
        )

        image = Image.open(image_path).convert("RGB")
        label = int(row["diagnosis"])

        if self.transform:
            image = self.transform(image)

        return image, label


train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

# ------------------------------------------------
# Load Client 1 and validation data
# ------------------------------------------------

train_df = pd.read_csv(
    PARTITION_DIR / "client_1.csv"
)

val_df = pd.read_csv(
    DATA_DIR / "validation.csv"
)

train_dataset = APTOSDataset(
    train_df, train_transform
)

val_dataset = APTOSDataset(
    val_df, eval_transform
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

# ------------------------------------------------
# Class weights from all training clients
# ------------------------------------------------

all_train = pd.concat([
    pd.read_csv(PARTITION_DIR / f"client_{i}.csv")
    for i in range(1, 6)
])

counts = (
    all_train["diagnosis"]
    .value_counts()
    .reindex(range(NUM_CLASSES), fill_value=0)
)

weights = len(all_train) / (NUM_CLASSES * counts)

class_weights = torch.tensor(
    weights.values,
    dtype=torch.float32
).to(DEVICE)

# ------------------------------------------------
# ResNet18
# ------------------------------------------------

model = models.resnet18(
    weights=models.ResNet18_Weights.DEFAULT
)

model.fc = nn.Linear(
    model.fc.in_features,
    NUM_CLASSES
)

model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss(
    weight=class_weights
)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

# ------------------------------------------------
# Local training
# ------------------------------------------------

print("\nStarting Client 1 local training...")

for epoch in range(EPOCHS):

    model.train()

    running_loss = 0.0
    total_samples = 0

    for images, labels in train_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * labels.size(0)
        total_samples += labels.size(0)

    epoch_loss = running_loss / total_samples

    print(
        f"Epoch {epoch + 1}/{EPOCHS}, "
        f"Training Loss: {epoch_loss:.4f}"
    )

# ------------------------------------------------
# Validation
# ------------------------------------------------

model.eval()

all_predictions = []
all_labels = []

with torch.no_grad():

    for images, labels in val_loader:

        images = images.to(DEVICE)

        outputs = model(images)

        predictions = torch.argmax(outputs, dim=1)

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_labels.extend(labels.numpy())

accuracy = accuracy_score(
    all_labels, all_predictions
)

macro_f1 = f1_score(
    all_labels,
    all_predictions,
    average="macro",
    zero_division=0
)

print("\n========== LOCAL TRAINING RESULTS ==========")
print("Client: 1")
print("Training samples:", len(train_dataset))
print("Validation samples:", len(val_dataset))
print(f"Validation Accuracy: {accuracy:.4f}")
print(f"Validation Macro F1: {macro_f1:.4f}")

# Save model
torch.save(
    model.state_dict(),
    DATA_DIR / "client1_local_model.pth"
)

print("\nLocal training test completed successfully.")
