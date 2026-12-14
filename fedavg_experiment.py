
import gc
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import flwr as fl

from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from sklearn.metrics import accuracy_score, f1_score

# ==================================================
# 1. CONFIGURATION
# ==================================================

DATA_DIR = Path(
    r"C:\Users\ashah\Downloads\Adaptive_FL_Healthcare_Code\Adaptive_FL_Healthcare\APTOS_Data"
)

IMAGE_DIR = DATA_DIR / "train_images"
PARTITION_DIR = DATA_DIR / "client_partitions"

NUM_CLIENTS = 5
NUM_ROUNDS = 3
LOCAL_EPOCHS = 2
BATCH_SIZE = 8
LEARNING_RATE = 0.0001
NUM_CLASSES = 5
IMAGE_SIZE = 224
SEED = 42

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

print("Flower version:", fl.__version__)
print("Device:", DEVICE)

if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


# ==================================================
# 2. IMAGE TRANSFORMATIONS
# ==================================================

train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

eval_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])


# ==================================================
# 3. DATASET CLASS
# ==================================================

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


# ==================================================
# 4. LOAD CLIENT DATA
# ==================================================

client_datasets = []

for client_id in range(1, NUM_CLIENTS + 1):

    csv_path = PARTITION_DIR / f"client_{client_id}.csv"

    df = pd.read_csv(csv_path)

    dataset = APTOSDataset(
        df,
        train_transform
    )

    client_datasets.append(dataset)

    print(
        f"Client {client_id}: {len(dataset)} training images"
    )

validation_df = pd.read_csv(
    DATA_DIR / "validation.csv"
)

validation_dataset = APTOSDataset(
    validation_df,
    eval_transform
)

validation_loader = DataLoader(
    validation_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# ==================================================
# 5. CLASS WEIGHTS
# ==================================================

all_train_df = pd.concat([
    pd.read_csv(PARTITION_DIR / f"client_{i}.csv")
    for i in range(1, NUM_CLIENTS + 1)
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

CLASS_WEIGHTS = torch.tensor(
    class_weights.values,
    dtype=torch.float32
)

print("\nTraining class counts:")
print(class_counts)


# ==================================================
# 6. MODEL CREATION
# ==================================================

def create_model(pretrained=False):

    if pretrained:
        weights = models.ResNet18_Weights.DEFAULT
    else:
        weights = None

    model = models.resnet18(weights=weights)

    model.fc = nn.Linear(
        model.fc.in_features,
        NUM_CLASSES
    )

    return model


# ==================================================
# 7. PARAMETER CONVERSION
# ==================================================

def get_parameters(model):

    return [
        val.detach().cpu().numpy().copy()
        for val in model.state_dict().values()
    ]


def set_parameters(model, parameters):

    state_dict = model.state_dict()
    keys = list(state_dict.keys())

    new_state_dict = {}

    for key, array in zip(keys, parameters):

        new_state_dict[key] = torch.as_tensor(
            array,
            dtype=state_dict[key].dtype
        )

    model.load_state_dict(new_state_dict)


# ==================================================
# 8. FLOWER CLIENT
# ==================================================

class HealthcareClient(fl.client.NumPyClient):

    def __init__(self, client_id, dataset):

        self.client_id = client_id
        self.dataset = dataset

    def get_parameters(self, config):

        model = create_model()
        return get_parameters(model)

    def fit(self, parameters, config):

        model = create_model()
        set_parameters(model, parameters)

        model = model.to(DEVICE)

        loader = DataLoader(
            self.dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=0
        )

        criterion = nn.CrossEntropyLoss(
            weight=CLASS_WEIGHTS.to(DEVICE)
        )

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=LEARNING_RATE
        )

        model.train()

        for epoch in range(LOCAL_EPOCHS):

            total_loss = 0.0
            total_samples = 0

            for images, labels in loader:

                images = images.to(DEVICE)
                labels = labels.to(DEVICE)

                optimizer.zero_grad()

                outputs = model(images)
                loss = criterion(outputs, labels)

                loss.backward()
                optimizer.step()

                total_loss += (
                    loss.item() * labels.size(0)
                )

                total_samples += labels.size(0)

            print(
                f"Client {self.client_id} | "
                f"Epoch {epoch + 1}/{LOCAL_EPOCHS} | "
                f"Loss: {total_loss / total_samples:.4f}"
            )

        updated_parameters = get_parameters(model)

        num_examples = len(self.dataset)

        del model
        del optimizer
        del loader

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        gc.collect()

        return updated_parameters, num_examples, {}


# ==================================================
# 9. FEDAVG AGGREGATION
# ==================================================

def fedavg_aggregate(client_results):

    total_examples = sum(
        num_examples
        for _, num_examples in client_results
    )

    number_of_parameters = len(
        client_results[0][0]
    )

    aggregated_parameters = []

    for parameter_index in range(number_of_parameters):

        arrays = [
            parameters[parameter_index]
            for parameters, _ in client_results
        ]

        if np.issubdtype(arrays[0].dtype, np.floating):

            weighted_sum = sum(
                array.astype(np.float64) * num_examples
                for array, (_, num_examples)
                in zip(arrays, client_results)
            )

            aggregated = (
                weighted_sum / total_examples
            ).astype(arrays[0].dtype)

        else:
            # BatchNorm integer counters are not averaged.
            aggregated = np.maximum.reduce(arrays)

        aggregated_parameters.append(aggregated)

    return aggregated_parameters


# ==================================================
# 10. GLOBAL VALIDATION
# ==================================================

def evaluate_global_model(parameters):

    model = create_model()
    set_parameters(model, parameters)
    model = model.to(DEVICE)

    model.eval()

    predictions = []
    actual_labels = []
    total_loss = 0.0

    criterion = nn.CrossEntropyLoss(
        weight=CLASS_WEIGHTS.to(DEVICE)
    )

    with torch.no_grad():

        for images, labels in validation_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            total_loss += (
                loss.item() * labels.size(0)
            )

            predicted = torch.argmax(
                outputs, dim=1
            )

            predictions.extend(
                predicted.cpu().numpy()
            )

            actual_labels.extend(
                labels.cpu().numpy()
            )

    accuracy = accuracy_score(
        actual_labels, predictions
    )

    macro_f1 = f1_score(
        actual_labels,
        predictions,
        average="macro",
        zero_division=0
    )

    average_loss = (
        total_loss / len(validation_dataset)
    )

    del model

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    gc.collect()

    return average_loss, accuracy, macro_f1


# ==================================================
# 11. FEDAVG EXPERIMENT
# ==================================================

print("\nInitializing global ResNet18 model...")

global_model = create_model(pretrained=True)

global_parameters = get_parameters(global_model)

del global_model

history = []

print("\n========== STARTING FEDAVG ==========")

for round_number in range(1, NUM_ROUNDS + 1):

    print(f"\n========== ROUND {round_number} ==========")

    client_results = []

    # Sequential execution: one GPU client at a time
    for client_id in range(NUM_CLIENTS):

        client = HealthcareClient(
            client_id + 1,
            client_datasets[client_id]
        )

        updated_parameters, num_examples, metrics = (
            client.fit(global_parameters, {})
        )

        client_results.append(
            (updated_parameters, num_examples)
        )

    # Aggregate local models
    global_parameters = fedavg_aggregate(
        client_results
    )

    # Validate updated global model
    val_loss, val_accuracy, val_f1 = (
        evaluate_global_model(global_parameters)
    )

    print("\nGlobal model validation:")
    print(f"Validation Loss: {val_loss:.4f}")
    print(f"Validation Accuracy: {val_accuracy:.4f}")
    print(f"Validation Macro F1: {val_f1:.4f}")

    history.append({
        "round": round_number,
        "validation_loss": val_loss,
        "validation_accuracy": val_accuracy,
        "validation_macro_f1": val_f1
    })

    # Save global model after every round
    model_to_save = create_model()
    set_parameters(model_to_save, global_parameters)

    torch.save(
        model_to_save.state_dict(),
        DATA_DIR / f"fedavg_global_round_{round_number}.pth"
    )

    del model_to_save


# ==================================================
# 12. SAVE RESULTS
# ==================================================

results_df = pd.DataFrame(history)

results_df.to_csv(
    DATA_DIR / "fedavg_results.csv",
    index=False
)

print("\n========== FEDAVG COMPLETED ==========")
print(results_df)

print("\nResults saved to:", DATA_DIR)
