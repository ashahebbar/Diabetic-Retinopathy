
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


SERVER_LR = 0.00001
BETA_1 = 0.9
BETA_2 = 0.99
TAU = 1e-3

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
# 9. FEDADAM SERVER AGGREGATION
# ==================================================

class FedAdamServer:

    def __init__(self, initial_parameters):

        self.beta1 = BETA_1
        self.beta2 = BETA_2
        self.server_lr = SERVER_LR
        self.tau = TAU

        self.step_count = 0

        # Identify trainable model parameters
        model = create_model()

        state_keys = list(model.state_dict().keys())

        parameter_keys = set(
            dict(model.named_parameters()).keys()
        )

        self.parameter_indices = [
            i for i, key in enumerate(state_keys)
            if key in parameter_keys
        ]

        del model

        # First and second moment estimates
        self.m = [
            np.zeros_like(p, dtype=np.float64)
            for p in initial_parameters
        ]

        self.v = [
            np.zeros_like(p, dtype=np.float64)
            for p in initial_parameters
        ]

    def aggregate_and_update(
        self,
        global_parameters,
        client_results
    ):

        self.step_count += 1

        total_examples = sum(
            num_examples
            for _, num_examples in client_results
        )

        aggregated = []

        # Weighted aggregation of client parameters
        for parameter_index in range(
            len(global_parameters)
        ):

            arrays = [
                parameters[parameter_index]
                for parameters, _ in client_results
            ]

            if np.issubdtype(
                arrays[0].dtype, np.floating
            ):

                weighted_sum = sum(
                    array.astype(np.float64) * num_examples
                    for array, (_, num_examples)
                    in zip(arrays, client_results)
                )

                avg = weighted_sum / total_examples

                aggregated.append(
                    avg.astype(arrays[0].dtype)
                )

            else:
                # Handle integer buffers such as
                # BatchNorm num_batches_tracked
                aggregated.append(
                    np.maximum.reduce(arrays)
                )

        # Apply FedAdam to trainable parameters
        updated_global = []

        parameter_index_set = set(
            self.parameter_indices
        )

        for i, (global_param, avg_param) in enumerate(
            zip(global_parameters, aggregated)
        ):

            if i in parameter_index_set:

                # Client update direction
                delta = (
                    avg_param.astype(np.float64)
                    - global_param.astype(np.float64)
                )

                self.m[i] = (
                    self.beta1 * self.m[i]
                    + (1 - self.beta1) * delta
                )

                self.v[i] = (
                    self.beta2 * self.v[i]
                    + (1 - self.beta2) * (delta ** 2)
                )

                # Bias correction
                m_hat = (
                    self.m[i] /
                    (1 - self.beta1 ** self.step_count)
                )

                v_hat = (
                    self.v[i] /
                    (1 - self.beta2 ** self.step_count)
                )
                server_update = (
                    self.server_lr * m_hat /
                    (np.sqrt(v_hat) + self.tau)
                )

                new_param = (
                    global_param.astype(np.float64)
                    + server_update
                )

                if i == self.parameter_indices[0]:
                    print("\nFedAdam server update diagnostics:")
                    print("Maximum update:", np.max(np.abs(server_update)))
                    print("Mean update:", np.mean(np.abs(server_update)))
                    print("Maximum global parameter:",
                    np.max(np.abs(global_param)))
                    print("Maximum aggregated parameter:",
                    np.max(np.abs(avg_param)))

                updated_global.append(
                    new_param.astype(global_param.dtype)
                )

            else:
                # Aggregate non-trainable buffers
                updated_global.append(aggregated[i])

                return updated_global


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
# 11. FEDADAM EXPERIMENT
# ==================================================

print("\nInitializing global ResNet18 model...")

global_model = create_model(pretrained=True)

global_parameters = get_parameters(global_model)
server_optimizer = FedAdamServer(global_parameters)

del global_model

history = []

print("\n========== STARTING FEDADAM ==========")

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
    global_parameters = server_optimizer.aggregate_and_update(
    global_parameters,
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
        DATA_DIR / f"fedadam_global_round_{round_number}.pth"
    )

    del model_to_save


# ==================================================
# 12. SAVE RESULTS
# ==================================================

results_df = pd.DataFrame(history)

results_df.to_csv(
    DATA_DIR / "fedadam_results.csv",
    index=False
)

print("\n========== FEDADAM COMPLETED ==========")
print(results_df)

print("\nResults saved to:", DATA_DIR)
