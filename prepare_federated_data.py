
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split

# Change this only if your train.csv is in another folder
DATA_DIR = Path(
    r"C:\Users\ashah\Downloads\Adaptive_FL_Healthcare_Code\Adaptive_FL_Healthcare\APTOS_Data"
)

NUM_CLIENTS = 5
ALPHA = 0.5
SEED = 42

np.random.seed(SEED)

# Load dataset
df = pd.read_csv(DATA_DIR / "train.csv")

# First split: 70% training, 30% remaining
train_df, remaining_df = train_test_split(
    df,
    test_size=0.30,
    stratify=df["diagnosis"],
    random_state=SEED
)

# Second split: 15% validation, 15% testing
val_df, test_df = train_test_split(
    remaining_df,
    test_size=0.50,
    stratify=remaining_df["diagnosis"],
    random_state=SEED
)

# Save central validation and test datasets
val_df.to_csv(DATA_DIR / "validation.csv", index=False)
test_df.to_csv(DATA_DIR / "test.csv", index=False)

# Create client partition directory
OUTPUT_DIR = DATA_DIR / "client_partitions"
OUTPUT_DIR.mkdir(exist_ok=True)

client_indices = [[] for _ in range(NUM_CLIENTS)]

# Dirichlet non-IID partitioning of training data only
for label in sorted(train_df["diagnosis"].unique()):

    indices = train_df.index[
        train_df["diagnosis"] == label
    ].to_numpy()

    np.random.shuffle(indices)

    proportions = np.random.dirichlet(
        np.repeat(ALPHA, NUM_CLIENTS)
    )

    counts = (proportions * len(indices)).astype(int)

    remainder = len(indices) - counts.sum()

    for i in range(remainder):
        counts[i % NUM_CLIENTS] += 1

    start = 0

    for client_id in range(NUM_CLIENTS):
        end = start + counts[client_id]

        client_indices[client_id].extend(
            indices[start:end]
        )

        start = end

# Save client datasets
for client_id, indices in enumerate(client_indices):

    client_df = train_df.loc[indices].copy()

    client_df = client_df.sample(
        frac=1,
        random_state=SEED
    ).reset_index(drop=True)

    client_df.to_csv(
        OUTPUT_DIR / f"client_{client_id + 1}.csv",
        index=False
    )

    print(f"\nClient {client_id + 1}")
    print("Images:", len(client_df))
    print(
        client_df["diagnosis"]
        .value_counts()
        .sort_index()
    )

# Summary
print("\n========== DATASET SUMMARY ==========")
print("Total images:", len(df))
print("Training images:", len(train_df))
print("Validation images:", len(val_df))
print("Testing images:", len(test_df))

print("\nData preparation completed.")
