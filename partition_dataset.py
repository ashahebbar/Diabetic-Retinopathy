
import pandas as pd
import numpy as np
from pathlib import Path

# Dataset directory
DATA_DIR = Path(
    r"C:\Users\ashah\Downloads\Adaptive_FL_Healthcare_Code\Adaptive_FL_Healthcare\APTOS_Data"
)

OUTPUT_DIR = DATA_DIR / "client_partitions"
OUTPUT_DIR.mkdir(exist_ok=True)

# Configuration
NUM_CLIENTS = 5
ALPHA = 0.5
SEED = 42

np.random.seed(SEED)

df = pd.read_csv(DATA_DIR / "train.csv")

# Group indices according to diagnosis
client_indices = [[] for _ in range(NUM_CLIENTS)]

for label in sorted(df["diagnosis"].unique()):

    indices = df.index[
        df["diagnosis"] == label
    ].to_numpy()

    np.random.shuffle(indices)

    # Generate non-IID proportions
    proportions = np.random.dirichlet(
        np.repeat(ALPHA, NUM_CLIENTS)
    )

    # Convert proportions into integer counts
    proportions = (
        proportions * len(indices)
    ).astype(int)

    # Distribute remaining samples
    remainder = len(indices) - proportions.sum()

    for i in range(remainder):
        proportions[i % NUM_CLIENTS] += 1

    start = 0

    for client_id in range(NUM_CLIENTS):
        end = start + proportions[client_id]

        client_indices[client_id].extend(
            indices[start:end]
        )

        start = end

# Save client partitions
for client_id, indices in enumerate(client_indices):

    client_df = df.loc[indices].sample(
        frac=1,
        random_state=SEED
    ).reset_index(drop=True)

    output_file = (
        OUTPUT_DIR / f"client_{client_id + 1}.csv"
    )

    client_df.to_csv(output_file, index=False)

    print(f"\nClient {client_id + 1}")
    print("Total images:", len(client_df))
    print(client_df["diagnosis"].value_counts().sort_index())

print("\nPartitioning completed successfully.")
print("Output folder:", OUTPUT_DIR)
