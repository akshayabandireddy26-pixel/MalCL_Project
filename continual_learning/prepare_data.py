import json
import joblib
import numpy as np

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
SOURCE_DIR = ROOT / "data" / "processed"
CL_DIR = ROOT / "continual_learning"
CONFIG_DIR = CL_DIR / "config"
OUTPUT_DIR = CL_DIR / "data"
MODEL_DIR = CL_DIR / "models"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

print("Loading original training data...")

X = np.load(SOURCE_DIR / "X_train.npy")
y = np.load(SOURCE_DIR / "y_train.npy")

with open(CONFIG_DIR / "task_config.json") as f:
    config = json.load(f)

print("Feature shape:", X.shape)
print("Label shape:", y.shape)

assert X.shape[0] == len(y)
assert X.shape[1] == 2381
assert len(np.unique(y)) == 57

# Recreate the original stratified 80:20 split.
indices = np.arange(len(y))

train_idx, val_idx = train_test_split(
    indices,
    test_size=0.2,
    random_state=42,
    stratify=y
)

initial_class_ids = np.array(
    config["tasks"][0]["class_ids"],
    dtype=np.int64
)

# Fit the scaler using only initial-task training samples.
initial_mask = np.isin(y[train_idx], initial_class_ids)
initial_train_idx = train_idx[initial_mask]

print("\nInitial-task training samples:", len(initial_train_idx))
print("Initial-task families:", len(initial_class_ids))

scaler = StandardScaler()

scaler.fit(X[initial_train_idx])

print("\nTransforming training and validation data...")

X_train_scaled = scaler.transform(X[train_idx]).astype(np.float32)
X_val_scaled = scaler.transform(X[val_idx]).astype(np.float32)

y_train = y[train_idx].astype(np.int64)
y_val = y[val_idx].astype(np.int64)

# Save scaled arrays separately from the original dataset.
np.save(OUTPUT_DIR / "X_train_scaled.npy", X_train_scaled)
np.save(OUTPUT_DIR / "y_train.npy", y_train)

np.save(OUTPUT_DIR / "X_val_scaled.npy", X_val_scaled)
np.save(OUTPUT_DIR / "y_val.npy", y_val)

joblib.dump(scaler, MODEL_DIR / "continual_scaler.pkl")

# Save indices so the experiment can be reproduced.
np.savez(
    OUTPUT_DIR / "split_indices.npz",
    train_indices=train_idx,
    validation_indices=val_idx,
    initial_train_indices=initial_train_idx
)

# Record the preprocessing details.
metadata = {
    "source": "data/processed/X_train.npy and y_train.npy",
    "random_state": 42,
    "validation_fraction": 0.2,
    "scaler": "StandardScaler",
    "scaler_fit": "Initial-task training samples only",
    "initial_family_count": len(initial_class_ids),
    "initial_class_ids": initial_class_ids.tolist(),
    "training_samples": len(y_train),
    "validation_samples": len(y_val),
    "feature_count": X.shape[1],
    "test_data_used": False
}

with open(OUTPUT_DIR / "preprocessing_metadata.json", "w") as f:
    json.dump(metadata, f, indent=4)

print("\n========== DATA PREPARATION SUMMARY ==========")
print("Training samples:", len(y_train))
print("Validation samples:", len(y_val))
print("Features:", X.shape[1])
print("Scaler fitted on initial families only.")

print("\nTraining samples per task:")
for task in config["tasks"]:
    class_ids = task["class_ids"]
    count = int(np.isin(y_train, class_ids).sum())
    print(f"{task['task_name']}: {count}")

print("\nValidation samples per task:")
for task in config["tasks"]:
    class_ids = task["class_ids"]
    count = int(np.isin(y_val, class_ids).sum())
    print(f"{task['task_name']}: {count}")

print("\nAll feature values finite:",
      bool(np.isfinite(X_train_scaled).all() and
           np.isfinite(X_val_scaled).all()))

print("\nSaved files in:", OUTPUT_DIR)
print("Scaler saved in:", MODEL_DIR)
print("\nDATA PREPARATION COMPLETED.")
