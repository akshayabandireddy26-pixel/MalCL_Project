import json
import random
import numpy as np
import torch
import torch.nn as nn

from pathlib import Path
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cnn_model import MalwareCNN, device

ROOT = Path(__file__).resolve().parent.parent
CL_DIR = ROOT / "continual_learning"
DATA_DIR = CL_DIR / "data"
CONFIG_DIR = CL_DIR / "config"
MODEL_DIR = CL_DIR / "models"
RESULTS_DIR = CL_DIR / "results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.backends.mps.is_available():
    torch.mps.manual_seed(SEED)

EPOCHS = 30
BATCH_SIZE = 128
LEARNING_RATE = 0.0001
NUM_CLASSES = 57

print("Device:", device)

# Load task configuration
with open(CONFIG_DIR / "task_config.json") as f:
    config = json.load(f)

initial_ids = np.array(
    config["tasks"][0]["class_ids"],
    dtype=np.int64
)

# Load prepared data
X_train = np.load(DATA_DIR / "X_train_scaled.npy")
y_train = np.load(DATA_DIR / "y_train.npy")

X_val = np.load(DATA_DIR / "X_val_scaled.npy")
y_val = np.load(DATA_DIR / "y_val.npy")

# Keep only initial-task families
train_mask = np.isin(y_train, initial_ids)
val_mask = np.isin(y_val, initial_ids)

X_train = X_train[train_mask]
y_train = y_train[train_mask]

X_val = X_val[val_mask]
y_val = y_val[val_mask]

print("\nInitial training shape:", X_train.shape)
print("Initial validation shape:", X_val.shape)
print("Initial classes:", len(np.unique(y_train)))

assert len(np.unique(y_train)) == 27
assert set(np.unique(y_train)) == set(initial_ids)
assert set(np.unique(y_val)) == set(initial_ids)

# Convert to tensors
X_train_tensor = torch.tensor(
    X_train, dtype=torch.float32
).unsqueeze(1)

y_train_tensor = torch.tensor(
    y_train, dtype=torch.long
)

X_val_tensor = torch.tensor(
    X_val, dtype=torch.float32
).unsqueeze(1)

y_val_tensor = torch.tensor(
    y_val, dtype=torch.long
)

train_loader = DataLoader(
    TensorDataset(X_train_tensor, y_train_tensor),
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    TensorDataset(X_val_tensor, y_val_tensor),
    batch_size=BATCH_SIZE,
    shuffle=False
)

# Original CNN architecture with 57 output classes
model = MalwareCNN(
    input_features=2381,
    num_classes=NUM_CLASSES
).to(device)

seen_class_mask = torch.zeros(NUM_CLASSES, dtype=torch.bool, device=device)
seen_class_mask[initial_ids] = True

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

best_f1 = -1.0
history = []

checkpoint_path = MODEL_DIR / "initial_cnn_best.pth"

for epoch in range(EPOCHS):

    model.train()
    total_loss = 0.0
    train_preds = []
    train_targets = []

    for features, labels in train_loader:

        features = features.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(features)
        outputs = outputs.masked_fill(~seen_class_mask.unsqueeze(0), -1e9)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        predictions = outputs.argmax(dim=1)

        train_preds.extend(predictions.cpu().numpy())
        train_targets.extend(labels.cpu().numpy())

    train_loss = total_loss / len(train_loader)
    train_acc = accuracy_score(train_targets, train_preds)

    # Validation
    model.eval()
    val_loss_total = 0.0
    val_preds = []
    val_targets = []

    with torch.no_grad():

        for features, labels in val_loader:

            features = features.to(device)
            labels = labels.to(device)

            outputs = model(features)
            outputs = outputs.masked_fill(~seen_class_mask.unsqueeze(0), -1e9)
            loss = criterion(outputs, labels)

            val_loss_total += loss.item()

            predictions = outputs.argmax(dim=1)

            val_preds.extend(predictions.cpu().numpy())
            val_targets.extend(labels.cpu().numpy())

    val_loss = val_loss_total / len(val_loader)

    val_acc = accuracy_score(val_targets, val_preds)

    val_f1 = f1_score(
        val_targets,
        val_preds,
        labels=initial_ids,
        average="macro",
        zero_division=0
    )

    record = {
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "train_accuracy": train_acc,
        "validation_loss": val_loss,
        "validation_accuracy": val_acc,
        "validation_macro_f1": val_f1
    }

    history.append(record)

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} "
        f"Train Acc: {train_acc * 100:.2f}% "
        f"Val Loss: {val_loss:.4f} "
        f"Val Acc: {val_acc * 100:.2f}% "
        f"Val Macro F1: {val_f1:.4f}"
    )

    if val_f1 > best_f1:

        best_f1 = val_f1

        torch.save(
            model.state_dict(),
            checkpoint_path
        )

        print("Best initial CNN checkpoint saved!")

# Save training history
with open(RESULTS_DIR / "initial_cnn_history.json", "w") as f:
    json.dump(history, f, indent=4)

summary = {
    "training_families": 27,
    "training_samples": len(y_train),
    "validation_samples": len(y_val),
    "best_validation_macro_f1": best_f1,
    "best_checkpoint": str(checkpoint_path),
    "epochs": EPOCHS,
    "seed": SEED
}

with open(RESULTS_DIR / "initial_cnn_summary.json", "w") as f:
    json.dump(summary, f, indent=4)

print("\n========== INITIAL CNN COMPLETED ==========")
print("Best validation macro F1:", round(best_f1, 4))
print("Checkpoint:", checkpoint_path)
print("History:", RESULTS_DIR / "initial_cnn_history.json")
