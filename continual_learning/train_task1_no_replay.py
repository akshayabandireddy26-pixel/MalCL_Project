import sys
import json
import random
import numpy as np
import torch
import torch.nn as nn

from pathlib import Path
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cnn_model import MalwareCNN, device

CL = ROOT / "continual_learning"
DATA = CL / "data"
CONFIG = CL / "config"
MODELS = CL / "models"
RESULTS = CL / "results"

with open(CONFIG / "task_config.json") as f:
    config = json.load(f)

old_ids = np.array(config["tasks"][0]["class_ids"])
new_ids = np.array(config["tasks"][1]["class_ids"])
seen_ids = np.concatenate([old_ids, new_ids])

SEED = 42
EPOCHS = 15
BATCH_SIZE = 128
LR = 0.0001

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

print("Device:", device)
print("Old families:", len(old_ids))
print("New families:", len(new_ids))
print("Total known families:", len(seen_ids))

X_train = np.load(DATA / "X_train_scaled.npy")
y_train = np.load(DATA / "y_train.npy")
X_val = np.load(DATA / "X_val_scaled.npy")
y_val = np.load(DATA / "y_val.npy")

# Train ONLY on the five newly introduced families.
train_mask = np.isin(y_train, new_ids)
X_new = X_train[train_mask]
y_new = y_train[train_mask]

# Evaluate on all 32 families introduced so far.
val_mask = np.isin(y_val, seen_ids)
X_seen_val = X_val[val_mask]
y_seen_val = y_val[val_mask]

train_loader = DataLoader(
    TensorDataset(
        torch.tensor(X_new, dtype=torch.float32).unsqueeze(1),
        torch.tensor(y_new, dtype=torch.long)
    ),
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    TensorDataset(
        torch.tensor(X_seen_val, dtype=torch.float32).unsqueeze(1),
        torch.tensor(y_seen_val, dtype=torch.long)
    ),
    batch_size=BATCH_SIZE,
    shuffle=False
)

# Start from the saved initial 27-family CNN.
model = MalwareCNN(input_features=2381, num_classes=57).to(device)

checkpoint = MODELS / "initial_cnn_best.pth"
model.load_state_dict(
    torch.load(checkpoint, map_location=device, weights_only=True)
)

# Mask families not introduced yet.
seen_mask = torch.zeros(57, dtype=torch.bool, device=device)
seen_mask[seen_ids] = True

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

best_f1 = -1.0
history = []

def evaluate():
    model.eval()
    predictions, targets = [], []

    with torch.no_grad():
        for features, labels in val_loader:
            features = features.to(device)
            outputs = model(features)
            outputs = outputs.masked_fill(~seen_mask.unsqueeze(0), -1e9)

            predictions.extend(outputs.argmax(1).cpu().numpy())
            targets.extend(labels.numpy())

    predictions = np.array(predictions)
    targets = np.array(targets)

    old_mask = np.isin(targets, old_ids)
    new_mask = np.isin(targets, new_ids)

    return {
        "overall_accuracy": accuracy_score(targets, predictions),
        "overall_macro_f1": f1_score(
            targets, predictions, labels=seen_ids,
            average="macro", zero_division=0
        ),
        "old_accuracy": accuracy_score(
            targets[old_mask], predictions[old_mask]
        ),
        "old_macro_f1": f1_score(
            targets[old_mask], predictions[old_mask],
            labels=old_ids, average="macro", zero_division=0
        ),
        "new_accuracy": accuracy_score(
            targets[new_mask], predictions[new_mask]
        ),
        "new_macro_f1": f1_score(
            targets[new_mask], predictions[new_mask],
            labels=new_ids, average="macro", zero_division=0
        )
    }

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0.0

    for features, labels in train_loader:
        features = features.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(features)
        outputs = outputs.masked_fill(~seen_mask.unsqueeze(0), -1e9)

        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    metrics = evaluate()
    train_loss = total_loss / len(train_loader)

    record = {
        "epoch": epoch + 1,
        "train_loss": train_loss,
        **metrics
    }
    history.append(record)

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Loss: {train_loss:.4f} | "
        f"Overall Acc: {metrics['overall_accuracy']:.4f} | "
        f"Overall F1: {metrics['overall_macro_f1']:.4f} | "
        f"Old Acc: {metrics['old_accuracy']:.4f} | "
        f"Old F1: {metrics['old_macro_f1']:.4f} | "
        f"New Acc: {metrics['new_accuracy']:.4f} | "
        f"New F1: {metrics['new_macro_f1']:.4f}"
    )

    if metrics["overall_macro_f1"] > best_f1:
        best_f1 = metrics["overall_macro_f1"]
        torch.save(
            model.state_dict(),
            MODELS / "task1_no_replay_best.pth"
        )

# Also preserve the final-epoch checkpoint.
torch.save(
    model.state_dict(),
    MODELS / "task1_no_replay_final.pth"
)

with open(RESULTS / "task1_no_replay_history.json", "w") as f:
    json.dump(history, f, indent=4)

print("\n========== TASK 1 NO-REPLAY COMPLETE ==========")
print("Training samples:", len(y_new))
print("Validation samples:", len(y_seen_val))
print("Best overall macro F1:", round(best_f1, 4))
print("Best checkpoint:", MODELS / "task1_no_replay_best.pth")
print("Final checkpoint:", MODELS / "task1_no_replay_final.pth")
