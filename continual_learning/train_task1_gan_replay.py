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

from cnn_model import MalwareCNN
from gan.generator import MalwareGenerator

CL = ROOT / "continual_learning"
DATA = CL / "data"
MODELS = CL / "models"
GAN_DIR = MODELS / "gan_initial_27"
RESULTS = CL / "results" / "gan_replay"
RESULTS.mkdir(parents=True, exist_ok=True)

with open(CL / "config" / "task_config.json") as f:
    config = json.load(f)

old_ids = np.array(config["tasks"][0]["class_ids"])
new_ids = np.array(config["tasks"][1]["class_ids"])
seen_ids = np.concatenate([old_ids, new_ids])

SEED = 42
REPLAY_PER_CLASS = 20
EPOCHS = 15
BATCH_SIZE = 128
LR = 0.0001
LATENT_DIM = 128

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)

# Load training and validation data.
X_train = np.load(DATA / "X_train_scaled.npy")
y_train = np.load(DATA / "y_train.npy")
X_val = np.load(DATA / "X_val_scaled.npy")
y_val = np.load(DATA / "y_val.npy")

# Real samples from the newly introduced five families only.
new_mask = np.isin(y_train, new_ids)
X_new = X_train[new_mask]
y_new = y_train[new_mask]

# Validation includes all 32 families seen so far.
val_mask = np.isin(y_val, seen_ids)
X_seen_val = X_val[val_mask]
y_seen_val = y_val[val_mask]

# Load GAN trained only on the initial 27 families.
gan_checkpoint = torch.load(
    GAN_DIR / "gan_initial_27_final.pth",
    map_location=device,
    weights_only=True
)

generator = MalwareGenerator(
    latent_dim=gan_checkpoint["latent_dim"],
    num_classes=gan_checkpoint["num_classes"],
    output_dim=gan_checkpoint["input_dim"]
).to(device)

generator.load_state_dict(gan_checkpoint["generator_state_dict"])
generator.eval()

# Generate a small replay set for the original 27 families.
replay_features = []
replay_labels = []

with torch.no_grad():
    for class_id in old_ids:
        labels = torch.full(
            (REPLAY_PER_CLASS,), int(class_id), device=device
        )
        noise = torch.randn(
            REPLAY_PER_CLASS, LATENT_DIM, device=device
        )
        generated = generator(noise, labels)

        replay_features.append(generated.cpu().numpy())
        replay_labels.extend([int(class_id)] * REPLAY_PER_CLASS)

X_replay = np.concatenate(replay_features)
y_replay = np.array(replay_labels)

# Combine new real samples with old generated replay samples.
X_combined = np.concatenate([X_new, X_replay])
y_combined = np.concatenate([y_new, y_replay])

print("Device:", device)
print("New real samples:", len(y_new))
print("Generated replay samples:", len(y_replay))
print("Total training samples:", len(y_combined))

train_loader = DataLoader(
    TensorDataset(
        torch.tensor(X_combined, dtype=torch.float32).unsqueeze(1),
        torch.tensor(y_combined, dtype=torch.long)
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

# Start from the same initial CNN checkpoint as the no-replay experiment.
model = MalwareCNN(input_features=2381, num_classes=57).to(device)
model.load_state_dict(torch.load(
    MODELS / "initial_cnn_best.pth",
    map_location=device,
    weights_only=True
))

seen_mask = torch.zeros(57, dtype=torch.bool, device=device)
seen_mask[seen_ids] = True

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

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
        "overall_accuracy": float(accuracy_score(targets, predictions)),
        "overall_macro_f1": float(f1_score(
            targets, predictions, labels=seen_ids,
            average="macro", zero_division=0
        )),
        "old_accuracy": float(accuracy_score(
            targets[old_mask], predictions[old_mask]
        )),
        "old_macro_f1": float(f1_score(
            targets[old_mask], predictions[old_mask],
            labels=old_ids, average="macro", zero_division=0
        )),
        "new_accuracy": float(accuracy_score(
            targets[new_mask], predictions[new_mask]
        )),
        "new_macro_f1": float(f1_score(
            targets[new_mask], predictions[new_mask],
            labels=new_ids, average="macro", zero_division=0
        ))
    }

best_f1 = -1
history = []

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
    record = {
        "epoch": epoch + 1,
        "train_loss": total_loss / len(train_loader),
        **metrics
    }
    history.append(record)

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Loss: {record['train_loss']:.4f} | "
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
            MODELS / "task1_gan_replay_best.pth"
        )

torch.save(
    model.state_dict(),
    MODELS / "task1_gan_replay_final.pth"
)

with open(RESULTS / "task1_gan_replay_history.json", "w") as f:
    json.dump(history, f, indent=4)

print("\n========== TASK 1 GAN REPLAY COMPLETE ==========")
print("Real new samples:", len(y_new))
print("Generated replay samples:", len(y_replay))
print("Best overall macro F1:", round(best_f1, 4))
print("Best checkpoint:", MODELS / "task1_gan_replay_best.pth")
