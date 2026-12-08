

import os
import joblib
import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score

from cnn_model import MalwareCNN, device

# Configuration
DATA_DIR = "data/processed"
MODEL_DIR = "models"

EPOCHS = 30
BATCH_SIZE = 128
LEARNING_RATE = 0.0001

os.makedirs(MODEL_DIR, exist_ok=True)

print("Using device:", device)

# Load dataset
X = np.load(os.path.join(DATA_DIR, "X_train.npy"))
y = np.load(os.path.join(DATA_DIR, "y_train.npy"))

print("Dataset shape:", X.shape)
print("Number of classes:", len(np.unique(y)))

# Stratified training-validation split
X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Feature scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train).astype(np.float32)
X_val = scaler.transform(X_val).astype(np.float32)

# Convert to tensors
X_train = torch.tensor(X_train).unsqueeze(1)
y_train = torch.tensor(y_train, dtype=torch.long)

X_val = torch.tensor(X_val).unsqueeze(1)
y_val = torch.tensor(y_val, dtype=torch.long)

train_dataset = TensorDataset(X_train, y_train)
val_dataset = TensorDataset(X_val, y_val)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

# Create CNN
model = MalwareCNN(
    input_features=2381,
    num_classes=57
).to(device)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

best_f1 = 0.0

# Training
for epoch in range(EPOCHS):

    model.train()

    train_loss = 0.0
    train_predictions = []
    train_targets = []

    for features, labels in train_loader:

        features = features.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(features)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        train_loss += loss.item()

        predictions = torch.argmax(outputs, dim=1)

        train_predictions.extend(predictions.cpu().numpy())
        train_targets.extend(labels.cpu().numpy())

    train_accuracy = accuracy_score(
        train_targets, train_predictions
    )

    train_loss /= len(train_loader)

    # Validation
    model.eval()

    val_loss = 0.0
    val_predictions = []
    val_targets = []

    with torch.no_grad():

        for features, labels in val_loader:

            features = features.to(device)
            labels = labels.to(device)

            outputs = model(features)
            loss = criterion(outputs, labels)

            val_loss += loss.item()

            predictions = torch.argmax(outputs, dim=1)

            val_predictions.extend(predictions.cpu().numpy())
            val_targets.extend(labels.cpu().numpy())

    val_accuracy = accuracy_score(
        val_targets, val_predictions
    )

    val_f1 = f1_score(
        val_targets,
        val_predictions,
        average="macro",
        zero_division=0
    )

    val_loss /= len(val_loader)

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} "
        f"Train Acc: {train_accuracy * 100:.2f}% "
        f"Val Loss: {val_loss:.4f} "
        f"Val Acc: {val_accuracy * 100:.2f}% "
        f"Val Macro F1: {val_f1:.4f}"
    )

    # Save best model based on macro F1
    if val_f1 > best_f1:

        best_f1 = val_f1

        torch.save(
            model.state_dict(),
            os.path.join(MODEL_DIR, "cnn_best.pth")
        )

        print("Best model saved!")

# Save scaler
joblib.dump(
    scaler,
    os.path.join(MODEL_DIR, "scaler.pkl")
)

print("\nCNN training completed!")
print("Best validation macro F1:", round(best_f1, 4))
print("Model saved in:", MODEL_DIR)
