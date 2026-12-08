import os
import json
import joblib
import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from cnn_model import MalwareCNN, device

DATA_DIR = "data/processed"
MODEL_DIR = "models"

EPOCHS = 30
BATCH_SIZE = 128
LEARNING_RATE = 0.0001

os.makedirs(MODEL_DIR, exist_ok=True)

print("Using device:", device)

# Load separate binary datasets
X = np.load(os.path.join(DATA_DIR, "X_binary_train.npy"))
y = np.load(os.path.join(DATA_DIR, "y_binary_train.npy"))

X_test = np.load(os.path.join(DATA_DIR, "X_binary_test.npy"))
y_test = np.load(os.path.join(DATA_DIR, "y_binary_test.npy"))

print("Training dataset:", X.shape)
print("Training labels:", np.unique(y, return_counts=True))
print("Testing dataset:", X_test.shape)
print("Testing labels:", np.unique(y_test, return_counts=True))

# Split training data into training and validation
X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Fit scaler only on training split
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train).astype(np.float32)
X_val = scaler.transform(X_val).astype(np.float32)
X_test_scaled = scaler.transform(X_test).astype(np.float32)

# Convert to tensors
X_train = torch.tensor(X_train).unsqueeze(1)
y_train = torch.tensor(y_train, dtype=torch.long)

X_val = torch.tensor(X_val).unsqueeze(1)
y_val = torch.tensor(y_val, dtype=torch.long)

X_test_tensor = torch.tensor(X_test_scaled).unsqueeze(1)
y_test_tensor = torch.tensor(y_test, dtype=torch.long)

train_loader = DataLoader(
    TensorDataset(X_train, y_train),
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    TensorDataset(X_val, y_val),
    batch_size=BATCH_SIZE,
    shuffle=False
)

# Separate two-class CNN
model = MalwareCNN(
    input_features=2381,
    num_classes=2
).to(device)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

best_f1 = -1.0
best_model_path = os.path.join(
    MODEL_DIR,
    "binary_cnn_best.pth"
)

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

    train_loss /= len(train_loader)

    train_accuracy = accuracy_score(
        train_targets,
        train_predictions
    )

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

    val_loss /= len(val_loader)

    val_accuracy = accuracy_score(
        val_targets,
        val_predictions
    )

    val_f1 = f1_score(
        val_targets,
        val_predictions,
        average="macro",
        zero_division=0
    )

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} "
        f"Train Acc: {train_accuracy * 100:.2f}% "
        f"Val Loss: {val_loss:.4f} "
        f"Val Acc: {val_accuracy * 100:.2f}% "
        f"Val Macro F1: {val_f1:.4f}"
    )

    if val_f1 > best_f1:

        best_f1 = val_f1

        torch.save(model.state_dict(), best_model_path)

        print("Best binary model saved!")

# Save the scaler belonging to this model
joblib.dump(
    scaler,
    os.path.join(MODEL_DIR, "binary_scaler.pkl")
)

# Load best model for final test evaluation
model.load_state_dict(
    torch.load(best_model_path, map_location=device)
)
model.eval()

test_predictions = []
test_probabilities = []

test_loader = DataLoader(
    TensorDataset(X_test_tensor, y_test_tensor),
    batch_size=BATCH_SIZE,
    shuffle=False
)

with torch.no_grad():

    for features, labels in test_loader:

        features = features.to(device)

        outputs = model(features)
        probabilities = torch.softmax(outputs, dim=1)

        predictions = torch.argmax(probabilities, dim=1)

        test_predictions.extend(predictions.cpu().numpy())
        test_probabilities.extend(probabilities.cpu().numpy())

# Final test metrics
accuracy = accuracy_score(y_test, test_predictions)

precision = precision_score(
    y_test,
    test_predictions,
    zero_division=0
)

recall = recall_score(
    y_test,
    test_predictions,
    zero_division=0
)

macro_f1 = f1_score(
    y_test,
    test_predictions,
    average="macro",
    zero_division=0
)

matrix = confusion_matrix(y_test, test_predictions)

print("\n========== BINARY CNN TEST RESULTS ==========")
print("Test samples:", len(y_test))
print(f"Test accuracy: {accuracy * 100:.2f}%")
print(f"Malicious precision: {precision * 100:.2f}%")
print(f"Malicious recall: {recall * 100:.2f}%")
print(f"Macro F1-score: {macro_f1 * 100:.2f}%")

print("\nClassification report:")
print(
    classification_report(
        y_test,
        test_predictions,
        target_names=["Benign", "Malicious"],
        zero_division=0
    )
)

print("Confusion matrix:")
print(matrix)

np.save(
    os.path.join(MODEL_DIR, "binary_predictions.npy"),
    np.asarray(test_predictions)
)

np.save(
    os.path.join(MODEL_DIR, "binary_confusion_matrix.npy"),
    matrix
)

with open(
    os.path.join(MODEL_DIR, "binary_metrics.json"),
    "w"
) as f:
    json.dump({
        "test_samples": int(len(y_test)),
        "accuracy": float(accuracy),
        "malicious_precision": float(precision),
        "malicious_recall": float(recall),
        "macro_f1": float(macro_f1),
        "confusion_matrix": matrix.tolist(),
        "best_validation_macro_f1": float(best_f1)
    }, f, indent=4)

print("\nBinary CNN training and evaluation completed!")
print("Model:", best_model_path)
print("Scaler: models/binary_scaler.pkl")
print("Metrics: models/binary_metrics.json")
