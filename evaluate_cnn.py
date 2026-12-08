
import os
import json
import joblib
import numpy as np
import torch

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

# Load test dataset
X_test = np.load(os.path.join(DATA_DIR, "X_test.npy"))
y_test = np.load(os.path.join(DATA_DIR, "y_test.npy"))

# Load saved scaler
scaler = joblib.load(
    os.path.join(MODEL_DIR, "scaler.pkl")
)

X_test = scaler.transform(X_test).astype(np.float32)

# Convert to tensor
X_test = torch.tensor(X_test).unsqueeze(1).to(device)

# Load model
model = MalwareCNN(
    input_features=2381,
    num_classes=57
).to(device)

model.load_state_dict(
    torch.load(
        os.path.join(MODEL_DIR, "cnn_best.pth"),
        map_location=device
    )
)

model.eval()

# Generate predictions
all_predictions = []

with torch.no_grad():

    for start in range(0, len(X_test), 128):

        batch = X_test[start:start + 128]

        outputs = model(batch)

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )

# Calculate metrics
y_pred = np.array(all_predictions)
np.save("models/cnn_predictions.npy", y_pred)
print("Predictions saved successfully!")

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred, average="macro", zero_division=0
)

recall = recall_score(
    y_test, y_pred, average="macro", zero_division=0
)

f1 = f1_score(
    y_test, y_pred, average="macro", zero_division=0
)

print("\n========== CNN TEST RESULTS ==========")

print(f"Test samples: {len(y_test)}")
print(f"Test accuracy: {accuracy * 100:.2f}%")
print(f"Macro precision: {precision * 100:.2f}%")
print(f"Macro recall: {recall * 100:.2f}%")
print(f"Macro F1-score: {f1 * 100:.2f}%")

print("\nClassification report:")

with open(
    os.path.join(DATA_DIR, "family_mapping.json")
) as file:
    family_mapping = json.load(file)

target_names = [
    family for family, class_id
    in sorted(family_mapping.items(), key=lambda item: item[1])
]

print(
    classification_report(
        y_test,
        y_pred,
        labels=np.arange(57),
        target_names=target_names,
        zero_division=0
    )
)

# Save confusion matrix
cm = confusion_matrix(
    y_test,
    y_pred,
    labels=np.arange(57)
)

np.save(
    os.path.join(MODEL_DIR, "cnn_confusion_matrix.npy"),
    cm
)

print("Confusion matrix saved successfully!")
