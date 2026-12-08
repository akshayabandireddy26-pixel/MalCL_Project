
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)

from cnn_model import MalwareCNN
from gan.generator import MalwareGenerator


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent

DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
GAN_DIR = MODEL_DIR / "gan"
RESULT_DIR = ROOT / "results" / "gan"

CNN_PATH = MODEL_DIR / "cnn_best.pth"
GAN_PATH = GAN_DIR / "gan_final.pth"
SCALER_PATH = MODEL_DIR / "scaler.pkl"

NUM_CLASSES = 57
SAMPLES_PER_CLASS = 100
BATCH_SIZE = 256

RESULT_DIR.mkdir(parents=True, exist_ok=True)

if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

print("Evaluation device:", device)


# ==========================================
# LOAD FAMILY MAPPING
# ==========================================

with open(DATA_DIR / "family_mapping.json") as f:
    family_mapping = json.load(f)

id_to_family = {
    int(class_id): family
    for family, class_id in family_mapping.items()
}

class_ids = list(range(NUM_CLASSES))
family_names = [id_to_family[i] for i in class_ids]


# ==========================================
# LOAD DATA AND RECREATE SPLIT
# ==========================================

print("\nLoading validation data...")

X = np.load(DATA_DIR / "X_train.npy", mmap_mode="r")
y = np.load(DATA_DIR / "y_train.npy")

indices = np.arange(len(y))

train_idx, val_idx = train_test_split(
    indices,
    test_size=0.2,
    random_state=42,
    stratify=y
)

scaler = joblib.load(SCALER_PATH)

X_val = scaler.transform(
    np.asarray(X[val_idx], dtype=np.float32)
).astype(np.float32)

y_val = y[val_idx]

print("Validation samples:", len(X_val))
print("Validation features:", X_val.shape[1])


# ==========================================
# LOAD ORIGINAL CNN
# ==========================================

print("\nLoading original CNN...")

cnn = MalwareCNN(
    input_features=2381,
    num_classes=NUM_CLASSES
).to(device)

cnn_state = torch.load(
    CNN_PATH,
    map_location=device,
    weights_only=True
)

cnn.load_state_dict(cnn_state)
cnn.eval()

print("Original CNN loaded successfully.")


# ==========================================
# LOAD TRAINED GENERATOR
# ==========================================

print("\nLoading trained GAN...")

checkpoint = torch.load(
    GAN_PATH,
    map_location=device,
    weights_only=False
)

generator = MalwareGenerator(
    latent_dim=checkpoint["latent_dim"],
    num_classes=checkpoint["num_classes"],
    output_dim=checkpoint["input_dim"]
).to(device)

generator.load_state_dict(checkpoint["generator"])
generator.eval()

print("GAN generator loaded.")
print("GAN checkpoint epoch:", checkpoint["epoch"])


# ==========================================
# GENERATE SYNTHETIC SAMPLES
# ==========================================

print("\nGenerating synthetic samples...")

generated_features = []
generated_labels = []

with torch.no_grad():

    for class_id in class_ids:

        remaining = SAMPLES_PER_CLASS
        class_batches = []

        while remaining > 0:

            current_batch = min(BATCH_SIZE, remaining)

            noise = torch.randn(
                current_batch,
                checkpoint["latent_dim"],
                device=device
            )

            labels = torch.full(
                (current_batch,),
                class_id,
                dtype=torch.long,
                device=device
            )

            fake = generator(noise, labels)

            class_batches.append(fake.cpu().numpy())

            remaining -= current_batch

        class_samples = np.concatenate(class_batches, axis=0)

        generated_features.append(class_samples)
        generated_labels.extend(
            [class_id] * SAMPLES_PER_CLASS
        )

        print(
            f"Generated {class_id + 1}/{NUM_CLASSES}: "
            f"{family_names[class_id]}"
        )


X_fake = np.concatenate(generated_features, axis=0).astype(
    np.float32
)

y_fake = np.asarray(generated_labels, dtype=np.int64)

print("\nGenerated dataset:", X_fake.shape)


# ==========================================
# CNN PREDICTION FUNCTION
# ==========================================

def predict_cnn(features):

    predictions = []
    confidences = []

    with torch.no_grad():

        for start in range(0, len(features), BATCH_SIZE):

            batch = features[start:start + BATCH_SIZE]

            inputs = torch.from_numpy(
                np.asarray(batch, dtype=np.float32)
            ).unsqueeze(1).to(device)

            logits = cnn(inputs)

            probabilities = torch.softmax(logits, dim=1)

            confidence, predicted = probabilities.max(dim=1)

            predictions.extend(predicted.cpu().numpy())
            confidences.extend(confidence.cpu().numpy())

    return (
        np.asarray(predictions),
        np.asarray(confidences)
    )


# ==========================================
# EVALUATE REAL VALIDATION DATA
# ==========================================

print("\nEvaluating real validation samples...")

real_predictions, real_confidence = predict_cnn(X_val)


# ==========================================
# EVALUATE GENERATED SAMPLES
# ==========================================

print("\nEvaluating generated samples...")

fake_predictions, fake_confidence = predict_cnn(X_fake)


# ==========================================
# METRICS
# ==========================================

def calculate_metrics(true_labels, predicted_labels):

    accuracy = accuracy_score(
        true_labels,
        predicted_labels
    )

    precision, recall, f1, _ = precision_recall_fscore_support(
        true_labels,
        predicted_labels,
        labels=class_ids,
        average="macro",
        zero_division=0
    )

    return {
        "accuracy": float(accuracy),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1)
    }


real_metrics = calculate_metrics(y_val, real_predictions)

fake_metrics = calculate_metrics(y_fake, fake_predictions)


# ==========================================
# PRINT RESULTS
# ==========================================

print("\n==========================================")
print("REAL VALIDATION CNN RESULTS")
print("==========================================")

for metric, value in real_metrics.items():
    print(f"{metric}: {value:.4f}")

print("Average confidence:", round(float(real_confidence.mean()), 4))


print("\n==========================================")
print("GENERATED SAMPLE CNN RESULTS")
print("==========================================")

for metric, value in fake_metrics.items():
    print(f"{metric}: {value:.4f}")

print("Average confidence:", round(float(fake_confidence.mean()), 4))


# ==========================================
# CLASS-WISE REPORTS
# ==========================================

real_report = classification_report(
    y_val,
    real_predictions,
    labels=class_ids,
    target_names=family_names,
    output_dict=True,
    zero_division=0
)

fake_report = classification_report(
    y_fake,
    fake_predictions,
    labels=class_ids,
    target_names=family_names,
    output_dict=True,
    zero_division=0
)

real_df = pd.DataFrame([
    {
        "family": name,
        "precision": real_report[name]["precision"],
        "recall": real_report[name]["recall"],
        "f1_score": real_report[name]["f1-score"],
        "support": real_report[name]["support"]
    }
    for name in family_names
])

fake_df = pd.DataFrame([
    {
        "family": name,
        "precision": fake_report[name]["precision"],
        "recall": fake_report[name]["recall"],
        "f1_score": fake_report[name]["f1-score"],
        "support": fake_report[name]["support"]
    }
    for name in family_names
])

real_df.to_csv(
    RESULT_DIR / "cnn_real_validation_report.csv",
    index=False
)

fake_df.to_csv(
    RESULT_DIR / "cnn_generated_samples_report.csv",
    index=False
)


# ==========================================
# SAVE CONFUSION MATRIX AND PREDICTIONS
# ==========================================

np.save(
    RESULT_DIR / "gan_cnn_confusion_matrix.npy",
    confusion_matrix(y_fake, fake_predictions, labels=class_ids)
)

np.save(
    RESULT_DIR / "gan_cnn_predictions.npy",
    fake_predictions
)

np.save(
    RESULT_DIR / "gan_cnn_true_labels.npy",
    y_fake
)


# ==========================================
# SAVE SUMMARY
# ==========================================

summary = {
    "checkpoint_epoch": int(checkpoint["epoch"]),
    "generated_samples": int(len(X_fake)),
    "num_classes": NUM_CLASSES,
    "real_validation_metrics": real_metrics,
    "generated_sample_metrics": fake_metrics,
    "real_average_confidence": float(real_confidence.mean()),
    "generated_average_confidence": float(fake_confidence.mean())
}

with open(
    RESULT_DIR / "cnn_gan_evaluation_summary.json",
    "w"
) as f:
    json.dump(summary, f, indent=4)


print("\n==========================================")
print("CNN-GAN EVALUATION COMPLETED")
print("==========================================")

print("Results saved in:", RESULT_DIR)
print("Real validation report: cnn_real_validation_report.csv")
print("Generated report: cnn_generated_samples_report.csv")
print("Summary: cnn_gan_evaluation_summary.json")
