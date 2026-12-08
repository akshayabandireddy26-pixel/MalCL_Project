import json
import numpy as np
import pandas as pd
import torch

from pathlib import Path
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
RESULT_DIR = ROOT / "results" / "gan_comparison"

CNN_PATH = MODEL_DIR / "cnn_best.pth"

GAN_PATHS = {
    "GAN_v1": MODEL_DIR / "gan" / "gan_final.pth",
    "GAN_v2": MODEL_DIR / "gan_v2" / "gan_v2_final.pth"
}

NUM_CLASSES = 57
SAMPLES_PER_CLASS = 100
BATCH_SIZE = 256
SEED = 123

RESULT_DIR.mkdir(parents=True, exist_ok=True)

device = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)

print("Evaluation device:", device)


# ==========================================
# REPRODUCIBILITY
# ==========================================

np.random.seed(SEED)
torch.manual_seed(SEED)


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
# LOAD VALIDATION DATA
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

print("Validation samples:", len(val_idx))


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
# LOAD BOTH GENERATORS
# ==========================================

generators = {}
checkpoints = {}

for model_name, path in GAN_PATHS.items():

    print(f"\nLoading {model_name}...")

    if not path.exists():
        raise FileNotFoundError(path)

    checkpoint = torch.load(
        path,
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

    generators[model_name] = generator
    checkpoints[model_name] = checkpoint

    print(
        model_name,
        "loaded. Epoch:",
        checkpoint["epoch"]
    )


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
# METRICS FUNCTION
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


# ==========================================
# GENERATE IDENTICAL LATENT INPUTS
# ==========================================

print("\nGenerating samples for both GANs...")

generated_data = {
    name: [] for name in generators
}

generated_labels = []

with torch.no_grad():

    for class_id in class_ids:

        # Reset seed so both models receive
        # identical latent vectors for this class.
        torch.manual_seed(SEED + class_id)

        noise = torch.randn(
            SAMPLES_PER_CLASS,
            128,
            device=device
        )

        labels = torch.full(
            (SAMPLES_PER_CLASS,),
            class_id,
            dtype=torch.long,
            device=device
        )

        for model_name, generator in generators.items():

            fake_batches = []

            for start in range(
                0, SAMPLES_PER_CLASS, BATCH_SIZE
            ):

                end = min(
                    start + BATCH_SIZE,
                    SAMPLES_PER_CLASS
                )

                fake = generator(
                    noise[start:end],
                    labels[start:end]
                )

                fake_batches.append(fake.cpu().numpy())

            fake_class = np.concatenate(
                fake_batches,
                axis=0
            )

            if not np.isfinite(fake_class).all():
                raise ValueError(
                    f"{model_name} generated invalid values "
                    f"for class {class_id}"
                )

            generated_data[model_name].append(fake_class)

        generated_labels.extend(
            [class_id] * SAMPLES_PER_CLASS
        )

        print(
            f"Family {class_id + 1}/{NUM_CLASSES}: "
            f"{family_names[class_id]} completed."
        )


y_fake = np.asarray(generated_labels, dtype=np.int64)

for model_name in generators:

    generated_data[model_name] = np.concatenate(
        generated_data[model_name],
        axis=0
    ).astype(np.float32)

    print(
        model_name,
        "generated shape:",
        generated_data[model_name].shape
    )


# ==========================================
# EVALUATE REAL VALIDATION DATA
# ==========================================

print("\nEvaluating real validation samples...")

# This is the same validation split used by the CNN.
# No GAN training or tuning is performed on this data.
X_val = np.asarray(
    X[val_idx],
    dtype=np.float32
)

# The original CNN was trained with the saved scaler.
import joblib

scaler = joblib.load(MODEL_DIR / "scaler.pkl")

X_val = scaler.transform(X_val).astype(np.float32)

y_val = y[val_idx]

real_predictions, real_confidence = predict_cnn(X_val)

real_metrics = calculate_metrics(
    y_val,
    real_predictions
)


# ==========================================
# EVALUATE BOTH GENERATED DATASETS
# ==========================================

all_metrics = {}
all_predictions = {}
all_confidences = {}
class_reports = {}

for model_name, fake_features in generated_data.items():

    print(f"\nEvaluating {model_name} generated samples...")

    predictions, confidence = predict_cnn(fake_features)

    metrics = calculate_metrics(
        y_fake,
        predictions
    )

    all_metrics[model_name] = metrics
    all_predictions[model_name] = predictions
    all_confidences[model_name] = confidence

    report = classification_report(
        y_fake,
        predictions,
        labels=class_ids,
        target_names=family_names,
        output_dict=True,
        zero_division=0
    )

    class_reports[model_name] = report

    print("\n", model_name)

    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

    print(
        "Average confidence:",
        round(float(confidence.mean()), 4)
    )


# ==========================================
# FAMILY-WISE COMPARISON
# ==========================================

rows = []

for family in family_names:

    f1_v1 = class_reports["GAN_v1"][family]["f1-score"]
    f1_v2 = class_reports["GAN_v2"][family]["f1-score"]

    precision_v1 = class_reports["GAN_v1"][family]["precision"]
    precision_v2 = class_reports["GAN_v2"][family]["precision"]

    recall_v1 = class_reports["GAN_v1"][family]["recall"]
    recall_v2 = class_reports["GAN_v2"][family]["recall"]

    rows.append({
        "family": family,
        "GAN_v1_precision": precision_v1,
        "GAN_v2_precision": precision_v2,
        "GAN_v1_recall": recall_v1,
        "GAN_v2_recall": recall_v2,
        "GAN_v1_f1": f1_v1,
        "GAN_v2_f1": f1_v2,
        "f1_improvement": f1_v2 - f1_v1
    })

class_df = pd.DataFrame(rows)

class_df.to_csv(
    RESULT_DIR / "cnn_family_wise_comparison.csv",
    index=False
)


# ==========================================
# SAVE OVERALL COMPARISON
# ==========================================

overall_rows = []

for model_name, metrics in all_metrics.items():

    overall_rows.append({
        "model": model_name,
        **metrics,
        "average_confidence": float(
            all_confidences[model_name].mean()
        )
    })

overall_df = pd.DataFrame(overall_rows)

overall_df.to_csv(
    RESULT_DIR / "cnn_overall_comparison.csv",
    index=False
)


# ==========================================
# SAVE CONFUSION MATRICES AND PREDICTIONS
# ==========================================

for model_name in generators:

    np.save(
        RESULT_DIR / f"{model_name}_confusion_matrix.npy",
        confusion_matrix(
            y_fake,
            all_predictions[model_name],
            labels=class_ids
        )
    )

    np.save(
        RESULT_DIR / f"{model_name}_predictions.npy",
        all_predictions[model_name]
    )


np.save(
    RESULT_DIR / "generated_true_labels.npy",
    y_fake
)


# ==========================================
# SAVE SUMMARY
# ==========================================

summary = {
    "samples_per_class": SAMPLES_PER_CLASS,
    "num_classes": NUM_CLASSES,
    "total_generated_samples": int(len(y_fake)),
    "real_validation_metrics": real_metrics,
    "generated_metrics": all_metrics,
    "average_confidence": {
        name: float(all_confidences[name].mean())
        for name in generators
    },
    "f1_difference_v2_minus_v1": float(
        all_metrics["GAN_v2"]["macro_f1"]
        - all_metrics["GAN_v1"]["macro_f1"]
    )
}

with open(
    RESULT_DIR / "cnn_comparison_summary.json",
    "w"
) as file:

    json.dump(summary, file, indent=4)


# ==========================================
# DISPLAY RESULTS
# ==========================================

print("\n==========================================")
print("REAL CNN VALIDATION RESULTS")
print("==========================================")

for metric, value in real_metrics.items():
    print(f"{metric}: {value:.4f}")


print("\n==========================================")
print("GAN V1 VS GAN V2 CNN COMPARISON")
print("==========================================")

print(overall_df.to_string(index=False))


print("\n==========================================")
print("FAMILY-WISE F1 IMPROVEMENT")
print("==========================================")

print(
    class_df.sort_values(
        "f1_improvement",
        ascending=False
    ).head(15).to_string(index=False)
)


print("\n==========================================")
print("FAMILIES WITH LARGEST F1 DECLINE")
print("==========================================")

print(
    class_df.sort_values(
        "f1_improvement"
    ).head(15).to_string(index=False)
)


print("\n==========================================")
print("EVALUATION COMPLETED")
print("==========================================")

print("Results folder:", RESULT_DIR)
print("Overall comparison: cnn_overall_comparison.csv")
print("Family comparison: cnn_family_wise_comparison.csv")
print("Summary: cnn_comparison_summary.json")

