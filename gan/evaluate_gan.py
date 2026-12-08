
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from gan.generator import MalwareGenerator


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent

DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models" / "gan"
RESULT_DIR = ROOT / "results" / "gan"

CHECKPOINT_PATH = MODEL_DIR / "gan_final.pth"
SCALER_PATH = ROOT / "models" / "scaler.pkl"

NUM_CLASSES = 57
SAMPLES_PER_CLASS = 100
BATCH_SIZE = 128

RESULT_DIR.mkdir(parents=True, exist_ok=True)

device = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)

print("Evaluation device:", device)


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("\nLoading dataset...")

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

print("Training samples:", len(train_idx))
print("Validation samples:", len(val_idx))


# --------------------------------------------------
# PREPARE VALIDATION DATA
# --------------------------------------------------

print("\nScaling validation data...")

X_val = scaler.transform(
    np.asarray(X[val_idx], dtype=np.float32)
).astype(np.float32)

y_val = y[val_idx]

print("Validation shape:", X_val.shape)


# --------------------------------------------------
# LOAD TRAINED GENERATOR
# --------------------------------------------------

print("\nLoading GAN checkpoint...")

checkpoint = torch.load(
    CHECKPOINT_PATH,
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

print("Generator loaded successfully.")
print("Checkpoint epoch:", checkpoint["epoch"])


# --------------------------------------------------
# GENERATE SAMPLES
# --------------------------------------------------

print("\nGenerating synthetic malware features...")

generated_features = []
generated_labels = []

with torch.no_grad():

    for class_id in range(NUM_CLASSES):

        class_samples = []

        remaining = SAMPLES_PER_CLASS

        while remaining > 0:

            batch_size = min(BATCH_SIZE, remaining)

            noise = torch.randn(
                batch_size,
                checkpoint["latent_dim"],
                device=device
            )

            labels = torch.full(
                (batch_size,),
                class_id,
                dtype=torch.long,
                device=device
            )

            fake = generator(noise, labels)

            class_samples.append(fake.cpu().numpy())

            remaining -= batch_size

        class_samples = np.concatenate(class_samples, axis=0)

        generated_features.append(class_samples)

        generated_labels.extend(
            [class_id] * SAMPLES_PER_CLASS
        )

        print(
            f"Family {class_id + 1}/{NUM_CLASSES} generated."
        )


generated_features = np.concatenate(
    generated_features,
    axis=0
)

generated_labels = np.asarray(generated_labels)

print("\nGenerated shape:", generated_features.shape)


# --------------------------------------------------
# BASIC NUMERICAL CHECKS
# --------------------------------------------------

print("\n========== NUMERICAL CHECKS ==========")

finite_count = np.isfinite(generated_features).sum()
total_count = generated_features.size

nan_count = np.isnan(generated_features).sum()
inf_count = np.isinf(generated_features).sum()

print("Total generated values:", total_count)
print("Finite values:", finite_count)
print("NaN values:", nan_count)
print("Infinite values:", inf_count)

if finite_count != total_count:
    raise ValueError(
        "Generated data contains NaN or infinite values."
    )


# --------------------------------------------------
# COMPARE GENERATED AND REAL DISTRIBUTIONS
# --------------------------------------------------

print("\n========== DISTRIBUTION COMPARISON ==========")

overall_generated_mean = np.mean(generated_features)
overall_real_mean = np.mean(X_val)

overall_generated_std = np.mean(
    np.std(generated_features, axis=0)
)

overall_real_std = np.mean(
    np.std(X_val, axis=0)
)

print("Generated overall mean:", overall_generated_mean)
print("Real validation overall mean:", overall_real_mean)

print("Generated average feature std:", overall_generated_std)
print("Real average feature std:", overall_real_std)

mean_difference = np.mean(
    np.abs(
        np.mean(generated_features, axis=0)
        - np.mean(X_val, axis=0)
    )
)

std_difference = np.mean(
    np.abs(
        np.std(generated_features, axis=0)
        - np.std(X_val, axis=0)
    )
)

print("Mean absolute feature-mean difference:", mean_difference)
print("Mean absolute feature-std difference:", std_difference)

diversity_ratio = (
    overall_generated_std / (overall_real_std + 1e-8)
)

print("Generated-to-real diversity ratio:", diversity_ratio)


# --------------------------------------------------
# CLASS-WISE EVALUATION
# --------------------------------------------------

print("\n========== CLASS-WISE EVALUATION ==========")

class_results = []

for class_id in range(NUM_CLASSES):

    real_class = X_val[y_val == class_id]

    fake_class = generated_features[
        generated_labels == class_id
    ]

    if len(real_class) == 0:
        continue

    real_mean = np.mean(real_class, axis=0)
    fake_mean = np.mean(fake_class, axis=0)

    real_std = np.std(real_class, axis=0)
    fake_std = np.std(fake_class, axis=0)

    mean_diff = np.mean(np.abs(real_mean - fake_mean))
    std_diff = np.mean(np.abs(real_std - fake_std))

    class_diversity = (
        np.mean(fake_std) / (np.mean(real_std) + 1e-8)
    )

    class_results.append({
        "class_id": class_id,
        "real_samples": len(real_class),
        "generated_samples": len(fake_class),
        "mean_difference": float(mean_diff),
        "std_difference": float(std_diff),
        "diversity_ratio": float(class_diversity)
    })

    print(
        f"Class {class_id:2d} | "
        f"Mean diff: {mean_diff:.4f} | "
        f"Std diff: {std_diff:.4f} | "
        f"Diversity: {class_diversity:.4f}"
    )


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

df = pd.DataFrame(class_results)

csv_path = RESULT_DIR / "class_wise_evaluation.csv"

df.to_csv(csv_path, index=False)

metrics = {
    "checkpoint_epoch": int(checkpoint["epoch"]),
    "total_generated_samples": int(len(generated_features)),
    "num_classes": NUM_CLASSES,
    "nan_count": int(nan_count),
    "infinite_count": int(inf_count),
    "generated_mean": float(overall_generated_mean),
    "real_mean": float(overall_real_mean),
    "generated_average_std": float(overall_generated_std),
    "real_average_std": float(overall_real_std),
    "mean_difference": float(mean_difference),
    "std_difference": float(std_difference),
    "diversity_ratio": float(diversity_ratio)
}

json_path = RESULT_DIR / "evaluation_metrics.json"

with open(json_path, "w") as f:
    json.dump(metrics, f, indent=4)

print("\n========== EVALUATION COMPLETED ==========")

print("Class-wise results:", csv_path)
print("Overall results:", json_path)
