import sys
import json
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cnn_model import MalwareCNN
from gan.generator import MalwareGenerator

CL = ROOT / "continual_learning"
DATA = CL / "data"
MODELS = CL / "models"
GAN_DIR = MODELS / "gan_initial_27"
RESULTS = CL / "results" / "gan_initial_27"
RESULTS.mkdir(parents=True, exist_ok=True)

device = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)

with open(CL / "config" / "task_config.json") as f:
    config = json.load(f)

initial_ids = np.array(config["tasks"][0]["class_ids"])

# Load initial CNN and initial-only GAN.
cnn = MalwareCNN(input_features=2381, num_classes=57).to(device)
cnn.load_state_dict(torch.load(
    MODELS / "initial_cnn_best.pth",
    map_location=device,
    weights_only=True
))
cnn.eval()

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

# Only the initial 27 classes are allowed.
class_mask = torch.zeros(57, dtype=torch.bool, device=device)
class_mask[initial_ids] = True

# Real validation data: initial 27 families only.
X_val = np.load(DATA / "X_val_scaled.npy")
y_val = np.load(DATA / "y_val.npy")

real_mask = np.isin(y_val, initial_ids)
X_real = X_val[real_mask]
y_real = y_val[real_mask]

# Generate 100 samples for each initial family.
torch.manual_seed(123)
generated_batches = []
generated_labels = []

with torch.no_grad():
    for class_id in initial_ids:
        labels = torch.full((100,), int(class_id), device=device)
        noise = torch.randn(100, gan_checkpoint["latent_dim"], device=device)
        fake = generator(noise, labels)

        generated_batches.append(fake.cpu().numpy())
        generated_labels.extend([int(class_id)] * 100)

X_fake = np.concatenate(generated_batches)
y_fake = np.array(generated_labels)

# Check finite generated values.
finite = bool(np.isfinite(X_fake).all())

# CNN predictions on real and generated samples.
def predict(X):
    predictions = []

    with torch.no_grad():
        for start in range(0, len(X), 256):
            batch = torch.tensor(
                X[start:start + 256],
                dtype=torch.float32,
                device=device
            ).unsqueeze(1)

            outputs = cnn(batch)
            outputs = outputs.masked_fill(
                ~class_mask.unsqueeze(0), -1e9
            )
            predictions.extend(outputs.argmax(1).cpu().numpy())

    return np.array(predictions)

real_predictions = predict(X_real)
fake_predictions = predict(X_fake)

def calculate_metrics(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(
            y_true, y_pred, labels=initial_ids,
            average="macro", zero_division=0
        )),
        "macro_recall": float(recall_score(
            y_true, y_pred, labels=initial_ids,
            average="macro", zero_division=0
        )),
        "macro_f1": float(f1_score(
            y_true, y_pred, labels=initial_ids,
            average="macro", zero_division=0
        ))
    }

real_metrics = calculate_metrics(y_real, real_predictions)
fake_metrics = calculate_metrics(y_fake, fake_predictions)

# Compare generated and real feature distributions.
real_mean = X_real.mean(axis=0)
fake_mean = X_fake.mean(axis=0)
real_std = X_real.std(axis=0)
fake_std = X_fake.std(axis=0)

distribution_metrics = {
    "real_mean": float(real_mean.mean()),
    "generated_mean": float(fake_mean.mean()),
    "mean_absolute_feature_mean_difference": float(
        np.mean(np.abs(real_mean - fake_mean))
    ),
    "real_average_feature_std": float(real_std.mean()),
    "generated_average_feature_std": float(fake_std.mean()),
    "mean_absolute_feature_std_difference": float(
        np.mean(np.abs(real_std - fake_std))
    ),
    "diversity_ratio": float(fake_std.mean() / (real_std.mean() + 1e-12))
}

# Per-family CNN proxy results and distribution comparison.
rows = []

for class_id in initial_ids:
    real_class_mask = y_real == class_id
    fake_class_mask = y_fake == class_id

    real_class_f1 = f1_score(
        y_real[real_class_mask],
        real_predictions[real_class_mask],
        labels=[class_id],
        average="macro",
        zero_division=0
    )

    fake_class_f1 = f1_score(
        y_fake[fake_class_mask],
        fake_predictions[fake_class_mask],
        labels=[class_id],
        average="macro",
        zero_division=0
    )

    real_class = X_real[real_class_mask]
    fake_class = X_fake[fake_class_mask]

    rows.append({
        "class_id": int(class_id),
        "real_validation_f1": float(real_class_f1),
        "generated_cnn_f1": float(fake_class_f1),
        "feature_mean_difference": float(np.mean(np.abs(
            real_class.mean(axis=0) - fake_class.mean(axis=0)
        ))),
        "feature_std_difference": float(np.mean(np.abs(
            real_class.std(axis=0) - fake_class.std(axis=0)
        )))
    })

pd.DataFrame(rows).to_csv(
    RESULTS / "class_wise_evaluation.csv", index=False
)

summary = {
    "device": str(device),
    "families": len(initial_ids),
    "generated_samples": len(X_fake),
    "all_generated_values_finite": finite,
    "real_validation_metrics": real_metrics,
    "generated_sample_metrics": fake_metrics,
    "distribution_metrics": distribution_metrics
}

with open(RESULTS / "evaluation_summary.json", "w") as f:
    json.dump(summary, f, indent=4)

print("\n========== INITIAL GAN EVALUATION ==========")
print("Generated samples:", len(X_fake))
print("All values finite:", finite)

print("\nREAL VALIDATION CNN METRICS")
for key, value in real_metrics.items():
    print(f"{key}: {value:.4f}")

print("\nGENERATED SAMPLE CNN METRICS")
for key, value in fake_metrics.items():
    print(f"{key}: {value:.4f}")

print("\nFEATURE DISTRIBUTION")
for key, value in distribution_metrics.items():
    print(f"{key}: {value:.6f}")

print("\nSaved results:")
print(RESULTS / "evaluation_summary.json")
print(RESULTS / "class_wise_evaluation.csv")
