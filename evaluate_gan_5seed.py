import json
import joblib
import numpy as np
import pandas as pd
import torch

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support
)

from cnn_model import MalwareCNN
from gan.generator import MalwareGenerator


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent

DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"

RESULT_DIR = ROOT / "results" / "gan_5seed"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

CNN_PATH = MODEL_DIR / "cnn_best.pth"
SCALER_PATH = MODEL_DIR / "scaler.pkl"

GAN_PATHS = {
    "GAN_v1": MODEL_DIR / "gan" / "gan_final.pth",
    "GAN_v2": MODEL_DIR / "gan_v2" / "gan_v2_final.pth"
}

SEEDS = [123, 456, 789, 2026, 3407]

NUM_CLASSES = 57
SAMPLES_PER_CLASS = 100
BATCH_SIZE = 256

class_ids = list(range(NUM_CLASSES))

device = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)

print("Evaluation device:", device)
print("Seeds:", SEEDS)


# ==========================================
# LOAD FAMILY MAPPING
# ==========================================

with open(DATA_DIR / "family_mapping.json") as f:
    family_mapping = json.load(f)

id_to_family = {
    int(class_id): family
    for family, class_id in family_mapping.items()
}

family_names = [
    id_to_family[i] for i in class_ids
]


# ==========================================
# LOAD VALIDATION DATA
# ==========================================

print("\nLoading validation data...")

X = np.load(
    DATA_DIR / "X_train.npy",
    mmap_mode="r"
)

y = np.load(DATA_DIR / "y_train.npy")

indices = np.arange(len(y))

_, val_idx = train_test_split(
    indices,
    test_size=0.2,
    random_state=42,
    stratify=y
)

X_val = np.asarray(
    X[val_idx],
    dtype=np.float32
)

scaler = joblib.load(SCALER_PATH)

X_val = scaler.transform(X_val).astype(np.float32)

y_val = y[val_idx]

print("Validation samples:", len(X_val))


# ==========================================
# LOAD ORIGINAL CNN
# ==========================================

print("\nLoading original CNN...")

cnn = MalwareCNN(
    input_features=2381,
    num_classes=NUM_CLASSES
).to(device)

cnn.load_state_dict(
    torch.load(
        CNN_PATH,
        map_location=device,
        weights_only=True
    )
)

cnn.eval()

print("Original CNN loaded.")


# ==========================================
# LOAD BOTH GENERATORS
# ==========================================

generators = {}
latent_dim = None

for model_name, path in GAN_PATHS.items():

    print(f"\nLoading {model_name}...")

    if not path.exists():
        raise FileNotFoundError(path)

    checkpoint = torch.load(
        path,
        map_location=device,
        weights_only=False
    )

    current_latent_dim = checkpoint["latent_dim"]

    if latent_dim is None:
        latent_dim = current_latent_dim
    elif latent_dim != current_latent_dim:
        raise ValueError(
            "GANs have different latent dimensions. "
            "Identical latent comparison is not possible."
        )

    generator = MalwareGenerator(
        latent_dim=checkpoint["latent_dim"],
        num_classes=checkpoint["num_classes"],
        output_dim=checkpoint["input_dim"]
    ).to(device)

    generator.load_state_dict(checkpoint["generator"])
    generator.eval()

    generators[model_name] = generator

    print(
        model_name,
        "loaded. Epoch:",
        checkpoint["epoch"]
    )


# ==========================================
# CNN PREDICTION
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

            predictions.extend(
                predicted.cpu().numpy()
            )

            confidences.extend(
                confidence.cpu().numpy()
            )

    return (
        np.asarray(predictions),
        np.asarray(confidences)
    )


# ==========================================
# CALCULATE METRICS
# ==========================================

def calculate_metrics(true_labels, predictions):

    accuracy = accuracy_score(
        true_labels,
        predictions
    )

    precision, recall, f1, _ = precision_recall_fscore_support(
        true_labels,
        predictions,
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
# REAL VALIDATION BASELINE
# ==========================================

print("\nEvaluating real validation baseline...")

real_predictions, real_confidence = predict_cnn(X_val)

real_metrics = calculate_metrics(
    y_val,
    real_predictions
)

print("Real validation macro F1:", real_metrics["macro_f1"])


# ==========================================
# FIVE-SEED EXPERIMENT
# ==========================================

seed_results = []
family_results = []

for seed_number, seed in enumerate(SEEDS, start=1):

    print("\n==========================================")
    print(f"EXPERIMENT {seed_number}/{len(SEEDS)}")
    print("SEED:", seed)
    print("==========================================")

    generated_data = {
        name: [] for name in generators
    }

    generated_labels = []

    # --------------------------------------
    # Generate identical noise for both GANs
    # --------------------------------------

    with torch.no_grad():

        for class_id in class_ids:

            torch.manual_seed(seed + class_id)

            noise = torch.randn(
                SAMPLES_PER_CLASS,
                latent_dim,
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
                    0,
                    SAMPLES_PER_CLASS,
                    BATCH_SIZE
                ):

                    end = min(
                        start + BATCH_SIZE,
                        SAMPLES_PER_CLASS
                    )

                    fake = generator(
                        noise[start:end],
                        labels[start:end]
                    )

                    fake_batches.append(
                        fake.cpu().numpy()
                    )

                fake_class = np.concatenate(
                    fake_batches,
                    axis=0
                )

                if not np.isfinite(fake_class).all():
                    raise ValueError(
                        f"Invalid values in {model_name}, "
                        f"seed {seed}, class {class_id}"
                    )

                generated_data[model_name].append(
                    fake_class
                )

            generated_labels.extend(
                [class_id] * SAMPLES_PER_CLASS
            )

            print(
                f"Seed {seed} | "
                f"Family {class_id + 1}/{NUM_CLASSES}: "
                f"{family_names[class_id]}"
            )

    y_fake = np.asarray(
        generated_labels,
        dtype=np.int64
    )

    # --------------------------------------
    # Evaluate both GANs
    # --------------------------------------

    for model_name in generators:

        X_fake = np.concatenate(
            generated_data[model_name],
            axis=0
        ).astype(np.float32)

        predictions, confidences = predict_cnn(X_fake)

        metrics = calculate_metrics(
            y_fake,
            predictions
        )

        precision, recall, f1, _ = precision_recall_fscore_support(
            y_fake,
            predictions,
            labels=class_ids,
            average=None,
            zero_division=0
        )

        seed_results.append({
            "seed": seed,
            "model": model_name,
            **metrics,
            "average_confidence": float(
                confidences.mean()
            )
        })

        for class_id, family in enumerate(family_names):

            family_results.append({
                "seed": seed,
                "model": model_name,
                "class_id": class_id,
                "family": family,
                "precision": float(precision[class_id]),
                "recall": float(recall[class_id]),
                "f1_score": float(f1[class_id])
            })

        print(f"\n{model_name} results for seed {seed}")

        for metric, value in metrics.items():
            print(f"{metric}: {value:.4f}")

        print(
            "Average confidence:",
            round(float(confidences.mean()), 4)
        )

        del X_fake, predictions, confidences


# ==========================================
# SAVE INDIVIDUAL SEED RESULTS
# ==========================================

seed_df = pd.DataFrame(seed_results)
family_df = pd.DataFrame(family_results)

seed_df.to_csv(
    RESULT_DIR / "five_seed_metrics.csv",
    index=False
)

family_df.to_csv(
    RESULT_DIR / "five_seed_family_results.csv",
    index=False
)


# ==========================================
# OVERALL MEAN AND STANDARD DEVIATION
# ==========================================

metric_columns = [
    "accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "average_confidence"
]

overall_summary = seed_df.groupby("model")[
    metric_columns
].agg(["mean", "std"])

overall_summary.to_csv(
    RESULT_DIR / "five_seed_overall_summary.csv"
)


# ==========================================
# PAIRED GAN V2 - GAN V1 DIFFERENCES
# ==========================================

pivot = seed_df.pivot(
    index="seed",
    columns="model",
    values="macro_f1"
)

paired_differences = (
    pivot["GAN_v2"] - pivot["GAN_v1"]
)

paired_summary = {
    "mean_f1_difference_v2_minus_v1": float(
        paired_differences.mean()
    ),
    "std_f1_difference": float(
        paired_differences.std(ddof=1)
    ),
    "seeds_won_by_v2": int(
        (paired_differences > 0).sum()
    ),
    "seeds_won_by_v1": int(
        (paired_differences < 0).sum()
    ),
    "ties": int(
        (paired_differences == 0).sum()
    )
}


# ==========================================
# FAMILY-WISE MEAN AND STANDARD DEVIATION
# ==========================================

family_summary = family_df.groupby(
    ["model", "class_id", "family"]
)["f1_score"].agg(
    mean_f1="mean",
    std_f1="std"
).reset_index()

family_pivot = family_summary.pivot(
    index=["class_id", "family"],
    columns="model",
    values="mean_f1"
).reset_index()

family_pivot["f1_difference_v2_minus_v1"] = (
    family_pivot["GAN_v2"] - family_pivot["GAN_v1"]
)

family_pivot.to_csv(
    RESULT_DIR / "five_seed_family_summary.csv",
    index=False
)


# ==========================================
# COUNT CONSISTENT FAMILY IMPROVEMENTS
# ==========================================

family_wins = family_df.pivot(
    index=["seed", "class_id", "family"],
    columns="model",
    values="f1_score"
).reset_index()

family_wins["v2_better"] = (
    family_wins["GAN_v2"] > family_wins["GAN_v1"]
)

family_wins["v1_better"] = (
    family_wins["GAN_v1"] > family_wins["GAN_v2"]
)

win_summary = family_wins.groupby(
    ["class_id", "family"]
).agg(
    v2_wins=("v2_better", "sum"),
    v1_wins=("v1_better", "sum")
).reset_index()

family_pivot = family_pivot.merge(
    win_summary,
    on=["class_id", "family"]
)

family_pivot.to_csv(
    RESULT_DIR / "five_seed_family_summary.csv",
    index=False
)


# ==========================================
# SAVE FINAL JSON
# ==========================================

summary_json = {
    "seeds": SEEDS,
    "samples_per_class": SAMPLES_PER_CLASS,
    "num_classes": NUM_CLASSES,
    "total_samples_per_gan_per_seed": (
        NUM_CLASSES * SAMPLES_PER_CLASS
    ),
    "real_validation_metrics": real_metrics,
    "overall_mean_and_std": {
        model: {
            metric: {
                "mean": float(
                    overall_summary.loc[model, (metric, "mean")]
                ),
                "std": float(
                    overall_summary.loc[model, (metric, "std")]
                )
            }
            for metric in metric_columns
        }
        for model in generators
    },
    "paired_macro_f1_comparison": paired_summary
}

with open(
    RESULT_DIR / "five_seed_summary.json",
    "w"
) as f:

    json.dump(
        summary_json,
        f,
        indent=4
    )


# ==========================================
# FINAL RESULTS
# ==========================================

print("\n==========================================")
print("FIVE-SEED OVERALL RESULTS")
print("==========================================")

print(overall_summary.round(5).to_string())


print("\n==========================================")
print("PAIRED MACRO F1 COMPARISON")
print("==========================================")

print(
    json.dumps(
        paired_summary,
        indent=4
    )
)


print("\n==========================================")
print("TOP 15 FAMILY IMPROVEMENTS")
print("==========================================")

print(
    family_pivot.sort_values(
        "f1_difference_v2_minus_v1",
        ascending=False
    ).head(15).to_string(index=False)
)


print("\n==========================================")
print("TOP 15 FAMILY DECLINES")
print("==========================================")

print(
    family_pivot.sort_values(
        "f1_difference_v2_minus_v1"
    ).head(15).to_string(index=False)
)


print("\n==========================================")
print("FIVE-SEED EVALUATION COMPLETED")
print("==========================================")

print("Results saved in:", RESULT_DIR)

