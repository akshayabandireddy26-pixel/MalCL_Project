import json
import joblib
import numpy as np
import pandas as pd
import torch

from pathlib import Path
from sklearn.model_selection import train_test_split

from gan.generator import MalwareGenerator


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent

DATA_DIR = ROOT / "data" / "processed"
SCALER_PATH = ROOT / "models" / "scaler.pkl"

CHECKPOINTS = {
    "GAN_v1": ROOT / "models" / "gan" / "gan_final.pth",
    "GAN_v2": ROOT / "models" / "gan_v2" / "gan_v2_final.pth"
}

RESULT_DIR = ROOT / "results" / "gan_comparison"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

NUM_CLASSES = 57
SAMPLES_PER_CLASS = 100
BATCH_SIZE = 128
SEED = 123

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
# LOAD DATA
# ==========================================

print("\nLoading dataset...")

X = np.load(
    DATA_DIR / "X_train.npy",
    mmap_mode="r"
)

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


# ==========================================
# LOAD GENERATORS
# ==========================================

generators = {}

for model_name, checkpoint_path in CHECKPOINTS.items():

    print(f"\nLoading {model_name}...")

    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)

    checkpoint = torch.load(
        checkpoint_path,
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

    print(
        model_name,
        "loaded successfully. Epoch:",
        checkpoint["epoch"]
    )


# ==========================================
# GENERATE IDENTICAL LATENT INPUTS
# ==========================================

print("\nGenerating samples using identical latent inputs...")

all_results = []
overall_results = []

for class_id in range(NUM_CLASSES):

    # Reset seed for each family so both GANs
    # receive exactly the same noise.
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

        generated_batches = []

        with torch.no_grad():

            for start in range(0, SAMPLES_PER_CLASS, BATCH_SIZE):

                end = min(
                    start + BATCH_SIZE,
                    SAMPLES_PER_CLASS
                )

                fake = generator(
                    noise[start:end],
                    labels[start:end]
                )

                generated_batches.append(
                    fake.cpu().numpy()
                )

        fake_class = np.concatenate(
            generated_batches,
            axis=0
        )

        if not np.isfinite(fake_class).all():
            raise ValueError(
                f"{model_name} generated invalid values "
                f"for class {class_id}"
            )

        real_class = X_val[y_val == class_id]

        real_mean = real_class.mean(axis=0)
        fake_mean = fake_class.mean(axis=0)

        real_std = real_class.std(axis=0)
        fake_std = fake_class.std(axis=0)

        mean_diff = np.mean(
            np.abs(real_mean - fake_mean)
        )

        std_diff = np.mean(
            np.abs(real_std - fake_std)
        )

        diversity = (
            np.mean(fake_std)
            / (np.mean(real_std) + 1e-8)
        )

        all_results.append({
            "model": model_name,
            "class_id": class_id,
            "real_samples": len(real_class),
            "generated_samples": len(fake_class),
            "mean_difference": float(mean_diff),
            "std_difference": float(std_diff),
            "diversity_ratio": float(diversity)
        })

    print(f"Family {class_id + 1}/{NUM_CLASSES} completed.")


# ==========================================
# OVERALL COMPARISON
# ==========================================

for model_name, generator in generators.items():

    generated_all = []

    for class_id in range(NUM_CLASSES):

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

        with torch.no_grad():
            fake = generator(noise, labels)

        generated_all.append(fake.cpu().numpy())

    generated_all = np.concatenate(
        generated_all,
        axis=0
    )

    generated_mean = generated_all.mean()
    generated_std = np.mean(
        generated_all.std(axis=0)
    )

    real_mean = X_val.mean()
    real_std = np.mean(X_val.std(axis=0))

    mean_diff = np.mean(
        np.abs(
            generated_all.mean(axis=0)
            - X_val.mean(axis=0)
        )
    )

    std_diff = np.mean(
        np.abs(
            generated_all.std(axis=0)
            - X_val.std(axis=0)
        )
    )

    overall_results.append({
        "model": model_name,
        "generated_mean": float(generated_mean),
        "real_mean": float(real_mean),
        "generated_average_std": float(generated_std),
        "real_average_std": float(real_std),
        "mean_difference": float(mean_diff),
        "std_difference": float(std_diff),
        "diversity_ratio": float(
            generated_std / (real_std + 1e-8)
        ),
        "nan_count": int(np.isnan(generated_all).sum()),
        "infinite_count": int(np.isinf(generated_all).sum())
    })


# ==========================================
# SAVE RESULTS
# ==========================================

class_df = pd.DataFrame(all_results)
overall_df = pd.DataFrame(overall_results)

class_df.to_csv(
    RESULT_DIR / "class_wise_comparison.csv",
    index=False
)

overall_df.to_csv(
    RESULT_DIR / "overall_comparison.csv",
    index=False
)

with open(
    RESULT_DIR / "comparison_metrics.json",
    "w"
) as file:

    json.dump(
        overall_results,
        file,
        indent=4
    )


# ==========================================
# DISPLAY RESULTS
# ==========================================

print("\n========== OVERALL COMPARISON ==========")

print(
    overall_df.to_string(index=False)
)

print("\n========== AVERAGE CLASS-WISE RESULTS ==========")

print(
    class_df.groupby("model")[
        ["mean_difference", "std_difference", "diversity_ratio"]
    ].mean().round(5)
)

print("\n========== COMPARISON COMPLETED ==========")

print("Results folder:", RESULT_DIR)

