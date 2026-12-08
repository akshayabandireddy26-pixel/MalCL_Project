
import json
import os
import random

import ember
import numpy as np

# --------------------------------
# Configuration
# --------------------------------

DATA_DIR = "data/raw/ember2018"
OUTPUT_DIR = "data/processed"

MAX_TRAIN_PER_FAMILY = 1000
MAX_TEST_PER_FAMILY = 200

FEATURE_VERSION = 2

TRAIN_SEED = 42
TEST_SEED = 123

os.makedirs(OUTPUT_DIR, exist_ok=True)

# --------------------------------
# Load selected families
# --------------------------------

with open(
    os.path.join(OUTPUT_DIR, "selected_families.txt"), "r"
) as file:
    selected_families = [
        line.strip().lower()
        for line in file
        if line.strip()
    ]

family_to_id = {
    family: index
    for index, family in enumerate(selected_families)
}

print("Selected malware families:", len(selected_families))

# --------------------------------
# Load EMBER feature extractor
# --------------------------------

extractor = ember.PEFeatureExtractor(
    feature_version=FEATURE_VERSION
)

print("Feature dimensions:", extractor.dim)

# --------------------------------
# Reservoir sampling
# --------------------------------

def process_dataset(files, max_per_family, dataset_name, seed):

    rng = random.Random(seed)

    reservoirs = {
        family: []
        for family in selected_families
    }

    seen_counts = {
        family: 0
        for family in selected_families
    }

    skipped_records = 0

    print(f"\nProcessing {dataset_name} dataset...")

    for file_path in files:

        print("Reading:", file_path)

        with open(file_path, "r") as file:

            for line in file:

                try:
                    record = json.loads(line)

                    # Keep malicious samples only
                    if record.get("label") != 1:
                        continue

                    family = record.get(
                        "avclass", ""
                    ).strip().lower()

                    if family not in family_to_id:
                        continue

                    # EMBER compatibility adjustment
                    entry = record.get(
                        "section", {}
                    ).get("entry")

                    if isinstance(entry, str):
                        record["section"]["entry"] = [entry]

                    # Extract numerical features
                    vector = extractor.process_raw_features(record)

                    if vector.shape != (extractor.dim,):
                        skipped_records += 1
                        continue

                    if not np.isfinite(vector).all():
                        skipped_records += 1
                        continue

                    vector = np.asarray(
                        vector,
                        dtype=np.float32
                    )

                    # Reservoir sampling
                    seen_counts[family] += 1

                    reservoir = reservoirs[family]
                    seen = seen_counts[family]

                    if len(reservoir) < max_per_family:

                        reservoir.append(vector)

                    else:

                        position = rng.randrange(seen)

                        if position < max_per_family:
                            reservoir[position] = vector

                except Exception:
                    skipped_records += 1
                    continue

    # --------------------------------
    # Combine selected samples
    # --------------------------------

    features_list = []
    labels_list = []

    for family in selected_families:

        family_id = family_to_id[family]

        for vector in reservoirs[family]:

            features_list.append(vector)
            labels_list.append(family_id)

    if not features_list:
        raise RuntimeError(
            f"No valid samples found for {dataset_name}"
        )

    X = np.asarray(features_list, dtype=np.float32)
    y = np.asarray(labels_list, dtype=np.int64)

    # Shuffle samples after selection
    permutation = np.random.default_rng(seed).permutation(len(y))

    X = X[permutation]
    y = y[permutation]

    # Save processed arrays
    np.save(
        os.path.join(
            OUTPUT_DIR,
            f"X_{dataset_name}.npy"
        ),
        X
    )

    np.save(
        os.path.join(
            OUTPUT_DIR,
            f"y_{dataset_name}.npy"
        ),
        y
    )

    # Print sampling information
    print(f"\n{dataset_name} processing completed!")

    print("Feature shape:", X.shape)
    print("Label shape:", y.shape)
    print("Total valid candidates:", sum(seen_counts.values()))
    print("Samples selected:", len(y))
    print(
        "Families represented:",
        sum(len(reservoirs[f]) > 0 for f in selected_families)
    )
    print("Skipped records:", skipped_records)

    print("\nSamples selected per family:")

    for family in selected_families:
        print(
            f"{family}: "
            f"{len(reservoirs[family])} "
            f"selected from {seen_counts[family]} candidates"
        )

    return seen_counts


# --------------------------------
# Process training dataset
# --------------------------------

train_files = [
    os.path.join(
        DATA_DIR,
        f"train_features_{i}.jsonl"
    )
    for i in range(6)
]

train_counts = process_dataset(
    train_files,
    MAX_TRAIN_PER_FAMILY,
    "train",
    TRAIN_SEED
)

# --------------------------------
# Process test dataset
# --------------------------------

test_files = [
    os.path.join(
        DATA_DIR,
        "test_features.jsonl"
    )
]

test_counts = process_dataset(
    test_files,
    MAX_TEST_PER_FAMILY,
    "test",
    TEST_SEED
)

# --------------------------------
# Save family mapping
# --------------------------------

with open(
    os.path.join(
        OUTPUT_DIR,
        "family_mapping.json"
    ),
    "w"
) as file:

    json.dump(
        family_to_id,
        file,
        indent=4
    )

print("\n================================")
print("PREPROCESSING COMPLETED")
print("================================")

print("Training samples:", sum(
    min(count, MAX_TRAIN_PER_FAMILY)
    for count in train_counts.values()
))

print("Testing samples:", sum(
    min(count, MAX_TEST_PER_FAMILY)
    for count in test_counts.values()
))

print("Selected families:", len(selected_families))
print("Feature dimensions:", extractor.dim)
print("Saved processed data in:", OUTPUT_DIR)
