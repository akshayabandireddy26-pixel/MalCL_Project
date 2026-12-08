import json
import os
import random

import ember
import numpy as np

DATA_DIR = "data/raw/ember2018"
OUTPUT_DIR = "data/processed"

MAX_TRAIN_PER_CLASS = 5000
MAX_TEST_PER_CLASS = 1000

FEATURE_VERSION = 2
SEED = 42

os.makedirs(OUTPUT_DIR, exist_ok=True)

extractor = ember.PEFeatureExtractor(
    feature_version=FEATURE_VERSION
)

def collect_records(files, max_per_class, seed, dataset_name):
    rng = random.Random(seed)

    reservoirs = {0: [], 1: []}
    counts = {0: 0, 1: 0}

    for file_path in files:
        print(f"\nReading {file_path}", flush=True)

        with open(file_path, "r") as f:
            for line in f:
                try:
                    record = json.loads(line)
                    label = record.get("label")

                    if label not in (0, 1):
                        continue

                    counts[label] += 1
                    reservoir = reservoirs[label]

                    if len(reservoir) < max_per_class:
                        reservoir.append(record)
                    else:
                        position = rng.randrange(counts[label])
                        if position < max_per_class:
                            reservoir[position] = record

                except (json.JSONDecodeError, TypeError):
                    continue

    print(f"\n{dataset_name} candidate counts:", counts)
    print(
        f"{dataset_name} sampled counts:",
        {label: len(items) for label, items in reservoirs.items()}
    )

    features = []
    labels = []
    skipped = 0

    for label in (0, 1):
        print(
            f"Extracting {'Benign' if label == 0 else 'Malicious'} features...",
            flush=True
        )

        for index, record in enumerate(reservoirs[label], 1):
            try:
                section = record.get("section", {})
                entry = section.get("entry")

                if isinstance(entry, str):
                    section["entry"] = [entry]

                vector = extractor.process_raw_features(record)

                if vector.shape != (extractor.dim,):
                    skipped += 1
                    continue

                if not np.isfinite(vector).all():
                    skipped += 1
                    continue

                features.append(
                    np.asarray(vector, dtype=np.float32)
                )
                labels.append(label)

                if index % 1000 == 0:
                    print(
                        f"  Processed {index} / {len(reservoirs[label])}",
                        flush=True
                    )

            except Exception:
                skipped += 1

    if not features:
        raise RuntimeError(f"No valid features extracted for {dataset_name}")

    X = np.asarray(features, dtype=np.float32)
    y = np.asarray(labels, dtype=np.int64)

    permutation = np.random.default_rng(seed).permutation(len(y))
    X = X[permutation]
    y = y[permutation]

    np.save(
        os.path.join(OUTPUT_DIR, f"X_binary_{dataset_name}.npy"),
        X
    )
    np.save(
        os.path.join(OUTPUT_DIR, f"y_binary_{dataset_name}.npy"),
        y
    )

    print(f"\n{dataset_name} completed!")
    print("Feature shape:", X.shape)
    print("Label shape:", y.shape)
    print("Benign samples:", int(np.sum(y == 0)))
    print("Malicious samples:", int(np.sum(y == 1)))
    print("Skipped records:", skipped)

# Training data: all six EMBER training files
train_files = [
    os.path.join(DATA_DIR, f"train_features_{i}.jsonl")
    for i in range(6)
]

collect_records(
    train_files,
    MAX_TRAIN_PER_CLASS,
    SEED,
    "train"
)

# Testing data: separate EMBER test file
collect_records(
    [os.path.join(DATA_DIR, "test_features.jsonl")],
    MAX_TEST_PER_CLASS,
    SEED + 1,
    "test"
)

print("\nBinary preprocessing completed.")
print("Existing 57-class dataset and models were not modified.")
