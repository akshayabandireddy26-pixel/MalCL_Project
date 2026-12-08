
import json
import os
import numpy as np
from collections import Counter

DATA_DIR = "data/processed"

# Load processed arrays
X_train = np.load(os.path.join(DATA_DIR, "X_train.npy"))
y_train = np.load(os.path.join(DATA_DIR, "y_train.npy"))

X_test = np.load(os.path.join(DATA_DIR, "X_test.npy"))
y_test = np.load(os.path.join(DATA_DIR, "y_test.npy"))

with open(os.path.join(DATA_DIR, "family_mapping.json")) as file:
    family_mapping = json.load(file)

print("========== DATASET VALIDATION ==========")

print("\nTraining features:", X_train.shape)
print("Training labels:", y_train.shape)

print("\nTesting features:", X_test.shape)
print("Testing labels:", y_test.shape)

print("\nNumber of families:", len(family_mapping))

print("\nTraining values finite:", np.isfinite(X_train).all())
print("Testing values finite:", np.isfinite(X_test).all())

print("\nTraining classes:", len(np.unique(y_train)))
print("Testing classes:", len(np.unique(y_test)))

print("\nTraining samples per family:")

id_to_family = {
    int(class_id): family
    for family, class_id in family_mapping.items()
}

counts = Counter(y_train.tolist())

for class_id in sorted(id_to_family):
    print(
        id_to_family[class_id],
        ":",
        counts.get(class_id, 0)
    )

print("\n========== VALIDATION FINISHED ==========")
