
import json
from pathlib import Path
from collections import Counter

folder = Path("data/raw/ember2018")

train_counts = Counter()
test_counts = Counter()

MIN_TRAIN = 300
MIN_TEST = 100
NUM_FAMILIES = 100

# Count training families
for file_path in sorted(folder.glob("train_features_*.jsonl")):
    print("Reading:", file_path.name)

    with file_path.open("r") as file:
        for line in file:
            record = json.loads(line)

            if record.get("label") == 1:
                family = record.get("avclass")

                if isinstance(family, str) and family.strip():
                    train_counts[family.strip()] += 1

# Count test families
print("\nReading test data...")

with (folder / "test_features.jsonl").open("r") as file:
    for line in file:
        record = json.loads(line)

        if record.get("label") == 1:
            family = record.get("avclass")

            if isinstance(family, str) and family.strip():
                test_counts[family.strip()] += 1

# Apply minimum sample requirements
eligible = [
    family
    for family, train_count in train_counts.items()
    if train_count >= MIN_TRAIN
    and test_counts.get(family, 0) >= MIN_TEST
]

# Rank eligible families by training count
selected = sorted(
    eligible,
    key=lambda family: train_counts[family],
    reverse=True
)[:NUM_FAMILIES]

print("\n========== FINAL FAMILY SELECTION ==========")
print("Eligible families:", len(eligible))
print("Selected families:", len(selected))

print("\nFamily | Training | Testing")

for family in selected:
    print(
        f"{family} | "
        f"{train_counts[family]} | "
        f"{test_counts[family]}"
    )

if len(selected) < NUM_FAMILIES:
    print(
        "\nWARNING: Fewer than 100 families meet "
        "the minimum sample requirements."
    )

output = Path("data/processed")
output.mkdir(parents=True, exist_ok=True)

with (output / "selected_families.txt").open("w") as file:
    for family in selected:
        file.write(family + "\n")

print("\nSaved to data/processed/selected_families.txt")
