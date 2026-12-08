
import json
from pathlib import Path
from collections import Counter

folder = Path("data/raw/ember2018")

train_counts = Counter()
test_counts = Counter()

# Count malware families in training data
for file_path in sorted(folder.glob("train_features_*.jsonl")):
    print("Reading training file:", file_path.name)

    with file_path.open("r") as file:
        for line in file:
            record = json.loads(line)

            if record.get("label") == 1:
                family = record.get("avclass")

                if isinstance(family, str) and family.strip():
                    train_counts[family.strip()] += 1

# Count malware families in test data
print("\nReading test file...")

with (folder / "test_features.jsonl").open("r") as file:
    for line in file:
        record = json.loads(line)

        if record.get("label") == 1:
            family = record.get("avclass")

            if isinstance(family, str) and family.strip():
                test_counts[family.strip()] += 1

# Select top 100 using training counts only
selected = [
    (family, count)
    for family, count in train_counts.most_common(100)
]

print("\n========== TOP 100 FAMILY CHECK ==========")
print("Selected families:", len(selected))

print("\nFamily | Train samples | Test samples")

for family, train_count in selected:
    test_count = test_counts.get(family, 0)
    print(f"{family} | {train_count} | {test_count}")

covered = sum(1 for family, _ in selected if test_counts.get(family, 0) > 0)

print("\nFamilies represented in test data:", covered)
print("Families missing from test data:", 100 - covered)

# Save selected family names
output = Path("data/processed")
output.mkdir(parents=True, exist_ok=True)

with (output / "selected_families.txt").open("w") as file:
    for family, _ in selected:
        file.write(family + "\n")

print("\nSaved family names to:")
print("data/processed/selected_families.txt")
