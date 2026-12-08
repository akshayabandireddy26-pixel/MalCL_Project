
import json
from collections import Counter

train_files = [
    f"data/raw/ember2018/train_features_{i}.jsonl"
    for i in range(6)
]

family_counts = Counter()

print("Counting malware families in training data...")

for file_path in train_files:
    print("Reading:", file_path)

    with open(file_path, "r") as file:
        for line in file:
            record = json.loads(line)

            if record.get("label") == 1:
                family = record.get("avclass", "").strip().lower()

                if family:
                    family_counts[family] += 1

# Select top 57 families using training counts only
selected = family_counts.most_common(57)

output_path = "data/processed/selected_families.txt"

with open(output_path, "w") as file:
    for family, count in selected:
        file.write(family + "\n")

print("\nFamily selection completed!")
print("Selected families:", len(selected))
print("\nTop 10 selected families:")

for family, count in selected[:10]:
    print(f"{family}: {count}")

print("\nSaved to:", output_path)
