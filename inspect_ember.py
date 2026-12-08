
import json
from collections import Counter

file_path = "data/raw/ember2018/train_features_0.jsonl"

label_counts = Counter()
family_counts = Counter()
total_records = 0
missing_families = 0

with open(file_path, "r") as file:
    for line in file:
        record = json.loads(line)

        total_records += 1

        # Count benign and malicious labels
        label_counts[record.get("label")] += 1

        # Count malware family names
        family = record.get("avclass")

        if family and family.strip():
            family_counts[family] += 1
        else:
            missing_families += 1

        if total_records >= 10000:
            break

print("\nEMBER DATASET INSPECTION")
print("------------------------")
print("Records inspected:", total_records)

print("\nLabel distribution:")
print(label_counts)

print("\nRecords without family names:")
print(missing_families)

print("\nNumber of unique family names:")
print(len(family_counts))

print("\nTop 20 malware families:")
for family, count in family_counts.most_common(20):
    print(f"{family}: {count}")
