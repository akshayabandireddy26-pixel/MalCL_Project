
import json
from collections import Counter

file_path = "data/raw/ember2018/test_features.jsonl"

label_counts = Counter()
family_counts = Counter()
total = 0
malicious_with_family = 0

sample_record = None

with open(file_path, "r") as file:
    for line in file:
        record = json.loads(line)
        total += 1

        label = record.get("label")
        label_counts[label] += 1

        family = record.get("avclass")

        if label == 1 and isinstance(family, str) and family.strip():
            family_counts[family.strip()] += 1
            malicious_with_family += 1

            if sample_record is None:
                sample_record = record

print("\n========== TEST DATASET ==========")
print("Total records:", total)
print("Label distribution:", dict(label_counts))
print("Malicious records with family:", malicious_with_family)
print("Unique malware families:", len(family_counts))

print("\nTop 20 test families:")
for family, count in family_counts.most_common(20):
    print(f"{family}: {count}")

if sample_record:
    print("\n========== FEATURE STRUCTURE ==========")
    for key, value in sample_record.items():
        if isinstance(value, dict):
            print(key, "dictionary keys:", list(value.keys()))
        elif isinstance(value, list):
            print(key, "list length:", len(value))
        else:
            print(key, "type:", type(value).__name__)
