
import json
from pathlib import Path
from collections import Counter

folder = Path("data/raw/ember2018")

family_counts = Counter()
total_malicious = 0
malicious_with_family = 0
malicious_without_family = 0

for file_path in sorted(folder.glob("train_features_*.jsonl")):

    print("Processing:", file_path.name)

    with file_path.open("r") as file:
        for line in file:
            record = json.loads(line)

            if record.get("label") == 1:
                total_malicious += 1

                family = record.get("avclass")

                if isinstance(family, str) and family.strip():
                    family_counts[family.strip()] += 1
                    malicious_with_family += 1
                else:
                    malicious_without_family += 1

print("\n========== FAMILY ANALYSIS ==========")
print("Total malicious records:", total_malicious)
print("Malicious records with family:", malicious_with_family)
print("Malicious records without family:", malicious_without_family)
print("Total unique malware families:", len(family_counts))

print("\nTop 30 malware families:")

for family, count in family_counts.most_common(30):
    print(f"{family}: {count}")
