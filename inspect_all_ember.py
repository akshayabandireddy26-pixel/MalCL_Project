
import json
from collections import Counter
from pathlib import Path

folder = Path("data/raw/ember2018")

for file_path in sorted(folder.glob("train_features_*.jsonl")):

    labels = Counter()
    families = Counter()
    total = 0
    missing_families = 0

    print(f"\nInspecting {file_path.name}...")

    with file_path.open("r") as file:
        for line in file:
            record = json.loads(line)
            total += 1

            labels[record.get("label")] += 1

            family = record.get("avclass")

            if isinstance(family, str) and family.strip():
                families[family.strip()] += 1
            else:
                missing_families += 1

    print("Total records:", total)
    print("Label distribution:", dict(labels))
    print("Records without family:", missing_families)
    print("Unique families:", len(families))
    print("Top 10 families:", families.most_common(10))

print("\nInspection completed.")
