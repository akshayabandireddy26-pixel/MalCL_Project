
import json
import ember
import numpy as np

file_path = "data/raw/ember2018/train_features_1.jsonl"

extractor = ember.PEFeatureExtractor(feature_version=2)

with open(file_path, "r") as file:
    record = json.loads(file.readline())

# Compatibility adjustment for the section entry field
entry = record["section"]["entry"]

print("Original entry:", repr(entry))
print("Original entry type:", type(entry).__name__)

if isinstance(entry, str):
    record["section"]["entry"] = [entry]

# Extract numerical features
features = extractor.process_raw_features(record)

print("\nFeature extraction successful!")
print("Vector shape:", features.shape)
print("Data type:", features.dtype)
print("All values finite:", np.isfinite(features).all())
print("First 10 values:", features[:10])
