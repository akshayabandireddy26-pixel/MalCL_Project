import ember

extractor = ember.PEFeatureExtractor(feature_version=2)

print("EMBER extractor loaded successfully!")
print("Feature dimensions:", extractor.dim)