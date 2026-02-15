import os
import joblib
import numpy as np
from sklearn.metrics import silhouette_score, confusion_matrix
from utils.feature_extractor import extract_features_unlabeled

print("Loading trained model...")
model = joblib.load("models/kmeans_model.pkl")

print("Extracting features from test images...")
X, filenames = extract_features_unlabeled("image/image")

print("Making predictions...")
predictions = model.predict(X)


print(f"\n=== Test Results ===")
print(f"Total test images: {len(filenames)}")
print(f"\nCluster Distribution:")
print(f"  Cluster 0 (bike): {sum(predictions == 0)} images")
print(f"  Cluster 1 (bus): {sum(predictions == 1)} images")


print("\nTest completed successfully!")
