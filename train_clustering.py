import os
import joblib
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from utils.feature_extractor import extract_features_unlabeled

# Create models folder if not exists
if not os.path.exists("models"):
    os.makedirs("models")

print("Extracting features...")
X, filenames = extract_features_unlabeled("image/image")

print("Training KMeans clustering model...")
kmeans = KMeans(n_clusters=2, random_state=42)
kmeans.fit(X)

# Calculate clustering metrics
predictions = kmeans.predict(X)
silhouette = silhouette_score(X, predictions)
inertia = kmeans.inertia_

print(f"\n=== Clustering Performance ===")
print(f"Silhouette Score: {silhouette:.4f}")
print(f"Inertia (Within-cluster sum of squares): {inertia:.2f}")
print(f"Number of samples in Cluster 0 (bike): {sum(predictions == 0)}")
print(f"Number of samples in Cluster 1 (bus): {sum(predictions == 1)}")

# Save model
joblib.dump(kmeans, "models/kmeans_model.pkl")

print("\nModel trained and saved successfully!")

