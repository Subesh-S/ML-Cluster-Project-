import os
import cv2
import numpy as np
import joblib
from flask import Flask, render_template, request
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from utils.feature_extractor import feature_extractor

app = Flask(__name__)

# Load clustering model
model = joblib.load("models/kmeans_model.pkl")

# Try to load human-readable cluster names from a JSON file. If not present,
# create a default mapping using generic names which you can customize.
import json
cluster_names_path = "models/cluster_names.json"
if os.path.exists(cluster_names_path):
    try:
        with open(cluster_names_path, "r", encoding="utf-8") as f:
            cluster_names = json.load(f)
    except Exception:
        cluster_names = {i: f"Cluster {i}" for i in range(getattr(model, 'n_clusters', 2))}
else:
    # Default names — change these or create the JSON file with your labels
    cluster_names = {i: f"Cluster {i}" for i in range(getattr(model, 'n_clusters', 2))}

def predict_cluster(path):
    img = cv2.imread(path)
    img = cv2.resize(img, (224, 224))
    img = preprocess_input(img)
    img = np.expand_dims(img, axis=0)

    features = feature_extractor.predict(img, verbose=0)
    cluster = model.predict(features)[0]

    # Map numeric cluster to human-readable name if available
    name = cluster_names.get(str(int(cluster)), f"Cluster {cluster}")
    return name

@app.route("/", methods=["GET", "POST"])
def home():
    if request.method == "POST":
        file = request.files["image"]

        if not os.path.exists("static"):
            os.makedirs("static")

        path = "static/test.jpg"
        file.save(path)

        result = predict_cluster(path)

        return render_template("index.html", result=result)

    return render_template("index.html", result="Upload Image")

if __name__ == "__main__":
    app.run(debug=True)
