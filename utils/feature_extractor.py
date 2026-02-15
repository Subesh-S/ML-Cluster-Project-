import os
import cv2
import numpy as np
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    pooling="avg"
)

def extract_features_unlabeled(folder_path):
    features = []
    filenames = []

    for file in os.listdir(folder_path):
        if file.lower().endswith((".jpg", ".jpeg", ".png")):
            img_path = os.path.join(folder_path, file)

            img = cv2.imread(img_path)
            img = cv2.resize(img, (224, 224))
            img = preprocess_input(img)
            img = np.expand_dims(img, axis=0)

            feature = model.predict(img, verbose=0)
            features.append(feature.flatten())
            filenames.append(file)

    return np.array(features), filenames

# Expose the MobileNetV2 model under the name expected by the app
feature_extractor = model
