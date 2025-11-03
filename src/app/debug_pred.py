import tensorflow as tf
import numpy as np
from pathlib import Path
import cv2

model = tf.keras.models.load_model(Path("experiments/cancer_cnn_model.keras"))

# Pick one known malignant image
img_path = "data/processed/test/malignant/20586934 (33).png"
img = cv2.imread(img_path)
img = cv2.resize(img, (224, 224))
x = np.expand_dims(img, axis=0) / 255.0

pred = model.predict(x)
print("\nRaw model output:", pred)
print("Shape:", pred.shape)
