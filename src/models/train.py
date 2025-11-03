import tensorflow as tf
from pathlib import Path
from cnn_model import build_cnn_model
from sklearn.utils import class_weight
import numpy as np

# Paths
DATA_DIR = Path("data/processed")
TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "val"
TEST_DIR = DATA_DIR / "test"

# Parameters
BATCH_SIZE = 32
IMG_SIZE = (224, 224)
EPOCHS = 25

# Data pipeline

train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='binary'
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='binary'
)

test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='binary'
)

# Normalize (0–1 range)
def normalize_img(image, label):
    return tf.cast(image, tf.float32) / 255.0, label

train_ds = train_ds.map(normalize_img).prefetch(buffer_size=tf.data.AUTOTUNE)
val_ds = val_ds.map(normalize_img).prefetch(buffer_size=tf.data.AUTOTUNE)
test_ds = test_ds.map(normalize_img).prefetch(buffer_size=tf.data.AUTOTUNE)


# Compute class weights to handle imbalance

train_labels = []
for _, labels in train_ds.unbatch():
    train_labels.append(labels.numpy())
train_labels = np.array([int(label.numpy().item()) for _, label in train_ds.unbatch()])

class_weights = class_weight.compute_class_weight(
    class_weight='balanced',
    classes=np.unique(train_labels),
    y=train_labels
)
class_weights = dict(enumerate(class_weights))
print("[INFO] Class weights applied:", class_weights)


# Build and compile model

model = build_cnn_model(input_shape=IMG_SIZE + (3,))
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)


# Train model with class weights

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    class_weight=class_weights  
)


# Evaluate

test_loss, test_acc = model.evaluate(test_ds)
print(f"✅ Test accuracy: {test_acc:.3f}")

# Save model
Path("experiments").mkdir(exist_ok=True)
model.save("experiments/cancer_cnn_model.keras")
print("[INFO] Model saved to experiments/cancer_cnn_model.keras")
