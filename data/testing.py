# import os

# benign = len(os.listdir("data/processed/train/benign"))
# malignant = len(os.listdir("data/processed/train/malignant"))

# print("Benign:", benign)
# print("Malignant:", malignant)
import tensorflow as tf

train_ds = tf.keras.utils.image_dataset_from_directory("data/processed/train")
print(train_ds.class_names)
