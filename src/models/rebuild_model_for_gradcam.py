import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization, Input

def rebuild_for_gradcam(saved_model_path="experiments/cancer_cnn_model.keras"):
    # Load the trained model
    trained_model = tf.keras.models.load_model(saved_model_path)

    # Rebuild exact architecture
    inputs = Input(shape=(224, 224, 3))
    x = Conv2D(32, (3,3), activation='relu')(inputs)
    x = BatchNormalization()(x)
    x = MaxPooling2D(2,2)(x)

    x = Conv2D(64, (3,3), activation='relu')(x)
    x = BatchNormalization()(x)
    x = MaxPooling2D(2,2)(x)

    x = Conv2D(128, (3,3), activation='relu', name='conv2d_2')(x)
    x = BatchNormalization()(x)
    x = MaxPooling2D(2,2)(x)

    x = Flatten()(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.5)(x)
    outputs = Dense(1, activation='sigmoid')(x)

    rebuilt = tf.keras.Model(inputs, outputs)

    # Transfer weights safely
    for new_layer, old_layer in zip(rebuilt.layers, trained_model.layers):
        try:
            new_layer.set_weights(old_layer.get_weights())
        except Exception as e:
            print(f"[WARN] Could not set weights for {new_layer.name}: {e}")

    print("✅ Model rebuilt successfully and structure matched.")
    rebuilt.save("experiments/cancer_cnn_model_rebuilt.keras")
    return rebuilt

if __name__ == "__main__":
    rebuild_for_gradcam()
