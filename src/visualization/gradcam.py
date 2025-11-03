import tensorflow as tf
import numpy as np
import cv2
import os

def generate_gradcam(model, img_array, layer_name=None):
    """
    Generate Grad-CAM heatmap that works with sigmoid or softmax models
    and Sequential/Functional architectures saved in inference mode.
    """

    # --- Ensure model is callable ---
    if not model.built:
        model.build((None, 224, 224, 3))
        _ = model(tf.zeros((1, 224, 224, 3)))

    # --- Get actual tensors from model ---
    model_input = model.inputs[0]
    model_output = model.outputs[0]

    # --- Find last Conv2D layer ---
    if layer_name is None:
        for layer in reversed(model.layers):
            if isinstance(layer, tf.keras.layers.Conv2D):
                layer_name = layer.name
                break
    if layer_name is None:
        raise ValueError("No convolutional layer found in the model.")
    print(f"[INFO] Using convolutional layer: {layer_name}")

    # --- Build intermediate model manually ---
    last_conv_layer = model.get_layer(layer_name)
    grad_model = tf.keras.models.Model(
        inputs=model_input,
        outputs=[last_conv_layer.output, model_output]
    )

    # --- Run forward pass under gradient tape ---
    img_tensor = tf.cast(tf.convert_to_tensor(img_array), tf.float32)
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_tensor)
        # choose correct class logit dynamically
        class_index = tf.argmax(predictions[0])
        class_channel = predictions[:, class_index]

    grads = tape.gradient(class_channel, conv_outputs)

    if grads is None:
        # fallback: re-enable gradient tracking manually
        print("[WARN] Gradients were None, forcing eager gradient tracing...")
        with tf.GradientTape() as tape:
            tape.watch(conv_outputs)
            conv_outputs, predictions = grad_model(img_tensor)
            class_index = tf.argmax(predictions[0])
            class_channel = predictions[:, class_index]
        grads = tape.gradient(class_channel, conv_outputs)

    if grads is None:
        raise ValueError("Gradients are still None — Grad-CAM cannot be computed for this model.")

    # --- Average gradients spatially ---
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = tf.reduce_mean(tf.multiply(pooled_grads, conv_outputs), axis=-1)

    # --- Normalize and convert to image ---
    heatmap = np.maximum(heatmap, 0)
    heatmap /= np.max(heatmap) + 1e-8

    # ✅ If it's already a NumPy array, don't call .numpy()
    if isinstance(heatmap, tf.Tensor):
        heatmap = heatmap.numpy()

    heatmap = cv2.resize(heatmap, (224, 224))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    return heatmap



# ────────────────────────────────
# ✅ Standalone Execution
# ────────────────────────────────
if __name__ == "__main__":
    import matplotlib.pyplot as plt

    
    image_path = "data/processed/test/benign/20586908 (14).png"

    # 🧠 Load model
    model = tf.keras.models.load_model("experiments/cancer_cnn_model_rebuilt.keras")


    # Load and preprocess image
    img = tf.keras.preprocessing.image.load_img(image_path, target_size=(224, 224))
    x = tf.keras.preprocessing.image.img_to_array(img)
    x = np.expand_dims(x, axis=0) / 255.0

    # Predict
    pred = model.predict(x)
    label = "Malignant" if pred[0][0] > 0.5 else "Benign"
    print(f"Prediction: {label} ({pred[0][0]:.4f})")

    # Grad-CAM
    heatmap = generate_gradcam(model, x)
    orig = cv2.imread(image_path)
    orig = cv2.resize(orig, (224, 224))
    overlay = cv2.addWeighted(orig, 0.6, heatmap, 0.4, 0)

    # Show and save
    plt.imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
    plt.title(f"Grad-CAM Visualization ({label})")
    plt.axis("off")
    plt.show()

    os.makedirs("experiments/gradcam_outputs", exist_ok=True)
    cv2.imwrite(f"experiments/gradcam_outputs/{label}_gradcam.png", overlay)
    print("✅ Grad-CAM heatmap saved successfully.")
