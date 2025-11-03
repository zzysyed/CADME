import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import streamlit as st
import tensorflow as tf
import numpy as np
import cv2, json, tempfile
from pathlib import Path
from visualization.gradcam import generate_gradcam
from report_utils import generate_report
from voice.tts import speak  

# --- Load Model ---
model = tf.keras.models.load_model("experiments/cancer_cnn_model_rebuilt.keras")


# --- Load Info (optional) ---
info = {}
info_path = Path(__file__).resolve().parent / "info.json"
if not info_path.exists():
    info_path = Path(__file__).resolve().parent.parent / "info.json"

if info_path.exists():
    info = json.load(open(info_path, "r"))
else:
    info = {}


# --- Predict function ---
def predict(image):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # ensure color order consistency
    img = cv2.resize(img, (224, 224))
    x = np.expand_dims(img, axis=0).astype('float32') / 255.0  # consistent normalization
    pred = float(model.predict(x, verbose=0)[0][0])

    label = "Malignant" if pred >= 0.48 else "Benign"
    print(f"[DEBUG] Prediction value: {pred:.6f}")
    return label, pred, x



# --- Streamlit UI ---
st.title("🩺 Breast Cancer Detection with Explainable AI")
st.markdown("Upload a mammogram image to visualize Grad-CAM and receive an AI-assisted diagnosis.")

uploaded = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"])

if uploaded:
    file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, 1)
    st.image(image, channels="BGR", caption="Uploaded Mammogram", use_column_width=True)

    if st.button("Analyze"):
        with st.spinner("Analyzing image..."):
            label, prob, x = predict(image)
            st.subheader(f"Prediction: **{label}** ({prob:.3f})")

            # --- Grad-CAM Heatmap ---
            try:
                heatmap = generate_gradcam(model, x)
                heatmap = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
                overlay = cv2.addWeighted(image, 0.6, heatmap, 0.4, 0)
                st.image(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB),
                         caption="Grad-CAM Visualization", use_column_width=True)
            except Exception as e:
                st.error(f"Grad-CAM generation failed: {e}")
                overlay = image

            # --- Save images temporarily for report ---
            with tempfile.TemporaryDirectory() as tmpdir:
                input_path = f"{tmpdir}/input_image.jpg"
                heatmap_path = f"{tmpdir}/gradcam.jpg"
                cv2.imwrite(input_path, image)
                cv2.imwrite(heatmap_path, overlay)

                report_path = generate_report(input_path, label, prob, heatmap_path)
                with open(report_path, "rb") as f:
                    st.download_button(
                        label="📄 Download Analysis Report",
                        data=f,
                        file_name="breast_cancer_report.pdf",
                        mime="application/pdf"
                    )

        if label in info:
                short_info = info[label].get("short", "")
                long_info = info[label].get("long", "")
                msg = f"The prediction result is {label}. {short_info} {long_info}"
        else:
            msg = f"The prediction result is {label}."
        speak(msg)


        # --- Info Text ---
        if label in info:
            st.markdown(f"### ℹ️ More about {label}")
            st.info(info[label]["long"])
