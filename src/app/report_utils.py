from fpdf import FPDF
from datetime import datetime
import cv2
import os

def generate_report(image_path, label, prob, heatmap_path):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", "B", 16)
    pdf.cell(0, 10, "Breast Cancer Detection Report", ln=True, align="C")
    pdf.ln(10)

    # Timestamp
    pdf.set_font("Arial", "", 12)
    pdf.cell(0, 10, f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ln=True)
    pdf.ln(10)

    # Prediction
    pdf.set_font("Arial", "B", 14)
    pdf.cell(0, 10, f"Prediction: {label}", ln=True)
    pdf.set_font("Arial", "", 12)
    pdf.cell(0, 10, f"Confidence Score: {prob:.3f}", ln=True)
    pdf.ln(10)

    # Add images
    if os.path.exists(image_path):
        pdf.cell(0, 10, "Uploaded Image:", ln=True)
        pdf.image(image_path, x=40, w=120)
        pdf.ln(70)
    if os.path.exists(heatmap_path):
        pdf.cell(0, 10, "Grad-CAM Visualization:", ln=True)
        pdf.image(heatmap_path, x=40, w=120)
        pdf.ln(70)

    # Footer
    pdf.set_font("Arial", "I", 10)
    pdf.multi_cell(0, 10, "Disclaimer: This is an AI-assisted analysis and should not replace professional medical consultation.")

    output_path = f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
    pdf.output(output_path)
    return output_path
