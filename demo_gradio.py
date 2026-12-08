"""
PDF requires: Gradio or Streamlit interface
This is the standalone demo — separate from React frontend
"""
import gradio as gr
from PIL import Image
import torch
from models.predictor import SeedPredictor
from utils.preprocess import preprocess_image
from utils.gradcam_utils import generate_gradcam

predictor = SeedPredictor("models/seeddetect.onnx")

def predict_gradio(image: Image.Image):
    # Run inference + return label + heatmap
    tensor = preprocess_image(image)
    label, confidence, probs = predictor.predict(tensor)
    gradcam_img = generate_gradcam(predictor.model_pt, tensor)
    score = int(confidence * 100)
    return (
        f"{'✅ GENUINE' if label == 'GENUINE' else '⚠ COUNTERFEIT' if label == 'COUNTERFEIT' else '~ MODERATE'}",
        f"Authenticity Score: {score}%",
        gradcam_img  # PIL image for Grad-CAM heatmap (or base64 depending on gradcam output)
    )

demo = gr.Interface(
    fn=predict_gradio,
    inputs=gr.Image(type="pil", label="Upload Seed Image"),
    outputs=[
        gr.Textbox(label="Prediction"),
        gr.Textbox(label="Score"),
        gr.Image(label="Grad-CAM Heatmap")
    ],
    title="🌾 SeedDetect — Counterfeit Seed Detector",
    description="Upload a seed image to detect if it is genuine or counterfeit.",
    theme=gr.themes.Base(primary_hue="green")
)

if __name__ == "__main__":
    demo.launch(share=True)  # share=True for public link
