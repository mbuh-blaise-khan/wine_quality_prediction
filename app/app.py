# app.py
import gradio as gr
import joblib
import numpy as np
import os

# Load your trained model (adjust the path as needed)
# This example assumes the model file is in a 'models' folder
model_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'rf_model.joblib')
model = joblib.load(model_path)

def predict_wine(fixed_acidity, volatile_acidity, citric_acid,
                 chlorides, total_sulfur_dioxide, density,
                 sulphates, alcohol):
    features = np.array([[
        fixed_acidity, volatile_acidity, citric_acid,
        chlorides, total_sulfur_dioxide, density,
        sulphates, alcohol
    ]])
    pred = model.predict(features)[0]
    proba = model.predict_proba(features)[0]
    conf = float(np.max(proba) * 100)
    return f"**Quality:** {pred}/10\n\n**Confidence:** {conf:.1f}%"

# Create Gradio interface
iface = gr.Interface(
    fn=predict_wine,
    inputs=[
        gr.Slider(4, 16, label="Fixed Acidity"),
        gr.Slider(0.1, 1.5, label="Volatile Acidity"),
        gr.Slider(0, 1.0, label="Citric Acid"),
        gr.Slider(0.01, 0.2, label="Chlorides"),
        gr.Slider(1, 300, label="Total SO2"),
        gr.Slider(0.98, 1.01, label="Density"),
        gr.Slider(0.3, 2.0, label="Sulphates"),
        gr.Slider(8, 15, label="Alcohol")
    ],
    outputs=gr.Textbox(label="Result"),
    title="🍷 Wine Quality Predictor"
)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    iface.launch(server_name="0.0.0.0", server_port=port)