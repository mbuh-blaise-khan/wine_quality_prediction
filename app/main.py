from fastapi import FastAPI
import pickle
import numpy as np
from pydantic import BaseModel
import os

# Load model
model_paths = [
    '../models/wine_quality_model.pkl',
    'models/wine_quality_model.pkl',
    'wine_quality_model.pkl'
]

model = None
for path in model_paths:
    if os.path.exists(path):
        with open(path, 'rb') as f:
            model = pickle.load(f)
        break

if model is None:
    raise FileNotFoundError("Model not found")

app = FastAPI(title='Wine Quality Prediction API')

class WineData(BaseModel):
    fixed_acidity: float
    volatile_acidity: float
    citric_acid: float
    chlorides: float
    total_sulfur_dioxide: float
    density: float
    sulphates: float
    alcohol: float

@app.get('/')
def home():
    return {'Message': "Welcome to the Wine Quality Prediction API. Use /predict endpoint."}

@app.post('/predict')
def predict_quality(data: WineData):
    features = np.array([[
        data.fixed_acidity, data.volatile_acidity, data.citric_acid,
        data.chlorides, data.total_sulfur_dioxide, data.density,
        data.sulphates, data.alcohol
    ]])
    prediction = model.predict(features)[0]
    probabilities = model.predict_proba(features)[0]
    confidence = float(np.max(probabilities) * 100)
    return {"Quality": prediction, "Confidence": confidence}

class MultipleData(BaseModel):
    wines: list[WineData]

@app.post('/predict_multiple')
def predict_multiple(data: MultipleData):
    features = np.array([[
        w.fixed_acidity, w.volatile_acidity, w.citric_acid,
        w.chlorides, w.total_sulfur_dioxide, w.density,
        w.sulphates, w.alcohol
    ] for w in data.wines])
    predictions = model.predict(features)
    probabilities = model.predict_proba(features)
    confidences = [float(np.max(prob) * 100) for prob in probabilities]
    return [{"Quality": pred, "Confidence": conf} for pred, conf in zip(predictions, confidences)]