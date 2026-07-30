# all the imputs are in g/dm³ or g/L(grams per liter) excep
# % vol  for  Alcohol is in % volume (percentage)

from fastapi import FastAPI   # Web framework for building APIs - handles routing, requests, responses
import pickle                 # Loads the saved machine learning model from .pkl file
import numpy as np            # Converts input data to numerical arrays for model prediction
from pydantic import BaseModel # Defines data validation schema - ensures input has correct types

# Open and read the binary pickle file containing the trained model
with open('../models/wine_quality_model.pkl', 'rb') as f:
    # Load the serialized model into the 'model' variable for use
    model = pickle.load(f)

# Initialize the FastAPI application instance with a custom title
app = FastAPI(title = 'Wine Quality Prediction API')

# Define a data validation schema for a single wine's features
class WineData(BaseModel):
    fixed_acidity : float       # Requires fixed acidity as a decimal number
    volatile_acidity: float     
    citric_acid : float         
    chlorides : float           
    total_sulfur_dioxide : float 
    density : float             
    sulphates :float            
    alcohol : float             

# Define a GET route for the root URL of the API
@app.get('/')
# Function that runs when someone visits the root URL
def home():
    return{'Message': "Welcome to the Wine Quality Prediction API model. Please use the /predict endpoint to get predictions."}

# Define a POST route for predicting a single wine's quality
@app.post('/predict')
# Function that accepts validated single wine data from the user
def predict_quality(data: WineData):
    # Convert the input features into a 2D numpy array for the model
    features = np.array([[
        data.fixed_acidity,      # Extract fixed acidity value
        data.volatile_acidity,   
        data.citric_acid,        
        data.chlorides,          
        data.total_sulfur_dioxide, 
        data.density,            
        data.sulphates,          
        data.alcohol             
    ]])
    # Get the predicted quality class label (first element of output)
    prediction = model.predict(features)[0]
    # Get the calculated prediction probabilities for each class
    probabilities = model.predict_proba(features)[0]
    # Find highest probability, convert to percentage, and cast to float
    confidence = float(np.max(probabilities)* 100)

    # Return the single prediction and confidence score as JSON
    return {
        "Quality": prediction ,  # The predicted quality class
        "Confidence": confidence # The certainty percentage
    }

# Define a data validation schema for holding multiple wines
class MultipleData(BaseModel):
    wines: list[WineData]       # Requires a list containing multiple WineData objects


# Define a POST route for predicting multiple wines at once
@app.post('/predict_multiple')
# Function that accepts a list of multiple wines from the user
def predict_multiple(data: MultipleData):
    features = np.array([[wine.fixed_acidity, wine.volatile_acidity, wine.citric_acid, wine.chlorides,
                         wine.total_sulfur_dioxide, wine.density, wine.sulphates, wine.alcohol] for wine in data.wines])

    # Generate a list of quality predictions for all input rows at once
    predictions = model.predict(features)
    # Generate array of class probabilities for all input rows at once
    probabilities = model.predict_proba(features)
    # Calculate the max confidence percentage for each wine row in a list
    confidences = [float(np.max(prob)* 100) for prob in probabilities]
    # Pair up predictions and confidences into a list of dictionaries
    results = [{"Quality": pred, "Confidence": conf} for pred, conf in zip(predictions, confidences)]
    # Return the list of structured results back to the user as JSON
    return results
