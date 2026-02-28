from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import os
import numpy as np
from typing import List

app = FastAPI(
    title="Iris Decision Tree API",
    description="A production-ready API to predict Iris flower species using a Decision Tree Classifier.",
    version="1.0.0"
)

# Global variables to store model and metadata
model = None
feature_names = None
target_names = None

# Model path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "model", "model.pkl")

@app.on_event("startup")
def load_model():
    """Load the trained model and metadata on startup."""
    global model, feature_names, target_names
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found at {MODEL_PATH}. Please run model/train.py first.")
    
    data = joblib.load(MODEL_PATH)
    model = data['model']
    feature_names = data['feature_names']
    target_names = data['target_names']
    print(f"Model loaded successfully from {MODEL_PATH}")

class PredictionInput(BaseModel):
    """Schema for prediction input validation."""
    features: List[float] = Field(..., example=[5.1, 3.5, 1.4, 0.2], description="List of 4 numerical features: sepal length, sepal width, petal length, petal width.")

class PredictionOutput(BaseModel):
    """Schema for prediction output."""
    prediction: str
    probability: float
    features_received: List[float]

@app.get("/")
def read_root():
    return {"message": "Iris Decision Tree API is running. Use /predict to get predictions."}

@app.post("/predict", response_model=PredictionOutput)
def predict(input_data: PredictionInput):
    """
    Predict the Iris species based on input features.
    
    Data Flow: 
    1. Validation: Pydantic ensures input is a list of floats.
    2. Inference: The pre-loaded model runs prediction on the input.
    3. Response: Returns the target name and the confidence score.
    """
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded correctly.")
    
    if len(input_data.features) != 4:
        raise HTTPException(status_code=400, detail="Input must contain exactly 4 features.")

    try:
        # Reshape for scikit-learn (1 sample, 4 features)
        input_array = np.array(input_data.features).reshape(1, -1)
        
        # Get prediction
        prediction_idx = model.predict(input_array)[0]
        prediction_name = target_names[prediction_idx]
        
        # Get probabilities
        probabilities = model.predict_proba(input_array)[0]
        confidence = float(np.max(probabilities))
        
        return PredictionOutput(
            prediction=prediction_name,
            probability=confidence,
            features_received=input_data.features
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
