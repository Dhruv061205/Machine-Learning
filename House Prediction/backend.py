from fastapi import FastAPI
from pydantic import BaseModel
import pickle
import numpy as np

app = FastAPI()

# Load models
lr_model = pickle.load(open("linear_model.pkl", "rb"))
rf_model = pickle.load(open("rf_model.pkl", "rb"))
xgb_model = pickle.load(open("xgb_model.pkl", "rb"))

# Load selected features
selected_features = pickle.load(open("selected_features.pkl", "rb"))

# Request schema
class InputData(BaseModel):
    sqft_living: float
    bedrooms: int
    bathrooms: float
    floors: float
    waterfront: int
    view: int
    sqft_above: float
    sqft_basement: float
    model: str  # e.g. "linear", "rf", "xgb"

@app.post("/predict/")
def predict(data: InputData):
    try:
        # Extract features
        feature_values = [getattr(data, f) for f in selected_features]
        features = np.array([feature_values])

        # Model selection
        if data.model == "linear":
            prediction = lr_model.predict(features)[0]
        elif data.model == "rf":
            prediction = rf_model.predict(features)[0]
        elif data.model == "xgb":
            prediction = xgb_model.predict(features)[0]
        else:
            return {"error": "Invalid model selected"}

        return {"predicted_price": round(float(prediction), 2)}
    
    except Exception as e:
        return {"error": str(e)}

print("✅ FastAPI app loaded")
