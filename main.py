from fastapi import FastAPI
import joblib

app = FastAPI()

model = joblib.load("../model/flood_model.pkl")

@app.get("/")
def home():
    return {"message": "Flood Prediction API Running"}

@app.post("/predict")
def predict(data: dict):

    rainfall = data["rainfall"]
    elevation = data["elevation"]
    distance = data["distance"]

    prediction = model.predict(
        [[rainfall, elevation, distance]]
    )[0]

    probability = model.predict_proba(
        [[rainfall, elevation, distance]]
    )[0][1]

    risk = "HIGH" if prediction == 1 else "LOW"

    return {
        "risk": risk,
        "probability": round(probability * 100, 2)
    }