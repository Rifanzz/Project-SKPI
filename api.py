from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np


class PredictResponse(BaseModel):
  label: str
  confidence: float


app = FastAPI(title="CivicReport AI API", version="1.0")

model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

class PredictRequest(BaseModel):
    text: str

class PredictResponse(BaseModel):
    label: str

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/")
def home():
    return {"status": "SVM API Running"}



@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
  x = vectorizer.transform([req.text])
  label = model.predict(x)[0]

  # Menghitung probabilitas/tingkat keyakinan (0 - 100%)
  if hasattr(model, "predict_proba"):
    probs = model.predict_proba(x)
    confidence = float(np.max(probs) * 100)
  else:
    confidence = 100.0  # Nilai default jika model tidak mendukung predict_proba

  return PredictResponse(label=label, confidence=round(confidence, 2))