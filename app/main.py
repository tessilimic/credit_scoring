"""API de credit scoring."""
from fastapi import FastAPI, HTTPException

from app.model import THRESHOLD, predict_proba
from app.schemas import ClientFeatures, Prediction

app = FastAPI(title="Credit Scoring API", version="0.1.0")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/predict", response_model=Prediction)
def predict(client: ClientFeatures) -> Prediction:
    try:
        proba = predict_proba(client.features)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    decision = "refusé" if proba >= THRESHOLD else "accordé"
    return Prediction(probability=proba, decision=decision, threshold=THRESHOLD)
