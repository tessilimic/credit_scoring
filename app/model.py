"""Chargement du modèle et prédiction."""
import os
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

MODEL_PATH = Path(os.getenv("MODEL_PATH", Path(__file__).parent.parent / "models" / "model.joblib"))
THRESHOLD = float(os.getenv("DECISION_THRESHOLD", "0.5"))


@lru_cache(maxsize=1)
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Modèle introuvable : {MODEL_PATH}")
    return joblib.load(MODEL_PATH)


def predict_proba(features: dict) -> float:
    """Renvoie la probabilité de défaut (classe 1) pour un client."""
    model = load_model()
    X = pd.DataFrame([features])
    return float(model.predict_proba(X)[0, 1])
