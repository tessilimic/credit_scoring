"""Chargement du modèle, préparation des entrées et prédiction."""
import json
import os
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_PATH = Path(os.getenv("MODEL_PATH", MODELS_DIR / "model.joblib"))
METADATA_PATH = Path(os.getenv("MODEL_METADATA_PATH", MODELS_DIR / "model_metadata.json"))


@lru_cache(maxsize=1)
def load_metadata() -> dict:
    """Variables attendues (nom, type, ordre), seuil de décision, versions."""
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def load_model():
    """Pipeline scikit-learn complet : prétraitement + LGBMClassifier."""
    return joblib.load(MODEL_PATH)


def get_threshold() -> float:
    """Seuil de décision : celui optimisé dans le notebook, sauf surcharge par variable d'environnement."""
    return float(os.getenv("DECISION_THRESHOLD", load_metadata()["decision_threshold"]))


def decide(probability: float, threshold: float) -> str:
    """Crédit refusé dès que la probabilité de défaut atteint le seuil."""
    return "refusé" if probability >= threshold else "accordé"


def build_frame(clients: list[dict]) -> pd.DataFrame:
    """Met les données clients au format vu à l'entraînement.

    - colonnes dans l'ordre d'entraînement, variables absentes = manquantes ;
    - numériques en float64 ;
    - catégorielles manquantes en NaN : le SimpleImputer du pipeline ne reconnaît
      pas None comme une valeur manquante.
    """
    features = load_metadata()["features"]
    df = pd.DataFrame(clients).reindex(columns=[f["name"] for f in features])
    for f in features:
        col = f["name"]
        if f["type"] == "numeric":
            df[col] = pd.to_numeric(df[col]).astype("float64")
        else:
            df[col] = df[col].astype(object).where(df[col].notna(), np.nan)
    return df


def predict_proba(clients: list[dict]) -> np.ndarray:
    """Probabilité de défaut (classe 1) de chaque client."""
    return load_model().predict_proba(build_frame(clients))[:, 1]


def score(features: dict) -> dict:
    """Score d'un client : probabilité de défaut, décision et seuil.

    Point d'entrée unique de la prédiction, utilisé par l'endpoint /predict et par
    l'interface web : les deux renvoient toujours exactement le même résultat.
    """
    probability = float(predict_proba([features])[0])
    threshold = get_threshold()
    return {"probability": probability, "decision": decide(probability, threshold), "threshold": threshold}


def categories(variable: str) -> list[str]:
    """Modalités connues du modèle pour une variable catégorielle (vues à l'entraînement)."""
    prep = load_model().named_steps["prep"]
    for nom, transformeur, colonnes in prep.transformers_:
        if nom == "cat" and variable in colonnes:
            encodeur = transformeur.steps[-1][1]
            modalites = encodeur.categories_[list(colonnes).index(variable)]
            return sorted(str(m) for m in modalites if m != "MANQUANT")
    raise KeyError(f"{variable} n'est pas une variable catégorielle du modèle")
