"""Chargement du modèle, préparation des entrées et prédiction."""
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from app.config import MODELS_DIR, get_settings, load_metadata  # noqa: F401  (réexportés)


@lru_cache(maxsize=1)
def load_model():
    """Pipeline scikit-learn complet : prétraitement + LGBMClassifier."""
    return joblib.load(get_settings().model_path)


def get_threshold() -> float:
    """Seuil de décision : celui optimisé dans le notebook, sauf surcharge (DECISION_THRESHOLD)."""
    surcharge = get_settings().decision_threshold
    return surcharge if surcharge is not None else load_metadata().decision_threshold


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
    meta = load_metadata()
    df = pd.DataFrame(clients).reindex(columns=meta.feature_names)
    for f in meta.features:
        col = f.name
        if f.type == "numeric":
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
    try:
        f = load_metadata().feature(variable)
    except KeyError:
        f = None
    if f is None or f.type != "categorical":
        raise KeyError(f"{variable} n'est pas une variable catégorielle du modèle")
    return f.categories
