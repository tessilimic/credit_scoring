"""Schémas Pydantic des entrées / sorties de l'API."""
from typing import Any

from pydantic import BaseModel, Field


class ClientFeatures(BaseModel):
    """Caractéristiques d'un client.

    Provisoire : dictionnaire libre, à remplacer par les variables
    explicites attendues par le modèle.
    """

    features: dict[str, Any] = Field(..., description="Variables du client")


class Prediction(BaseModel):
    probability: float = Field(..., ge=0, le=1, description="Probabilité de défaut")
    decision: str = Field(..., description="'accordé' ou 'refusé'")
    threshold: float = Field(..., ge=0, le=1, description="Seuil de décision utilisé")
