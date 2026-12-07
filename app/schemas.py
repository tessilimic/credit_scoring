"""Schémas Pydantic des entrées / sorties de l'API.

Le schéma d'entrée est généré à partir de models/model_metadata.json : une variable
par feature du modèle, toutes optionnelles (une variable absente ou null est traitée
comme manquante, ce que le modèle sait gérer).
"""
import json
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, create_model

from app.model import MODELS_DIR, load_metadata


def _exemple_client() -> dict | None:
    chemin = MODELS_DIR / "input_example.json"
    if not chemin.exists():
        return None
    return json.loads(chemin.read_text(encoding="utf-8"))["clients"][0]


def _build_client_model() -> type[BaseModel]:
    champs = {}
    for i, f in enumerate(load_metadata()["features"]):
        type_python = Optional[float] if f["type"] == "numeric" else Optional[str]
        # Les noms de variables ne sont pas tous des identifiants Python valides
        # (espaces, "/", ...) : on passe par un alias.
        champs[f"f{i}"] = (type_python, Field(default=None, alias=f["name"]))

    exemple = _exemple_client()
    config = ConfigDict(
        extra="forbid",  # une variable inconnue (faute de frappe...) est rejetée
        json_schema_extra={"examples": [exemple]} if exemple else None,
    )
    return create_model("ClientFeatures", __config__=config, **champs)


ClientFeatures = _build_client_model()


class Prediction(BaseModel):
    probability: float = Field(..., ge=0, le=1, description="Probabilité de défaut")
    decision: Literal["accordé", "refusé"] = Field(..., description="Décision d'octroi du crédit")
    threshold: float = Field(..., ge=0, le=1, description="Seuil de décision utilisé")


class FeatureInfo(BaseModel):
    name: str
    type: Literal["numeric", "categorical"]


class ModelInfo(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_name: str
    algorithm: str
    decision_threshold: float
    n_features: int
    features: list[FeatureInfo]
    versions: dict[str, str]
