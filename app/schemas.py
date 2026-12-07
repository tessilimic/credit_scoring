"""Schémas Pydantic des entrées / sorties de l'API.

Le schéma d'entrée est généré à partir de models/model_metadata.json : un champ par variable
du modèle. Règles de validation (toute requête qui ne les respecte pas est refusée, HTTP 422) :

- champs obligatoires (CHAMPS_OBLIGATOIRES), et au moins un score externe EXT_SOURCE_1/2/3 ;
  les autres variables sont optionnelles : absentes ou null = manquantes (LightGBM les gère) ;
- plages de valeurs (BORNES) : vérifiées sur les données d'entraînement et de test, aucun client
  réel n'en sort ;
- types stricts : un nombre doit être un nombre JSON (pas "150000", ni true) ;
- variables catégorielles : uniquement les modalités vues à l'entraînement ;
- aucune variable inconnue.
"""
import json
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, create_model, model_validator

from app.model import MODELS_DIR, load_metadata

JOURS_PAR_AN = 365.25

CHAMPS_OBLIGATOIRES = {
    "AMT_INCOME_TOTAL", "AMT_ANNUITY", "DAYS_BIRTH", "CODE_GENDER", "NAME_CONTRACT_TYPE",
}
SCORES_EXTERNES = ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3")

# Bornes des variables numériques : ge/le = inclusives, gt = strictement supérieur
BORNES = {
    # Montants : strictement positifs
    "AMT_INCOME_TOTAL": {"gt": 0},
    "AMT_ANNUITY": {"gt": 0},
    "AMT_GOODS_PRICE": {"gt": 0},
    # Âge entre 18 et 100 ans (durées en jours négatifs, comptées avant la demande)
    "DAYS_BIRTH": {"ge": -100 * JOURS_PAR_AN, "le": -18 * JOURS_PAR_AN},
    "DAYS_EMPLOYED": {"ge": -100 * JOURS_PAR_AN, "le": 0},
    "DAYS_REGISTRATION": {"le": 0},
    "DAYS_ID_PUBLISH": {"le": 0},
    "DAYS_LAST_PHONE_CHANGE": {"le": 0},
    # Scores externes : entre 0 et 1
    **{v: {"ge": 0, "le": 1} for v in (*SCORES_EXTERNES, "EXT_SOURCE_MEAN", "EXT_SOURCE_MIN", "EXT_SOURCE_MAX")},
    "EXT_SOURCE_NB_NAN": {"ge": 0, "le": 3},
    # Effectifs et âges
    "CNT_CHILDREN": {"ge": 0},
    "CNT_FAM_MEMBERS": {"ge": 1},
    "OWN_CAR_AGE": {"ge": 0},
    # Ratios calculés à partir de montants positifs
    "CREDIT_INCOME_RATIO": {"gt": 0},
    "ANNUITY_INCOME_RATIO": {"gt": 0},
    "CREDIT_TERM": {"gt": 0},
    "GOODS_CREDIT_RATIO": {"gt": 0},
}


def _exemple_client() -> dict | None:
    chemin = MODELS_DIR / "input_example.json"
    if not chemin.exists():
        return None
    return json.loads(chemin.read_text(encoding="utf-8"))["clients"][0]


_EXEMPLE = _exemple_client()


class _ClientBase(BaseModel):
    model_config = ConfigDict(
        extra="forbid",  # une variable inconnue (faute de frappe...) est rejetée
        json_schema_extra={"examples": [_EXEMPLE]} if _EXEMPLE else None,
    )

    @model_validator(mode="after")
    def _au_moins_un_score_externe(self):
        valeurs = self.model_dump(by_alias=True)
        if all(valeurs.get(v) is None for v in SCORES_EXTERNES):
            raise ValueError(f"Au moins un score externe est obligatoire : {', '.join(SCORES_EXTERNES)}")
        return self


def _build_client_model() -> type[BaseModel]:
    champs = {}
    for i, f in enumerate(load_metadata()["features"]):
        nom = f["name"]
        if f["type"] == "numeric":
            type_python = float
            contraintes = {"strict": True, **BORNES.get(nom, {})}
        else:
            type_python = Literal[tuple(f["categories"])]
            contraintes = {}
        obligatoire = nom in CHAMPS_OBLIGATOIRES
        # Les noms de variables ne sont pas tous des identifiants Python valides
        # (espaces, "/", ...) : on passe par un alias.
        champs[f"f{i}"] = (
            type_python if obligatoire else Optional[type_python],
            Field(... if obligatoire else None, alias=nom, **contraintes),
        )

    return create_model("ClientFeatures", __base__=_ClientBase, **champs)


ClientFeatures = _build_client_model()


class Prediction(BaseModel):
    probability: float = Field(..., ge=0, le=1, description="Probabilité de défaut")
    decision: Literal["accordé", "refusé"] = Field(..., description="Décision d'octroi du crédit")
    threshold: float = Field(..., ge=0, le=1, description="Seuil de décision utilisé")


class FeatureInfo(BaseModel):
    name: str
    type: Literal["numeric", "categorical"]
    categories: Optional[list[str]] = None


class ModelInfo(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_name: str
    algorithm: str
    decision_threshold: float
    n_features: int
    required_features: list[str]
    features: list[FeatureInfo]
    versions: dict[str, str]
