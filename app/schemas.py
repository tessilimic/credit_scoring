"""Schémas Pydantic des entrées / sorties de l'API.

Le schéma d'entrée est généré à partir de models/model_metadata.json : un champ par variable
du modèle. Règles de validation (toute requête qui ne les respecte pas est refusée, HTTP 422) :

- champs obligatoires (CHAMPS_OBLIGATOIRES), et au moins un score externe EXT_SOURCE_1/2/3 ;
  les autres variables sont optionnelles : absentes ou null = manquantes (LightGBM les gère) ;
- plages de valeurs (BORNES) : vérifiées sur les données d'entraînement et de test, aucun client
  réel n'en sort ;
- types stricts : un nombre doit être un nombre JSON fini (pas "150000", ni true, ni NaN / Infinity) ;
- variables catégorielles : uniquement les modalités vues à l'entraînement ;
- aucune variable inconnue.
"""
import json
from functools import cache
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, create_model, model_validator

from app.config import MODELS_DIR, FeatureMetadata, load_feature_descriptions, load_metadata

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
        attributs = _attributs_par_alias(type(self))
        if all(getattr(self, attributs[v]) is None for v in SCORES_EXTERNES):
            raise ValueError(f"Au moins un score externe est obligatoire : {', '.join(SCORES_EXTERNES)}")
        return self


@cache
def _attributs_par_alias(modele: type[BaseModel]) -> dict[str, str]:
    """Nom de la variable (alias) -> nom de l'attribut Python (f0, f1...), calculé une fois."""
    return {champ.alias: attribut for attribut, champ in modele.model_fields.items()}


def _champ(f: FeatureMetadata, description: str | None) -> tuple:
    """Type et contraintes Pydantic d'une variable du modèle."""
    if f.type == "numeric":
        type_python = float
        # strict : pas de conversion "150000" -> 150000 ni true -> 1.0
        # allow_inf_nan=False : refuse NaN et Infinity, que le parseur JSON de Python accepte
        contraintes = {"strict": True, "allow_inf_nan": False, **BORNES.get(f.name, {})}
    else:
        type_python = Literal[tuple(f.categories)]
        contraintes = {}
    obligatoire = f.name in CHAMPS_OBLIGATOIRES
    # Les noms de variables ne sont pas tous des identifiants Python valides
    # (espaces, "/", ...) : on passe par un alias.
    return (
        type_python if obligatoire else Optional[type_python],
        Field(... if obligatoire else None, alias=f.name, description=description, **contraintes),
    )


def _build_client_model() -> type[BaseModel]:
    descriptions = load_feature_descriptions()
    champs = {f"f{i}": _champ(f, descriptions.get(f.name)) for i, f in enumerate(load_metadata().features)}
    return create_model("ClientFeatures", __base__=_ClientBase, **champs)


ClientFeatures = _build_client_model()


class Prediction(BaseModel):
    probability: float = Field(..., ge=0, le=1, description="Probabilité de défaut")
    decision: Literal["accordé", "refusé"] = Field(..., description="Décision d'octroi du crédit")
    threshold: float = Field(..., ge=0, le=1, description="Seuil de décision utilisé")


class ModelInfo(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_name: str
    algorithm: str
    decision_threshold: float
    n_features: int
    required_features: list[str]
    features: list[FeatureMetadata]
    versions: dict[str, str]
