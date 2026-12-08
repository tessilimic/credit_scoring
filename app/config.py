"""Configuration du service et métadonnées du modèle, validées par Pydantic au démarrage.

- `Settings` : paramètres lus dans les variables d'environnement (pydantic-settings).
  Une valeur invalide (fichier absent, seuil hors de ]0, 1[...) empêche l'API de démarrer,
  au lieu de provoquer des erreurs 500 à chaque requête.
- `ModelMetadata` : contenu de models/model_metadata.json (produit par scripts/export_model.py).
  Un fichier incohérent (variables en double, catégorielle sans modalités...) est détecté au démarrage.
"""
import json
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, FilePath, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

RACINE = Path(__file__).resolve().parent.parent
MODELS_DIR = RACINE / "models"


class Settings(BaseSettings):
    """Paramètres du service, lus dans les variables d'environnement du même nom en majuscules
    (MODEL_PATH, DECISION_THRESHOLD, LOG_DB_PATH...)."""

    # env_ignore_empty : une variable définie mais vide (API_KEY=) vaut « non configurée »
    model_config = SettingsConfigDict(protected_namespaces=(), extra="ignore", env_ignore_empty=True)

    model_path: FilePath = MODELS_DIR / "model.joblib"
    model_metadata_path: FilePath = MODELS_DIR / "model_metadata.json"
    feature_descriptions_path: Path = MODELS_DIR / "feature_descriptions.json"
    decision_threshold: float | None = Field(
        None, gt=0, lt=1, description="Surcharge du seuil de décision (défaut : celui du notebook)")

    # Journalisation et surveillance
    log_enabled: bool = Field(True, description="Enregistre chaque demande de score dans le journal SQLite")
    log_db_path: Path = Field(RACINE / "logs" / "predictions.db", description="Journal SQLite des prédictions")
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    reference_profile_path: Path = Field(MODELS_DIR / "reference_profile.json",
                                         description="Distributions de référence (dérive des données)")
    monitoring_interval_s: float = Field(
        300, ge=0, description="Intervalle de l'analyse automatique du journal, en secondes (0 : désactivée)")
    monitoring_window_h: float = Field(24, gt=0, description="Période analysée, en heures")
    monitoring_min_predictions: int = Field(
        500, ge=1, description="Prédictions minimum pour évaluer la dérive : en dessous, le PSI signale de fausses "
                               "dérives (voir docs/etude_derive.md)")

    # Contrôle d'accès (app/securite.py)
    api_key: SecretStr | None = Field(
        None, min_length=16, description="Clé exigée dans l'en-tête X-API-Key (/predict, /model-info, /monitoring)")
    ui_username: str = Field("admin", min_length=1, description="Identifiant de l'interface web et de Swagger")
    ui_password: SecretStr | None = Field(
        None, min_length=12, description="Mot de passe de l'interface web et de Swagger")
    require_auth: bool = Field(False, description="Refuse de démarrer si API_KEY ou UI_PASSWORD manque")

    @model_validator(mode="after")
    def _identifiants_exiges(self):
        if self.require_auth:
            manquants = [nom for nom, valeur in (("API_KEY", self.api_key), ("UI_PASSWORD", self.ui_password))
                         if valeur is None]
            if manquants:
                raise ValueError(f"REQUIRE_AUTH=true mais {' et '.join(manquants)} non défini(s)")
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


class FeatureMetadata(BaseModel):
    name: str
    type: Literal["numeric", "categorical"]
    categories: list[str] | None = None

    @model_validator(mode="after")
    def _modalites_coherentes_avec_le_type(self):
        if self.type == "categorical" and not self.categories:
            raise ValueError(f"{self.name} : variable catégorielle sans modalités")
        if self.type == "numeric" and self.categories is not None:
            raise ValueError(f"{self.name} : variable numérique avec des modalités")
        return self


class ModelMetadata(BaseModel):
    model_config = ConfigDict(protected_namespaces=(), frozen=True)

    model_name: str
    model_version: int | str | None = None
    algorithm: str
    mlflow_model_source: str | None = None
    mlflow_run_id: str | None = None
    decision_threshold: float = Field(gt=0, lt=1)
    cost_fn: float = Field(gt=0)
    cost_fp: float = Field(gt=0)
    n_features: int = Field(gt=0)
    features: list[FeatureMetadata]
    versions: dict[str, str]

    @model_validator(mode="after")
    def _variables_coherentes(self):
        noms = [f.name for f in self.features]
        if len(noms) != self.n_features:
            raise ValueError(f"n_features = {self.n_features} mais {len(noms)} variables listées")
        if len(set(noms)) != len(noms):
            raise ValueError("Variables en double dans la liste des features")
        return self

    @property
    def feature_names(self) -> list[str]:
        return [f.name for f in self.features]

    def feature(self, name: str) -> FeatureMetadata:
        for f in self.features:
            if f.name == name:
                return f
        raise KeyError(name)


@lru_cache(maxsize=1)
def load_metadata() -> ModelMetadata:
    """Variables attendues (nom, type, ordre, modalités), seuil de décision, versions."""
    chemin = get_settings().model_metadata_path
    return ModelMetadata.model_validate_json(chemin.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def load_feature_descriptions() -> dict[str, str]:
    """Description de chaque variable (affichée dans Swagger), si le fichier existe."""
    chemin = get_settings().feature_descriptions_path
    if not chemin.exists():
        return {}
    return json.loads(chemin.read_text(encoding="utf-8"))
