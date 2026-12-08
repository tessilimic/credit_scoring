"""Fixtures communes aux tests unitaires, d'intégration et de bout en bout."""
import json

import pytest

from app.config import MODELS_DIR, get_settings, load_feature_descriptions, load_metadata
from app.monitoring import load_reference_profile


@pytest.fixture(scope="session")
def examples() -> dict:
    """Clients du jeu de validation et probabilités calculées par le modèle d'origine (MLflow)."""
    return json.loads((MODELS_DIR / "input_example.json").read_text(encoding="utf-8"))


@pytest.fixture(autouse=True)
def configuration_relue(monkeypatch, tmp_path):
    """La configuration est lue une fois puis gardée en cache : on la relit avant et après chaque
    test, pour qu'un test qui modifie l'environnement (monkeypatch.setenv) n'affecte pas les autres.

    Chaque test a son propre journal des prédictions, vide (jamais celui du dossier logs/)."""
    monkeypatch.setenv("LOG_DB_PATH", str(tmp_path / "predictions.db"))
    caches = (get_settings, load_metadata, load_feature_descriptions, load_reference_profile)
    for cache in caches:
        cache.cache_clear()
    yield
    for cache in caches:
        cache.cache_clear()
