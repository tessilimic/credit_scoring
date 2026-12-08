"""Client HTTP des tests d'intégration : l'application complète lancée en mémoire, avec le vrai modèle."""
import pytest
from fastapi.testclient import TestClient

from app.config import get_settings
from app.main import app


@pytest.fixture(scope="session")
def client():
    # Pas d'analyse périodique du journal pendant les tests (testée séparément)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("MONITORING_INTERVAL_S", "0")
        get_settings.cache_clear()
        with TestClient(app) as c:  # "with" déclenche le chargement du modèle (lifespan)
            yield c
