"""Tests de bout en bout : visent une API réellement lancée, désignée par API_URL.

En CI : le conteneur Docker construit (http://localhost:8000), puis le Space Hugging Face
après déploiement. Sans API_URL (ex. en local), ces tests sont ignorés.
"""
import os

import httpx
import pytest


@pytest.fixture(scope="session")
def api_url() -> str:
    url = os.getenv("API_URL")
    if not url:
        pytest.skip("API_URL non définie : pas d'API déployée à tester")
    return url.rstrip("/")


@pytest.fixture(scope="session")
def client(api_url):
    """Client identifié : clé d'API (API_KEY) et identifiants de l'interface (UI_USERNAME, UI_PASSWORD),
    si l'API déployée les exige."""
    entetes = {"X-API-Key": os.environ["API_KEY"]} if os.getenv("API_KEY") else {}
    auth = (os.getenv("UI_USERNAME", "admin"), os.environ["UI_PASSWORD"]) if os.getenv("UI_PASSWORD") else None
    # Timeout large : un Space Hugging Face gratuit peut être en train de se réveiller
    with httpx.Client(base_url=api_url, timeout=60, headers=entetes, auth=auth) as c:
        yield c


@pytest.fixture(scope="session")
def anonyme(api_url):
    """Client sans aucun identifiant."""
    with httpx.Client(base_url=api_url, timeout=60) as c:
        yield c
