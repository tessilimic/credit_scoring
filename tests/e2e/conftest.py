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
    # Timeout large : un Space Hugging Face gratuit peut être en train de se réveiller
    with httpx.Client(base_url=api_url, timeout=60) as c:
        yield c
