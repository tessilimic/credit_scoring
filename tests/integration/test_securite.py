"""Tests d'intégration du contrôle d'accès : clé d'API, mot de passe de l'interface et de Swagger."""
import logging

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.journal import get_journal
from app.main import app

CLE = "cle-de-test-0123456789"
MOT_DE_PASSE = "mot-de-passe-solide"
ENDPOINTS = [("post", "/predict"), ("get", "/model-info"), ("get", "/monitoring")]
PAGES = ["/docs", "/redoc", "/openapi.json", "/ui/", "/ui/config", "/ui/gradio_api/info"]


@pytest.fixture
def protege(monkeypatch):
    monkeypatch.setenv("API_KEY", CLE)
    monkeypatch.setenv("UI_PASSWORD", MOT_DE_PASSE)


def _appeler(client, methode, chemin, examples, **kwargs):
    if methode == "post":
        return client.post(chemin, json=examples["clients"][0], **kwargs)
    return client.get(chemin, **kwargs)


# ---------- Clé d'API ----------

@pytest.mark.parametrize("methode, chemin", ENDPOINTS)
def test_endpoint_refuse_sans_cle(client, examples, protege, methode, chemin):
    response = _appeler(client, methode, chemin, examples)
    assert response.status_code == 401
    assert "X-API-Key" in response.json()["detail"]


@pytest.mark.parametrize("methode, chemin", ENDPOINTS)
def test_endpoint_refuse_avec_une_mauvaise_cle(client, examples, protege, methode, chemin):
    for cle in ("mauvaise-cle-0123456789", CLE[:-1], CLE + "x", ""):
        assert _appeler(client, methode, chemin, examples, headers={"X-API-Key": cle}).status_code == 401


@pytest.mark.parametrize("methode, chemin", ENDPOINTS)
def test_endpoint_accepte_la_bonne_cle(client, examples, protege, methode, chemin):
    assert _appeler(client, methode, chemin, examples, headers={"X-API-Key": CLE}).status_code == 200


def test_la_cle_n_est_pas_acceptee_comme_mot_de_passe(client, examples, protege):
    assert client.post("/predict", json=examples["clients"][0], auth=("admin", MOT_DE_PASSE)).status_code == 401


def test_prediction_refusee_journalisee_sans_la_cle(client, examples, protege):
    client.post("/predict", json=examples["clients"][0], headers={"X-API-Key": "mauvaise-cle-0123456789"})
    (appel,) = get_journal().lire()
    assert appel["http_status"] == 401 and appel["status"] == "invalid" and appel["probability"] is None
    assert "mauvaise-cle" not in str(appel)          # la clé fournie n'est jamais enregistrée


def test_sante_et_accueil_restent_publics(client, protege):
    assert client.get("/health").status_code == 200
    assert client.get("/", follow_redirects=False).status_code in (302, 307)


def test_sans_cle_configuree_l_api_est_ouverte(client, examples):
    assert client.post("/predict", json=examples["clients"][0]).status_code == 200


def test_swagger_declare_la_cle_d_api(client, protege):
    schema = client.get("/openapi.json", auth=("admin", MOT_DE_PASSE)).json()
    assert schema["components"]["securitySchemes"]["APIKeyHeader"] == {
        "type": "apiKey", "in": "header", "name": "X-API-Key", "description": "Clé d'API (variable API_KEY du service)"}
    assert schema["paths"]["/predict"]["post"]["security"] == [{"APIKeyHeader": []}]
    assert "security" not in schema["paths"]["/health"]["get"]


# ---------- Interface web et documentation ----------

@pytest.mark.parametrize("chemin", PAGES)
def test_page_refusee_sans_identifiants(client, protege, chemin):
    response = client.get(chemin)
    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"].startswith("Basic")   # le navigateur affiche sa fenêtre de connexion


@pytest.mark.parametrize("identifiants", [("admin", "mauvais"), ("autre", MOT_DE_PASSE), ("admin", ""),
                                          ("admin", MOT_DE_PASSE + "x")])
def test_page_refusee_avec_de_mauvais_identifiants(client, protege, identifiants):
    assert client.get("/docs", auth=identifiants).status_code == 401


@pytest.mark.parametrize("en_tete", ["Basic", "Basic !!!pas-du-base64", "Bearer abc", "Basic YWRtaW4="])  # "admin" sans ":"
def test_en_tete_authorization_malforme(client, protege, en_tete):
    assert client.get("/docs", headers={"Authorization": en_tete}).status_code == 401


@pytest.mark.parametrize("chemin", PAGES)
def test_page_accessible_avec_les_bons_identifiants(client, protege, chemin):
    assert client.get(chemin, auth=("admin", MOT_DE_PASSE)).status_code == 200


def test_identifiant_configurable(client, protege, monkeypatch):
    monkeypatch.setenv("UI_USERNAME", "analyste")
    assert client.get("/docs", auth=("admin", MOT_DE_PASSE)).status_code == 401
    assert client.get("/docs", auth=("analyste", MOT_DE_PASSE)).status_code == 200


def test_un_chemin_qui_commence_comme_une_page_protegee_n_est_pas_concerne(client, protege):
    # /uix n'est pas /ui : pas de 401 du contrôle d'accès, mais un 404 normal
    assert client.get("/uix").status_code == 404


def test_l_api_interne_de_gradio_est_protegee(client, protege):
    """Sans cela, l'API de Gradio donnerait un score sans clé ni mot de passe."""
    assert client.post("/ui/gradio_api/queue/join", json={}).status_code == 401


def test_acces_refuse_logge(client, protege, caplog):
    with caplog.at_level(logging.INFO, logger="credit_scoring"):
        client.get("/docs")
    ligne = next(r for r in caplog.records if getattr(r, "champs", {}).get("path") == "/docs")
    assert ligne.champs["status"] == 401
    assert MOT_DE_PASSE not in caplog.text


# ---------- Configuration ----------

@pytest.mark.parametrize("variables, message", [
    ({"REQUIRE_AUTH": "true"}, "API_KEY et UI_PASSWORD"),
    ({"REQUIRE_AUTH": "true", "API_KEY": CLE}, "UI_PASSWORD"),
    ({"REQUIRE_AUTH": "true", "UI_PASSWORD": MOT_DE_PASSE}, "API_KEY"),
    ({"API_KEY": "trop-courte"}, "at least 16"),
    ({"UI_PASSWORD": "court"}, "at least 12"),
])
def test_configuration_d_acces_invalide_empeche_le_demarrage(monkeypatch, variables, message):
    for nom, valeur in variables.items():
        monkeypatch.setenv(nom, valeur)
    with pytest.raises(ValidationError, match=message):
        with TestClient(app):
            pass


def test_demarrage_avec_identifiants_exiges(monkeypatch, caplog):
    monkeypatch.setenv("REQUIRE_AUTH", "true")
    monkeypatch.setenv("API_KEY", CLE)
    monkeypatch.setenv("UI_PASSWORD", MOT_DE_PASSE)
    with caplog.at_level(logging.INFO, logger="credit_scoring"):
        with TestClient(app) as c:
            assert c.get("/health").status_code == 200
    assert not [r for r in caplog.records if getattr(r, "champs", {}).get("event") == "security"]
    assert CLE not in caplog.text and MOT_DE_PASSE not in caplog.text


def test_avertissement_au_demarrage_sans_protection(caplog):
    with caplog.at_level(logging.WARNING, logger="credit_scoring"):
        with TestClient(app):
            pass
    messages = [r.getMessage() for r in caplog.records if getattr(r, "champs", {}).get("event") == "security"]
    assert any("API_KEY" in m for m in messages) and any("UI_PASSWORD" in m for m in messages)


def test_variable_vide_vaut_non_configuree(client, examples, monkeypatch):
    monkeypatch.setenv("API_KEY", "")
    assert client.post("/predict", json=examples["clients"][0]).status_code == 200
