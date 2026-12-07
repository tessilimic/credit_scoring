"""Tests de bout en bout de l'API déployée (conteneur Docker ou Space Hugging Face)."""
import pytest


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_racine_redirige_vers_l_interface(client):
    response = client.get("/", follow_redirects=False)
    assert response.status_code in (302, 307)
    assert response.headers["location"].endswith("/ui")


def test_documentation_disponible(client):
    assert client.get("/docs").status_code == 200
    assert client.get("/openapi.json").status_code == 200


def test_model_info(client):
    info = client.get("/model-info").json()
    assert info["algorithm"] == "LightGBM"
    assert info["n_features"] == 458
    assert info["decision_threshold"] == pytest.approx(0.51)


def test_predictions_identiques_au_modele_d_origine(client, examples):
    """Le modèle déployé doit redonner exactement les probabilités du modèle MLflow."""
    for features, attendu in zip(examples["clients"], examples["expected_probabilities"]):
        response = client.post("/predict", json=features)
        assert response.status_code == 200
        resultat = response.json()
        assert resultat["probability"] == pytest.approx(attendu, abs=1e-9)
        assert resultat["decision"] == ("refusé" if attendu >= 0.51 else "accordé")


def test_requete_invalide_rejetee(client):
    assert client.post("/predict", json={"VARIABLE_INCONNUE": 1}).status_code == 422


def test_interface_web_disponible(client):
    response = client.get("/ui/")
    assert response.status_code == 200
    assert "gradio" in response.text.lower()
