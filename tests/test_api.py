"""Tests des endpoints de l'API."""
import pytest


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_model_info(client):
    response = client.get("/model-info")
    assert response.status_code == 200
    info = response.json()
    assert info["algorithm"] == "LightGBM"
    assert info["n_features"] == len(info["features"]) == 458
    assert info["decision_threshold"] == pytest.approx(0.51)


def test_predict_reproduit_le_modele_d_origine(client, examples):
    """L'API doit redonner exactement les probabilités du modèle enregistré dans MLflow."""
    for features, attendu in zip(examples["clients"], examples["expected_probabilities"]):
        response = client.post("/predict", json=features)
        assert response.status_code == 200
        resultat = response.json()
        assert resultat["probability"] == pytest.approx(attendu, abs=1e-9)
        assert resultat["threshold"] == pytest.approx(0.51)
        assert resultat["decision"] == ("refusé" if attendu >= 0.51 else "accordé")


def test_predict_client_vide(client):
    """Toutes les variables manquantes : le modèle gère les NaN et renvoie une probabilité."""
    response = client.post("/predict", json={})
    assert response.status_code == 200
    assert 0 <= response.json()["probability"] <= 1


def test_predict_variable_inconnue_rejetee(client, examples):
    features = {**examples["clients"][0], "VARIABLE_INCONNUE": 1}
    assert client.post("/predict", json=features).status_code == 422


def test_predict_mauvais_type_rejete(client, examples):
    features = {**examples["clients"][0], "AMT_INCOME_TOTAL": "beaucoup"}
    assert client.post("/predict", json=features).status_code == 422


def test_seuil_surcharge_par_variable_d_environnement(client, examples, monkeypatch):
    monkeypatch.setenv("DECISION_THRESHOLD", "0.99")
    resultat = client.post("/predict", json=examples["clients"][0]).json()
    assert resultat["threshold"] == pytest.approx(0.99)
    assert resultat["decision"] == "accordé"
