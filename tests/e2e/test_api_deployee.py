"""Tests de bout en bout de l'API déployée (conteneur Docker ou Space Hugging Face)."""
import json
import os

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


def _champs_en_erreur(response) -> set[str]:
    assert response.status_code == 422
    return {str(err["loc"][1]) if len(err["loc"]) > 1 else "client" for err in response.json()["detail"]}


def test_champs_obligatoires_manquants(client, examples):
    sans_revenu = {k: v for k, v in examples["clients"][0].items() if k != "AMT_INCOME_TOTAL"}
    assert _champs_en_erreur(client.post("/predict", json=sans_revenu)) == {"AMT_INCOME_TOTAL"}
    assert "AMT_INCOME_TOTAL" in _champs_en_erreur(client.post("/predict", json={}))


@pytest.mark.parametrize("variable, valeur", [
    ("DAYS_BIRTH", 5 * 365.25),   # âge de -5 ans
    ("AMT_INCOME_TOTAL", -1000),  # revenu négatif
])
def test_valeur_hors_plage_rejetee(client, examples, variable, valeur):
    features = {**examples["clients"][0], variable: valeur}
    assert _champs_en_erreur(client.post("/predict", json=features)) == {variable}


@pytest.mark.parametrize("variable, valeur", [
    ("AMT_INCOME_TOTAL", "beaucoup"),  # texte au lieu d'un nombre
    ("CODE_GENDER", "Z"),              # modalité inconnue
    ("VARIABLE_INCONNUE", 1),
])
def test_mauvais_type_rejete(client, examples, variable, valeur):
    features = {**examples["clients"][0], variable: valeur}
    assert _champs_en_erreur(client.post("/predict", json=features)) == {variable}


def test_interface_web_disponible(client):
    response = client.get("/ui/")
    assert response.status_code == 200
    assert "gradio" in response.text.lower()


@pytest.mark.parametrize("litteral", ["NaN", "Infinity"])
def test_nombre_non_fini_rejete(client, examples, litteral):
    corps = json.dumps({**examples["clients"][0], "AMT_GOODS_PRICE": 0}).replace(
        '"AMT_GOODS_PRICE": 0', f'"AMT_GOODS_PRICE": {litteral}')
    response = client.post("/predict", content=corps, headers={"Content-Type": "application/json"})
    assert _champs_en_erreur(response) == {"AMT_GOODS_PRICE"}



def test_identifiant_de_requete_renvoye(client, examples):
    response = client.post("/predict", json=examples["clients"][0], headers={"X-Request-ID": "e2e-trace"})
    assert response.headers["X-Request-ID"] == "e2e-trace"


def test_monitoring_compte_les_appels(client, examples):
    """Le journal est écrit dans le conteneur : les appels de ces tests y figurent."""
    client.post("/predict", json=examples["clients"][0])
    response = client.get("/monitoring", params={"hours": 1})
    assert response.status_code == 200
    rapport = response.json()
    assert rapport["operations"]["n_ok"] >= 1
    assert rapport["status"] in ("ok", "warning", "critical")


@pytest.mark.skipif(not os.getenv("API_KEY"), reason="API_KEY non fournie : API supposée ouverte")
@pytest.mark.parametrize("cle", [None, "mauvaise-cle-0123456789"])
def test_prediction_refusee_sans_la_bonne_cle(anonyme, examples, cle):
    entetes = {"X-API-Key": cle} if cle else {}
    assert anonyme.post("/predict", json=examples["clients"][0], headers=entetes).status_code == 401


@pytest.mark.skipif(not os.getenv("UI_PASSWORD"), reason="UI_PASSWORD non fourni : pages supposées ouvertes")
@pytest.mark.parametrize("chemin", ["/docs", "/openapi.json", "/ui/"])
def test_pages_refusees_sans_identifiants(anonyme, chemin):
    response = anonyme.get(chemin)
    assert response.status_code == 401 and response.headers["WWW-Authenticate"].startswith("Basic")


def test_sante_publique(anonyme):
    assert anonyme.get("/health").status_code == 200
