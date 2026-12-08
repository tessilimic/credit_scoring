"""Tests d'intégration : requêtes HTTP sur l'API complète (en mémoire), avec le vrai modèle."""
import json

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.model import predict_proba
from app.schemas import CHAMPS_OBLIGATOIRES, JOURS_PAR_AN


def _champs_en_erreur(response) -> set[str]:
    """Variables désignées par la réponse 422 de FastAPI (loc = ["body", <variable>])."""
    assert response.status_code == 422
    return {str(err["loc"][1]) if len(err["loc"]) > 1 else "client" for err in response.json()["detail"]}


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
    assert set(CHAMPS_OBLIGATOIRES) <= set(info["required_features"])


def test_predict_reproduit_le_modele_d_origine(client, examples):
    """L'API doit redonner exactement les probabilités du modèle enregistré dans MLflow."""
    for features, attendu in zip(examples["clients"], examples["expected_probabilities"]):
        response = client.post("/predict", json=features)
        assert response.status_code == 200
        resultat = response.json()
        assert resultat["probability"] == pytest.approx(attendu, abs=1e-9)
        assert resultat["threshold"] == pytest.approx(0.51)
        assert resultat["decision"] == ("refusé" if attendu >= 0.51 else "accordé")


def test_predict_client_minimal(client, examples):
    """Seuls les champs obligatoires et un score externe : les autres variables sont manquantes,
    ce que le modèle gère."""
    minimal = {k: examples["clients"][0][k] for k in CHAMPS_OBLIGATOIRES} | {"EXT_SOURCE_2": 0.6}
    response = client.post("/predict", json=minimal)
    assert response.status_code == 200
    assert 0 <= response.json()["probability"] <= 1


# ---------- Champs obligatoires manquants ----------

def test_predict_client_vide_refuse(client):
    assert _champs_en_erreur(client.post("/predict", json={})) == CHAMPS_OBLIGATOIRES


@pytest.mark.parametrize("champ", sorted(CHAMPS_OBLIGATOIRES))
def test_predict_champ_obligatoire_manquant(client, examples, champ):
    features = {k: v for k, v in examples["clients"][0].items() if k != champ}
    assert _champs_en_erreur(client.post("/predict", json=features)) == {champ}


def test_predict_sans_score_externe(client, examples):
    features = {**examples["clients"][0], "EXT_SOURCE_1": None, "EXT_SOURCE_2": None, "EXT_SOURCE_3": None}
    response = client.post("/predict", json=features)
    assert response.status_code == 422
    assert "Au moins un score externe" in response.text


# ---------- Valeurs hors plage ----------

@pytest.mark.parametrize("variable, valeur", [
    ("DAYS_BIRTH", 5 * JOURS_PAR_AN),        # âge de -5 ans
    ("AMT_INCOME_TOTAL", -1000),             # revenu négatif
    ("AMT_INCOME_TOTAL", 0),
    ("EXT_SOURCE_1", 7),
    ("CNT_CHILDREN", -2),
    ("DAYS_EMPLOYED", 365),
])
def test_predict_valeur_hors_plage(client, examples, variable, valeur):
    features = {**examples["clients"][0], variable: valeur}
    assert _champs_en_erreur(client.post("/predict", json=features)) == {variable}


def test_categorielle_null_equivaut_a_manquant(client, examples):
    """À l'entraînement, une catégorielle manquante devient "MANQUANT" (imputation du pipeline) :
    envoyer null à l'API doit donner la même prédiction que cette valeur passée au modèle."""
    features = examples["clients"][0]
    assert features["FONDKAPREMONT_MODE"] is None
    p_null = client.post("/predict", json=features).json()["probability"]
    p_manquant = predict_proba([{**features, "FONDKAPREMONT_MODE": "MANQUANT"}])[0]
    assert p_null == pytest.approx(p_manquant, abs=1e-12)


def test_valeur_d_imputation_interne_refusee_par_l_api(client, examples):
    """"MANQUANT" n'est pas une vraie modalité : un client doit envoyer null."""
    features = {**examples["clients"][0], "FONDKAPREMONT_MODE": "MANQUANT"}
    assert _champs_en_erreur(client.post("/predict", json=features)) == {"FONDKAPREMONT_MODE"}


def test_predict_variable_inconnue_rejetee(client, examples):
    features = {**examples["clients"][0], "VARIABLE_INCONNUE": 1}
    assert client.post("/predict", json=features).status_code == 422


# ---------- Types incorrects ----------

@pytest.mark.parametrize("variable, valeur", [
    ("AMT_INCOME_TOTAL", "beaucoup"),        # texte au lieu d'un nombre
    ("AMT_INCOME_TOTAL", "150000"),          # nombre écrit en texte
    ("AMT_ANNUITY", True),
    ("DAYS_BIRTH", [-15000]),
    ("CODE_GENDER", "Z"),                    # modalité inconnue du modèle
    ("NAME_CONTRACT_TYPE", 1),
])
def test_predict_mauvais_type_rejete(client, examples, variable, valeur):
    features = {**examples["clients"][0], variable: valeur}
    assert _champs_en_erreur(client.post("/predict", json=features)) == {variable}



@pytest.mark.parametrize("litteral", ["NaN", "Infinity", "-Infinity"])
@pytest.mark.parametrize("variable", ["AMT_INCOME_TOTAL", "AMT_GOODS_PRICE", "BUREAU_COUNT"])
def test_predict_nombre_non_fini_rejete(client, examples, variable, litteral):
    """Le parseur JSON de Python accepte NaN et Infinity (hors norme JSON) : l'API doit
    répondre 422 avec un corps JSON valide, et non 200 ou 500."""
    corps = json.dumps({**examples["clients"][0], variable: 0}).replace(f'"{variable}": 0', f'"{variable}": {litteral}')
    response = client.post("/predict", content=corps, headers={"Content-Type": "application/json"})
    assert _champs_en_erreur(response) == {variable}
    assert response.json()["detail"][0]["input"] == str(float(litteral.replace("Infinity", "inf")))

def test_predict_corps_non_objet_rejete(client):
    assert client.post("/predict", json=[1, 2, 3]).status_code == 422


def test_predict_json_invalide_rejete(client):
    response = client.post("/predict", content="pas du json",
                           headers={"Content-Type": "application/json"})
    assert response.status_code == 422


def test_racine_redirige_vers_l_interface(client):
    response = client.get("/", follow_redirects=False)
    assert response.status_code in (302, 307)
    assert response.headers["location"].endswith("/ui")


def test_documentation_disponible(client):
    assert client.get("/docs").status_code == 200
    assert client.get("/openapi.json").status_code == 200


def test_seuil_surcharge_par_variable_d_environnement(client, examples, monkeypatch):
    monkeypatch.setenv("DECISION_THRESHOLD", "0.99")
    resultat = client.post("/predict", json=examples["clients"][0]).json()
    assert resultat["threshold"] == pytest.approx(0.99)
    assert resultat["decision"] == "accordé"


def test_descriptions_des_variables_dans_swagger(client):
    schema = client.get("/openapi.json").json()["components"]["schemas"]["ClientFeatures"]
    assert schema["properties"]["DAYS_BIRTH"]["description"] == "Client's age in days at the time of application"
    assert set(schema["required"]) == CHAMPS_OBLIGATOIRES


def test_model_info_liste_les_modalites(client):
    features = {f["name"]: f for f in client.get("/model-info").json()["features"]}
    assert features["CODE_GENDER"]["categories"] == ["F", "M"]


@pytest.mark.parametrize("variable, valeur", [
    ("DECISION_THRESHOLD", "1.5"),
    ("DECISION_THRESHOLD", "abc"),
    ("MODEL_PATH", "/chemin/absent/model.joblib"),
])
def test_configuration_invalide_empeche_le_demarrage(monkeypatch, variable, valeur):
    """Une configuration invalide est détectée au démarrage, pas à la première requête."""
    from pydantic import ValidationError
    monkeypatch.setenv(variable, valeur)
    with pytest.raises(ValidationError):
        with TestClient(app):
            pass
