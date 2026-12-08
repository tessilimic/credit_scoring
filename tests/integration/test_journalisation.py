"""Tests d'intégration : journalisation des appels de l'API et de l'interface, endpoint /monitoring."""
import json
import logging

import pytest
from fastapi.testclient import TestClient

from app.journal import get_journal
from app.main import app
from app.ui import JOURNAL_ENDPOINT, NOUVEAU, evaluer, valeurs_formulaire


def _journal():
    return get_journal().lire()


def test_prediction_reussie_journalisee(client, examples):
    client_0, attendu = examples["clients"][0], examples["expected_probabilities"][0]
    response = client.post("/predict", json=client_0)
    (appel,) = _journal()
    assert appel["source"] == "api" and appel["endpoint"] == "/predict"
    assert appel["status"] == "ok" and appel["http_status"] == 200
    assert appel["probability"] == pytest.approx(attendu, abs=1e-9)
    assert appel["decision"] == response.json()["decision"] and appel["threshold"] == pytest.approx(0.51)
    assert appel["inputs"] == {k: v for k, v in client_0.items() if v is not None}
    assert appel["model_version"] == "1"
    assert 0 < appel["latency_ms"] < 10_000
    assert appel["request_id"] == response.headers["X-Request-ID"]


def test_identifiant_de_requete_repris_du_client(client, examples):
    response = client.post("/predict", json=examples["clients"][0], headers={"X-Request-ID": "trace-42"})
    assert response.headers["X-Request-ID"] == "trace-42"
    assert _journal()[0]["request_id"] == "trace-42"


def test_demande_invalide_journalisee_telle_que_recue(client, examples):
    features = {**examples["clients"][0], "AMT_INCOME_TOTAL": -1000}
    assert client.post("/predict", json=features).status_code == 422
    (appel,) = _journal()
    assert appel["status"] == "invalid" and appel["http_status"] == 422
    assert appel["inputs"]["AMT_INCOME_TOTAL"] == -1000
    assert "AMT_INCOME_TOTAL" in appel["error"] and appel["probability"] is None


def test_champ_obligatoire_manquant_journalise(client):
    client.post("/predict", json={})
    (appel,) = _journal()
    assert appel["status"] == "invalid" and appel["inputs"] == {}
    assert all(champ in appel["error"] for champ in ("AMT_INCOME_TOTAL", "DAYS_BIRTH", "CODE_GENDER"))


def test_corps_avec_nan_journalise_en_json_valide(client, examples):
    corps = json.dumps({**examples["clients"][0], "AMT_INCOME_TOTAL": 0}).replace(
        '"AMT_INCOME_TOTAL": 0', '"AMT_INCOME_TOTAL": NaN')
    client.post("/predict", content=corps, headers={"Content-Type": "application/json"})
    (appel,) = _journal()
    assert appel["status"] == "invalid" and appel["inputs"]["AMT_INCOME_TOTAL"] == "nan"


def test_json_illisible_journalise(client):
    client.post("/predict", content="pas du json", headers={"Content-Type": "application/json"})
    (appel,) = _journal()
    assert appel["status"] == "invalid" and appel["inputs"] == "pas du json"


def test_erreur_serveur_journalisee(examples, monkeypatch):
    def panne(_):
        raise RuntimeError("modèle indisponible")

    monkeypatch.setattr("app.main.score", panne)
    with TestClient(app, raise_server_exceptions=False) as c:
        assert c.post("/predict", json=examples["clients"][0]).status_code == 500
    (appel,) = _journal()
    assert appel["status"] == "error" and appel["http_status"] == 500
    assert appel["error"] == "RuntimeError: modèle indisponible"
    assert appel["inputs"]["AMT_INCOME_TOTAL"] == examples["clients"][0]["AMT_INCOME_TOTAL"]


def test_seules_les_demandes_de_score_sont_journalisees(client):
    for chemin in ("/health", "/model-info", "/docs", "/monitoring"):
        client.get(chemin)
    assert _journal() == []


def test_journalisation_desactivee(client, examples, monkeypatch):
    monkeypatch.setenv("LOG_ENABLED", "false")
    assert client.post("/predict", json=examples["clients"][0]).status_code == 200
    assert client.get("/monitoring").status_code == 503


def test_une_panne_du_journal_ne_bloque_pas_les_predictions(client, examples, monkeypatch, tmp_path):
    fichier = tmp_path / "fichier"
    fichier.write_text("")
    monkeypatch.setenv("LOG_DB_PATH", str(fichier / "impossible.db"))
    response = client.post("/predict", json=examples["clients"][0])
    assert response.status_code == 200
    assert response.json()["probability"] == pytest.approx(examples["expected_probabilities"][0], abs=1e-9)


def test_ligne_de_log_json_par_appel(client, examples, caplog):
    with caplog.at_level(logging.DEBUG, logger="credit_scoring"):
        response = client.post("/predict", json=examples["clients"][0])
        client.get("/health")
    lignes = [r for r in caplog.records if getattr(r, "champs", {}).get("event") == "request"]
    predict = next(r for r in lignes if r.champs["path"] == "/predict")
    assert predict.levelno == logging.INFO and predict.champs["status"] == 200
    assert predict.champs["request_id"] == response.headers["X-Request-ID"] and predict.champs["latency_ms"] > 0
    sante = next(r for r in lignes if r.champs["path"] == "/health")
    assert sante.levelno == logging.DEBUG     # healthcheck : pas de bruit au niveau INFO


def test_evaluation_depuis_l_interface_journalisee():
    evaluer(NOUVEAU, *valeurs_formulaire(NOUVEAU))
    (appel,) = _journal()
    assert appel["source"] == "ui" and appel["endpoint"] == JOURNAL_ENDPOINT and appel["status"] == "ok"
    assert 0 <= appel["probability"] <= 1 and appel["decision"] in ("accordé", "refusé")
    assert "AMT_INCOME_TOTAL" in appel["inputs"]      # variables du modèle, comme pour l'API


def test_saisie_invalide_de_l_interface_journalisee():
    import gradio as gr
    from app.features import CHAMPS_FORMULAIRE
    valeurs = dict(zip(CHAMPS_FORMULAIRE, valeurs_formulaire(NOUVEAU)), revenu=None)
    with pytest.raises(gr.Error):
        evaluer(NOUVEAU, *valeurs.values())
    (appel,) = _journal()
    assert appel["source"] == "ui" and appel["status"] == "invalid"
    assert "Revenu annuel" in appel["error"] and appel["inputs"]["revenu"] is None


# ---------- /monitoring ----------

def test_monitoring_journal_vide(client):
    rapport = client.get("/monitoring").json()
    assert rapport["status"] == "ok" and rapport["alerts"] == []
    assert rapport["operations"]["n_calls"] == 0
    assert rapport["drift"]["available"] is False


def test_monitoring_compte_les_appels(client, examples):
    for features in examples["clients"]:
        client.post("/predict", json=features)
    client.post("/predict", json={})
    rapport = client.get("/monitoring", params={"hours": 1}).json()
    ops = rapport["operations"]
    assert (ops["n_calls"], ops["n_ok"], ops["n_invalid"], ops["n_errors"]) == (6, 5, 1, 0)
    assert ops["latency_ms"]["n"] == 5 and ops["latency_ms"]["p95"] > 0
    assert "5 prédictions" in rapport["drift"]["reason"] and "500 nécessaires" in rapport["drift"]["reason"]


def test_monitoring_detecte_une_derive(client, examples, monkeypatch):
    """Des clients dont les scores externes sont tous très bas : dérive forte d'une variable
    clé du modèle, et des probabilités prédites. (Minimum abaissé à 50 prédictions pour la durée du test.)"""
    monkeypatch.setenv("MONITORING_MIN_PREDICTIONS", "50")
    for i in range(60):
        features = {**examples["clients"][i % 5], "EXT_SOURCE_1": 0.02, "EXT_SOURCE_2": 0.03, "EXT_SOURCE_3": 0.02,
                    "EXT_SOURCE_MEAN": 0.0233, "EXT_SOURCE_MIN": 0.02, "EXT_SOURCE_MAX": 0.03}
        assert client.post("/predict", json=features).status_code == 200
    rapport = client.get("/monitoring").json()
    assert rapport["status"] == "critical"
    assert rapport["drift"]["available"] and rapport["drift"]["n_predictions"] == 60
    en_derive = {d["feature"] for d in rapport["drift"]["features"]}
    assert {"EXT_SOURCE_MEAN", "EXT_SOURCE_MIN", "EXT_SOURCE_MAX"} <= en_derive
    assert {"data_drift", "prediction_drift"} <= {a["kind"] for a in rapport["alerts"]}
    assert rapport["drift"]["refusal_rate_current"] > 0.9


def test_monitoring_ne_renvoie_aucune_donnee_client(client, examples):
    for _ in range(3):
        client.post("/predict", json=examples["clients"][0])
    texte = client.get("/monitoring").text
    assert str(examples["clients"][0]["AMT_INCOME_TOTAL"]) not in texte
    assert "inputs" not in texte


@pytest.mark.parametrize("heures", [0, -1, 24 * 365, "abc"])
def test_monitoring_periode_invalide(client, heures):
    assert client.get("/monitoring", params={"hours": heures}).status_code == 422


def test_monitoring_documente_dans_swagger(client):
    schema = client.get("/openapi.json").json()
    assert "/monitoring" in schema["paths"]
    assert "Rapport" in schema["components"]["schemas"]


# ---------- Analyse périodique ----------

def test_analyse_periodique_lancee_au_demarrage(monkeypatch, caplog):
    import time
    monkeypatch.setenv("MONITORING_INTERVAL_S", "0.05")
    with caplog.at_level(logging.INFO, logger="credit_scoring"):
        with TestClient(app):
            time.sleep(0.5)
    evenements = [r.champs.get("event") for r in caplog.records if hasattr(r, "champs")]
    assert evenements[0] == "startup" and "monitoring" in evenements


def test_analyse_periodique_desactivable(monkeypatch, caplog):
    import time
    monkeypatch.setenv("MONITORING_INTERVAL_S", "0")
    with caplog.at_level(logging.INFO, logger="credit_scoring"):
        with TestClient(app):
            time.sleep(0.2)
    assert "monitoring" not in [r.champs.get("event") for r in caplog.records if hasattr(r, "champs")]
