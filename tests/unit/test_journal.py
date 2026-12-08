"""Tests unitaires du journal des prédictions (SQLite) et des logs JSON."""
import json
import logging
import sqlite3
import threading
from datetime import datetime, timedelta, timezone

import pytest

from app.config import get_settings
from app.journal import Appel, FormatJSON, Journal, configurer_logs, get_journal, horodatage, journaliser


def _appel(**kwargs) -> Appel:
    valeurs = {"source": "api", "endpoint": "/predict", "status": "ok", "latency_ms": 12.5}
    return Appel(**{**valeurs, **kwargs})


@pytest.fixture
def journal(tmp_path) -> Journal:
    return Journal(tmp_path / "sous_dossier" / "journal.db")


def test_le_journal_cree_son_dossier_et_sa_table(journal):
    assert journal.chemin.exists()
    assert journal.compter() == 0
    with sqlite3.connect(journal.chemin) as cnx:
        colonnes = {ligne[1] for ligne in cnx.execute("PRAGMA table_info(prediction_calls)")}
    assert {"timestamp", "request_id", "inputs", "probability", "decision", "latency_ms", "status"} <= colonnes


def test_ouvrir_un_journal_existant_conserve_les_appels(journal):
    journal.enregistrer(_appel())
    assert Journal(journal.chemin).compter() == 1


def test_un_appel_enregistre_est_relu_a_l_identique(journal):
    entrees = {"AMT_INCOME_TOTAL": 150000.0, "CODE_GENDER": "F"}
    journal.enregistrer(_appel(request_id="abc", http_status=200, inputs=entrees, probability=0.42,
                               decision="accordé", threshold=0.51, model_version=1))
    (appel,) = journal.lire()
    assert appel["inputs"] == entrees
    assert appel["request_id"] == "abc"
    assert appel["probability"] == 0.42
    assert appel["decision"] == "accordé"
    assert appel["model_version"] == "1"
    assert appel["latency_ms"] == 12.5
    assert appel["status"] == "ok"


def test_statut_inconnu_refuse_par_la_base(journal):
    with pytest.raises(sqlite3.IntegrityError):
        journal.enregistrer(_appel(status="bizarre"))


def test_connexion_d_ecriture_gardee_ouverte(journal):
    """Une connexion par écriture coûtait environ 17 ms (WAL recréé à chaque fois)."""
    journal.enregistrer(_appel())
    connexion = journal._ecriture
    journal.enregistrer(_appel())
    assert journal._ecriture is connexion
    assert journal.compter() == 2


def test_connexion_rouverte_apres_une_erreur(journal):
    with pytest.raises(sqlite3.IntegrityError):
        journal.enregistrer(_appel(status="bizarre"))
    assert journal._ecriture is None
    journal.enregistrer(_appel())
    assert journal.compter() == 1


def test_ecriture_apres_fermeture(journal):
    journal.enregistrer(_appel())
    journal.fermer()
    assert journal._ecriture is None
    journal.enregistrer(_appel())
    assert journal.compter() == 2


def test_ecriture_visible_par_une_autre_connexion(journal):
    """La transaction est validée à chaque écriture : l'analyse (autre connexion) la voit aussitôt."""
    journal.enregistrer(_appel(request_id="visible"))
    with sqlite3.connect(journal.chemin) as cnx:
        assert cnx.execute("SELECT request_id FROM prediction_calls").fetchall() == [("visible",)]


@pytest.mark.parametrize("entrees, attendu", [
    ({"AMT_INCOME_TOTAL": float("nan")}, {"AMT_INCOME_TOTAL": "nan"}),
    ({"AMT_INCOME_TOTAL": float("inf")}, {"AMT_INCOME_TOTAL": "inf"}),
    ("pas du json", "pas du json"),          # corps de requête illisible, gardé tel quel
    (b"octets", "octets"),
    ([1, 2, 3], [1, 2, 3]),
])
def test_entrees_invalides_stockees_en_json_valide(journal, entrees, attendu):
    journal.enregistrer(_appel(status="invalid", inputs=entrees))
    with sqlite3.connect(journal.chemin) as cnx:
        brut = cnx.execute("SELECT inputs FROM prediction_calls").fetchone()[0]
    assert json.loads(brut) == attendu


def test_entrees_trop_longues_tronquees(journal):
    journal.enregistrer(_appel(status="invalid", inputs="x" * 500_000, error="e" * 500_000))
    (appel,) = journal.lire()
    assert len(appel["error"]) < 200_000
    assert isinstance(appel["inputs"], str) and len(appel["inputs"]) < 200_000


def test_lecture_par_periode_et_par_source(journal):
    t0 = datetime(2026, 12, 1, 12, tzinfo=timezone.utc)
    for heures, source in [(0, "api"), (1, "ui"), (2, "api"), (3, "api")]:
        journal.enregistrer(_appel(source=source, timestamp=t0 + timedelta(hours=heures)))
    assert len(journal.lire()) == 4
    periode = journal.lire(depuis=t0 + timedelta(hours=1), jusqu_a=t0 + timedelta(hours=3))
    assert [a["timestamp"] for a in periode] == [horodatage(t0 + timedelta(hours=h)) for h in (1, 2)]
    assert len(journal.lire(source="ui")) == 1


def test_horodatage_en_utc_quel_que_soit_le_fuseau():
    paris = timezone(timedelta(hours=1))
    assert horodatage(datetime(2026, 12, 1, 13, tzinfo=paris)) == "2026-12-01T12:00:00.000000+00:00"


def test_ecritures_concurrentes(journal):
    """Les requêtes sont servies en parallèle : aucune écriture ne doit se perdre."""
    fils = [threading.Thread(target=lambda: [journal.enregistrer(_appel()) for _ in range(20)]) for _ in range(8)]
    for f in fils:
        f.start()
    for f in fils:
        f.join()
    assert journal.compter() == 160


def test_get_journal_suit_la_configuration(tmp_path, monkeypatch):
    monkeypatch.setenv("LOG_DB_PATH", str(tmp_path / "autre.db"))
    get_settings.cache_clear()
    assert get_journal().chemin == tmp_path / "autre.db"

    monkeypatch.setenv("LOG_ENABLED", "false")
    get_settings.cache_clear()
    assert get_journal() is None


def test_journaliser_ecrit_dans_le_journal_configure():
    journaliser(_appel())
    assert get_journal().compter() == 1


def test_journaliser_sans_journal_ne_fait_rien(monkeypatch):
    monkeypatch.setenv("LOG_ENABLED", "false")
    journaliser(_appel())   # pas d'erreur


def test_une_erreur_d_ecriture_est_loggee_mais_pas_propagee(tmp_path, monkeypatch, caplog):
    """Le journal ne doit jamais faire échouer une prédiction."""
    fichier = tmp_path / "fichier"
    fichier.write_text("")
    monkeypatch.setenv("LOG_DB_PATH", str(fichier / "impossible.db"))   # parent = un fichier
    with caplog.at_level(logging.ERROR, logger="credit_scoring"):
        journaliser(_appel(request_id="req-1"))
    assert "Échec de l'écriture dans le journal" in caplog.text
    assert caplog.records[-1].champs["request_id"] == "req-1"


def test_format_json_des_logs():
    record = logging.LogRecord("credit_scoring", logging.INFO, __file__, 1, "POST /predict 200", None, None)
    record.champs = {"event": "request", "latency_ms": 12.3, "valeur": float("nan")}
    ligne = json.loads(FormatJSON().format(record))
    assert ligne["message"] == "POST /predict 200"
    assert ligne["level"] == "INFO"
    assert ligne["event"] == "request" and ligne["latency_ms"] == 12.3
    assert ligne["valeur"] == "nan"
    datetime.fromisoformat(ligne["time"])


def test_format_json_avec_exception():
    try:
        raise ValueError("boum")
    except ValueError:
        import sys
        record = logging.LogRecord("credit_scoring", logging.ERROR, __file__, 1, "échec", None, sys.exc_info())
    assert "ValueError: boum" in json.loads(FormatJSON().format(record))["exception"]


def test_configurer_logs_est_idempotent(monkeypatch):
    monkeypatch.setenv("LOG_LEVEL", "WARNING")
    logger = logging.getLogger("credit_scoring")
    configurer_logs()
    configurer_logs()
    assert sum(isinstance(h.formatter, FormatJSON) for h in logger.handlers) == 1
    assert logger.level == logging.WARNING
    logger.setLevel(logging.INFO)
