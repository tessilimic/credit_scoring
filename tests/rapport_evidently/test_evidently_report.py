"""Tests du rapport Evidently (scripts/evidently_report.py).

Evidently 0.7 n'est pas compatible avec pandas 3 (environnement de l'API) : ces tests tournent dans
l'environnement de requirements-monitoring.txt, et sont ignorés ailleurs.

    .venv-monitoring/Scripts/python -m pytest tests/rapport_evidently
"""
import importlib.util
import json

import pandas as pd
import pytest

pytest.importorskip("evidently")

from app.config import MODELS_DIR, RACINE  # noqa: E402
from app.journal import Appel, Journal  # noqa: E402
from app.monitoring import ProfilReference  # noqa: E402
from tests.unit.test_monitoring import _appels_selon_reference  # noqa: E402

_spec = importlib.util.spec_from_file_location("evidently_report", RACINE / "scripts" / "evidently_report.py")
rapport = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rapport)

DECALAGE = {"EXT_SOURCE_MEAN": 0.05, "EXT_SOURCE_MIN": 0.02, "EXT_SOURCE_MAX": 0.08}


@pytest.fixture(scope="module")
def profil() -> ProfilReference:
    return ProfilReference.model_validate_json((MODELS_DIR / "reference_profile.json").read_text(encoding="utf-8"))


@pytest.fixture
def reference(tmp_path, profil):
    """Échantillon de référence simulé, tiré selon les distributions d'entraînement."""
    lignes = [{**a["inputs"], "probability": a["probability"]} for a in _appels_selon_reference(profil, 1000, seed=1)]
    chemin = tmp_path / "reference.csv.gz"
    pd.DataFrame(lignes).reindex(columns=list(profil.features) + ["probability"]).to_csv(chemin, index=False)
    return chemin


def _journal(chemin, profil, n=300, statut="ok", **kwargs):
    journal = Journal(chemin)
    for a in _appels_selon_reference(profil, n, seed=2, **kwargs):
        journal.enregistrer(Appel(source="api", endpoint="/predict", status=statut, latency_ms=10,
                                  inputs=a["inputs"], probability=a["probability"]))
    return chemin


def _lancer(reference, db, tmp_path, *options):
    sortie = tmp_path / "rapport.html"
    code = rapport.main(["--db", str(db), "--reference", str(reference), "--output", str(sortie),
                         "--features", "15", *options])
    return code, sortie


def test_pas_de_derive_sur_des_donnees_semblables(reference, profil, tmp_path, capsys):
    code, sortie = _lancer(reference, _journal(tmp_path / "j.db", profil), tmp_path)
    texte = capsys.readouterr().out
    assert code == 0
    assert "Dérive du jeu de données : non" in texte and "Dérive des probabilités prédites : non" in texte
    assert "Test de dérive : Kolmogorov-Smirnov / khi-deux (choisi selon le volume)" in texte
    assert "300 prédictions" in texte and "1000 clients" in texte
    html = sortie.read_text(encoding="utf-8")
    assert html.lstrip().lower().startswith("<!doctype html>") and len(html) > 10_000
    assert "EXT_SOURCE_MEAN" in html and "drift" in html.lower()


def test_derive_des_scores_externes_detectee(reference, profil, tmp_path, capsys):
    db = _journal(tmp_path / "j.db", profil, modifs=DECALAGE)
    code, _ = _lancer(reference, db, tmp_path, "--drift-share", "0.1")
    texte = capsys.readouterr().out
    ligne = next(l for l in texte.splitlines() if l.startswith("Variables en dérive"))
    assert all(v in ligne for v in DECALAGE)
    assert code == 1 and "Dérive du jeu de données : OUI" in texte


def test_variable_jamais_transmise_signalee_sans_planter(reference, profil, tmp_path, capsys):
    db = _journal(tmp_path / "j.db", profil, modifs={"EXT_SOURCE_3": None})
    code, sortie = _lancer(reference, db, tmp_path)
    texte = capsys.readouterr().out
    assert "Variables sans aucune valeur, non testées : EXT_SOURCE_3" in texte
    assert sortie.exists() and code in (0, 1)


def test_methode_imposee_et_export_json(reference, profil, tmp_path):
    db = _journal(tmp_path / "j.db", profil, modifs=DECALAGE)
    _lancer(reference, db, tmp_path, "--method", "psi", "--json", str(tmp_path / "r.json"))
    contenu = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    methodes = {m["config"].get("method") for m in contenu["metrics"] if m["config"]["type"].endswith(":ValueDrift")}
    assert methodes == {"psi"}


@pytest.mark.parametrize("methode, n, attendu", [("auto", 999, "tests"), ("auto", 1000, "psi"),
                                                ("tests", 50_000, "tests"), ("wasserstein", 10, "wasserstein")])
def test_choix_du_test_selon_le_volume(methode, n, attendu):
    assert rapport.methode_retenue(methode, n) == attendu


def test_gros_volume_analyse_au_psi(reference, profil, tmp_path, capsys):
    db = _journal(tmp_path / "j.db", profil, n=1200)
    code, _ = _lancer(reference, db, tmp_path)
    texte = capsys.readouterr().out
    assert "Test de dérive : psi (choisi selon le volume)" in texte
    assert "Dérive du jeu de données : non" in texte and code == 0


def test_resume_par_variable(reference, profil, tmp_path):
    db = _journal(tmp_path / "j.db", profil, modifs=DECALAGE)
    colonnes = rapport.variables_suivies(10) + ["probability"]
    snapshot = rapport.construire_rapport(pd.read_csv(reference, usecols=colonnes, float_precision="round_trip"),
                                          rapport.donnees_de_production(Journal(db), 1, colonnes),
                                          rapport.types_des_variables())
    bilan = rapport.resume(snapshot)
    assert set(bilan["columns"]) == set(colonnes)
    assert bilan["columns"]["EXT_SOURCE_MEAN"]["drift"] is True
    assert bilan["columns"]["EXT_SOURCE_MEAN"]["method"]          # test choisi par Evidently
    assert 0 < bilan["drifted_share"] < 1


def test_seules_les_predictions_reussies_de_la_periode(reference, profil, tmp_path):
    db = _journal(tmp_path / "j.db", profil, n=100)
    _journal(db, profil, n=500, statut="invalid")
    production = rapport.donnees_de_production(Journal(db), 1, ["EXT_SOURCE_MEAN", "probability"])
    assert len(production) == 100


def test_variables_suivies_par_importance():
    assert rapport.variables_suivies(3)[0] == "EXT_SOURCE_MEAN"
    assert len(rapport.variables_suivies(0)) == 458


def test_journal_absent(reference, tmp_path, capsys):
    assert rapport.main(["--db", str(tmp_path / "absent.db"), "--reference", str(reference)]) == 2
    assert "Fichier introuvable" in capsys.readouterr().err


def test_reference_absente(profil, tmp_path, capsys):
    db = _journal(tmp_path / "j.db", profil, n=1)
    assert rapport.main(["--db", str(db), "--reference", str(tmp_path / "absente.csv")]) == 2
    assert "build_reference_profile.py" in capsys.readouterr().err


def test_trop_peu_de_predictions(reference, profil, tmp_path, capsys):
    code, _ = _lancer(reference, _journal(tmp_path / "j.db", profil, n=10), tmp_path)
    assert code == 2 and "10 prédictions" in capsys.readouterr().err
