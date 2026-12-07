"""Tests unitaires de app/model.py : préparation des données et logique de décision.

Pas d'appel HTTP ni d'inférence : seules les métadonnées du modèle sont lues.
"""
import numpy as np
import pytest

from app.model import build_frame, decide, get_threshold, load_metadata


@pytest.mark.parametrize("proba, attendu", [
    (0.0, "accordé"),
    (0.2, "accordé"),
    (0.5099, "accordé"),
    (0.51, "refusé"),   # au seuil : refusé
    (0.9, "refusé"),
    (1.0, "refusé"),
])
def test_decide(proba, attendu):
    assert decide(proba, 0.51) == attendu


def test_get_threshold_par_defaut():
    assert get_threshold() == pytest.approx(load_metadata()["decision_threshold"])


def test_get_threshold_surcharge(monkeypatch):
    monkeypatch.setenv("DECISION_THRESHOLD", "0.3")
    assert get_threshold() == pytest.approx(0.3)


def test_metadata_coherentes():
    meta = load_metadata()
    noms = [f["name"] for f in meta["features"]]
    assert meta["n_features"] == len(noms) == len(set(noms))
    assert {f["type"] for f in meta["features"]} <= {"numeric", "categorical"}
    assert 0 < meta["decision_threshold"] < 1


def test_build_frame_colonnes_et_types():
    features = load_metadata()["features"]
    df = build_frame([{"AMT_INCOME_TOTAL": 100000, "CODE_GENDER": "F"}])

    assert list(df.columns) == [f["name"] for f in features]
    numeriques = [f["name"] for f in features if f["type"] == "numeric"]
    assert all(df[c].dtype == "float64" for c in numeriques)
    assert df.loc[0, "AMT_INCOME_TOTAL"] == 100000.0
    assert df.loc[0, "CODE_GENDER"] == "F"


def test_build_frame_variables_absentes_manquantes():
    df = build_frame([{}])
    assert len(df) == 1
    assert df.isna().all(axis=None)


def test_build_frame_manquants_en_nan():
    df = build_frame([{"CODE_GENDER": None, "AMT_INCOME_TOTAL": None}])
    valeur = df.loc[0, "CODE_GENDER"]
    assert isinstance(valeur, float) and np.isnan(valeur)  # NaN et pas None (cf. SimpleImputer)
    assert np.isnan(df.loc[0, "AMT_INCOME_TOTAL"])


def test_build_frame_plusieurs_clients(examples):
    df = build_frame(examples["clients"])
    assert len(df) == len(examples["clients"])
