"""Tests de la préparation des données et de la logique de décision."""
import numpy as np
import pytest

from app.model import build_frame, decide, load_metadata, predict_proba


def test_build_frame_colonnes_et_types():
    features = load_metadata()["features"]
    df = build_frame([{"AMT_INCOME_TOTAL": 100000, "CODE_GENDER": "F"}])

    assert list(df.columns) == [f["name"] for f in features]
    numeriques = [f["name"] for f in features if f["type"] == "numeric"]
    assert all(df[c].dtype == "float64" for c in numeriques)
    assert df.loc[0, "AMT_INCOME_TOTAL"] == 100000.0
    assert df.loc[0, "CODE_GENDER"] == "F"


def test_build_frame_manquants_en_nan():
    df = build_frame([{"CODE_GENDER": None, "AMT_INCOME_TOTAL": None}])
    assert df["CODE_GENDER"].isna().all()
    valeur = df.loc[0, "CODE_GENDER"]
    assert isinstance(valeur, float) and np.isnan(valeur)  # NaN et pas None (cf. SimpleImputer)
    assert np.isnan(df.loc[0, "AMT_INCOME_TOTAL"])


def test_categorielle_manquante_traitee_comme_a_l_entrainement(examples):
    """À l'entraînement, une catégorielle manquante devient "MANQUANT" : une valeur null
    envoyée à l'API doit donner la même prédiction que "MANQUANT"."""
    client = examples["clients"][0]
    assert client["FONDKAPREMONT_MODE"] is None
    p_null = predict_proba([client])[0]
    p_manquant = predict_proba([{**client, "FONDKAPREMONT_MODE": "MANQUANT"}])[0]
    assert p_null == pytest.approx(p_manquant, abs=1e-12)


def test_predict_proba_plusieurs_clients(examples):
    probas = predict_proba(examples["clients"])
    np.testing.assert_allclose(probas, examples["expected_probabilities"], atol=1e-9)


@pytest.mark.parametrize("proba, attendu", [(0.2, "accordé"), (0.51, "refusé"), (0.9, "refusé")])
def test_decide(proba, attendu):
    assert decide(proba, 0.51) == attendu
