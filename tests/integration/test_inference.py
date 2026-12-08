"""Chemin de prédiction rapide (app/model.py) : exactement les probabilités du pipeline scikit-learn.

Comparaison sur des clients synthétiques variés, tirés selon les distributions des données
d'entraînement (models/reference_profile.json) : valeurs manquantes (None et NaN), valeurs exactement
sur les seuils des déciles, toutes les modalités. La comparaison sur les vrais clients du holdout
(avec la cible : AUC, coût métier, biais) est faite par scripts/benchmark_inference.py.
"""
import json
import logging
import statistics
import time

import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.config import MODELS_DIR
from app.model import (
    PETIT_LOT,
    PreparationRapide,
    build_frame,
    load_model,
    load_preparation_rapide,
    predict_proba,
    predict_proba_pipeline,
    score,
)


def clients_synthetiques(n: int, graine: int = 0) -> list[dict]:
    profil = json.loads((MODELS_DIR / "reference_profile.json").read_text(encoding="utf-8"))["features"]
    rng = np.random.default_rng(graine)
    clients = []
    for _ in range(n):
        client = {}
        for nom, f in profil.items():
            proportions = np.asarray(f["proportions"], dtype=float) + 1e-3   # toutes les cases possibles
            case = rng.choice(len(proportions), p=proportions / proportions.sum())
            if case == len(proportions) - 1:            # dernière case : valeur manquante
                client[nom] = None if rng.random() < 0.5 else float("nan")
            elif f["type"] == "categorical":
                client[nom] = f["categories"][case]
            else:
                bornes = f["edges"] or [0.0]
                largeur = (bornes[-1] - bornes[0]) or 1.0
                bas = bornes[case - 1] if case > 0 else bornes[0] - largeur
                haut = bornes[case] if case < len(bornes) else bornes[-1] + largeur
                # un tiers des valeurs exactement sur une borne (seuils de coupure des arbres)
                client[nom] = float(rng.choice([bas, haut]) if rng.random() < 1 / 3 else rng.uniform(bas, haut))
        clients.append(client)
    return clients


@pytest.fixture
def chemin_rapide_recalcule():
    """Le chemin rapide est vérifié une fois puis gardé en cache : recalculé pour ce test."""
    load_preparation_rapide.cache_clear()
    yield
    load_preparation_rapide.cache_clear()


def test_chemin_rapide_actif_pour_le_modele_livre():
    assert load_preparation_rapide() is not None


def test_memes_probabilites_que_le_pipeline_sur_un_lot():
    clients = clients_synthetiques(2000)
    assert len(clients) >= PETIT_LOT   # lot prédit sur plusieurs threads
    rapide, reference = predict_proba(clients), predict_proba_pipeline(clients)
    assert np.array_equal(rapide, reference)
    assert 0.05 < np.std(reference)    # clients variés, pas tous notés pareil


def test_memes_probabilites_client_par_client():
    for client in clients_synthetiques(40, graine=1):
        assert predict_proba([client])[0] == predict_proba_pipeline([client])[0]


def test_matrice_identique_au_pretraitement_du_pipeline():
    clients = clients_synthetiques(300, graine=2)
    attendu = load_model()[:-1].transform(build_frame(clients))
    np.testing.assert_array_equal(load_preparation_rapide().matrice(clients), attendu)


@pytest.mark.parametrize("modification", [
    {"CODE_GENDER": "inconnue"},              # modalité inconnue : zéros, comme handle_unknown="ignore"
    {"FONDKAPREMONT_MODE": "MANQUANT"},       # valeur d'imputation passée directement
    {"AMT_INCOME_TOTAL": 150000},             # entier
    {"EXT_SOURCE_1": float("nan"), "NAME_CONTRACT_TYPE": float("nan")},
])
def test_cas_particuliers_comme_le_pipeline(examples, modification):
    client = {**examples["clients"][0], **modification}
    assert predict_proba([client])[0] == predict_proba_pipeline([client])[0]


def test_variables_absentes_comme_le_pipeline():
    assert predict_proba([{}])[0] == predict_proba_pipeline([{}])[0]


def test_latence_d_une_prediction(examples):
    """Garde-fou contre un retour au chemin lent (plus de 100 ms par client) : borne très large,
    pour ne pas dépendre de la machine (environ 0,2 ms mesuré, voir docs/optimisation.md)."""
    client = examples["clients"][0]
    score(client)
    durees = []
    for _ in range(50):
        debut = time.perf_counter()
        score(client)
        durees.append((time.perf_counter() - debut) * 1000)
    assert statistics.median(durees) < 20


# ---------- Repli sur le pipeline complet ----------

def _jouet():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=200), "b": rng.normal(size=200)})
    y = (X["a"] + rng.normal(size=200) > 0).astype(int)
    return X, y


def test_pipeline_d_une_autre_forme_refuse():
    X, y = _jouet()
    regression = Pipeline([("prep", StandardScaler()), ("modele", LogisticRegression())]).fit(X, y)
    with pytest.raises(ValueError, match="ColumnTransformer"):
        PreparationRapide.depuis_pipeline(regression)
    standardise = Pipeline([
        ("prep", ColumnTransformer([("num", StandardScaler(), ["a", "b"])])),
        ("modele", LGBMClassifier(n_estimators=5, verbose=-1)),
    ]).fit(X, y)
    with pytest.raises(ValueError, match="non prise en charge"):
        PreparationRapide.depuis_pipeline(standardise)


def test_repli_si_le_pipeline_n_est_pas_pris_en_charge(monkeypatch, caplog, examples, chemin_rapide_recalcule):
    def refuse(_pipeline):
        raise ValueError("forme inattendue")
    monkeypatch.setattr(PreparationRapide, "depuis_pipeline", staticmethod(refuse))
    with caplog.at_level(logging.WARNING, logger="credit_scoring"):
        assert load_preparation_rapide() is None
    assert "pipeline complet" in caplog.text and "forme inattendue" in caplog.text
    client = examples["clients"][0]
    assert predict_proba([client])[0] == predict_proba_pipeline([client])[0]


def test_repli_si_les_probabilites_different(monkeypatch, caplog, chemin_rapide_recalcule):
    original = PreparationRapide.predict_proba
    monkeypatch.setattr(PreparationRapide, "predict_proba", lambda self, clients: original(self, clients) + 1e-6)
    with caplog.at_level(logging.WARNING, logger="credit_scoring"):
        assert load_preparation_rapide() is None
    assert "probabilités différentes" in caplog.text
