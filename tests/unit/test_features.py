"""Tests unitaires de app/features.py : formulaire <-> variables du modèle."""
import pytest

from app.features import CHAMPS_FORMULAIRE, JOURS_PAR_AN, features_vers_formulaire, formulaire_vers_features
from app.model import load_metadata

VARIABLES = {f["name"] for f in load_metadata()["features"]}


def _egal(a, b):
    if a is None or b is None or isinstance(a, str) or isinstance(b, str):
        return a == b
    return a == pytest.approx(b, rel=1e-8, abs=1e-12)


def test_formules_identiques_au_notebook(examples):
    """Les variables des clients d'exemple ont été calculées par le notebook : en repartant de
    leurs valeurs brutes, le formulaire doit recalculer exactement les mêmes variables."""
    for client in examples["clients"]:
        recalcule = formulaire_vers_features(features_vers_formulaire(client), base=client, variables=VARIABLES)
        assert set(recalcule) == set(client)
        differences = {k: (client[k], recalcule[k]) for k in client if not _egal(client[k], recalcule[k])}
        assert differences == {}


def test_conversions_d_unites():
    f = formulaire_vers_features({"age": 40, "anciennete": 5})
    assert f["DAYS_BIRTH"] == pytest.approx(-40 * JOURS_PAR_AN)
    assert f["DAYS_EMPLOYED"] == pytest.approx(-5 * JOURS_PAR_AN)


def test_sans_emploi_donne_anciennete_manquante():
    f = formulaire_vers_features({"age": 70, "anciennete": None})
    assert f["DAYS_EMPLOYED"] is None
    assert f["EMPLOYED_AGE_RATIO"] is None


def test_ratios_du_credit():
    f = formulaire_vers_features({"credit": 200_000, "annuite": 20_000, "prix_bien": 180_000, "revenu": 100_000})
    assert f["CREDIT_TERM"] == pytest.approx(0.1)
    assert f["CREDIT_INCOME_RATIO"] == pytest.approx(2)
    assert f["ANNUITY_INCOME_RATIO"] == pytest.approx(0.2)
    assert f["GOODS_CREDIT_RATIO"] == pytest.approx(0.9)


@pytest.mark.parametrize("saisie", [{"credit": 0, "annuite": 1000}, {"credit": None, "annuite": 1000}])
def test_division_impossible_donne_manquant(saisie):
    assert formulaire_vers_features(saisie)["CREDIT_TERM"] is None


def test_scores_externes():
    f = formulaire_vers_features({"ext_source_1": 0.2, "ext_source_2": None, "ext_source_3": 0.6})
    assert f["EXT_SOURCE_MEAN"] == pytest.approx(0.4)
    assert (f["EXT_SOURCE_MIN"], f["EXT_SOURCE_MAX"], f["EXT_SOURCE_NB_NAN"]) == (0.2, 0.6, 1)


def test_scores_externes_tous_inconnus():
    f = formulaire_vers_features({})
    assert f["EXT_SOURCE_MEAN"] is None and f["EXT_SOURCE_NB_NAN"] == 3


@pytest.mark.parametrize("vide", [None, "", float("nan")])
def test_saisie_vide_est_manquante(vide):
    assert formulaire_vers_features({"revenu": vide})["AMT_INCOME_TOTAL"] is None


def test_historique_du_client_de_depart_conserve(examples):
    client = examples["clients"][0]
    f = formulaire_vers_features({"revenu": 1}, base=client)
    assert f["BUREAU_COUNT"] == client["BUREAU_COUNT"]          # non couvert par le formulaire
    assert f["AMT_INCOME_TOTAL"] == 1                            # remplacé par la saisie


def test_ratio_avec_les_credits_precedents(examples):
    """Doubler le montant demandé double le ratio avec la moyenne des crédits précédents."""
    client = examples["clients"][0]
    saisie = features_vers_formulaire(client)
    saisie["credit"] *= 2
    assert formulaire_vers_features(saisie, base=client)["CREDIT_VS_PREV_RATIO"] == \
        pytest.approx(2 * client["CREDIT_VS_PREV_RATIO"])


def test_filtre_sur_les_variables_du_modele():
    f = formulaire_vers_features({"credit": 1000, "revenu": 10}, variables=VARIABLES)
    assert set(f) <= VARIABLES
    assert "INCOME_PER_PERSON" not in f   # calculée par le notebook mais retirée du modèle


def test_formulaire_complet_depuis_un_client(examples):
    saisie = features_vers_formulaire(examples["clients"][0])
    assert set(saisie) == set(CHAMPS_FORMULAIRE)
    assert saisie["age"] > 18
