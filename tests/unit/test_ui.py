"""Tests unitaires des fonctions de l'interface web (sans navigateur ni modèle)."""
import gradio as gr
import pytest

from app.features import CHAMPS_FORMULAIRE
from app.ui import (NOUVEAU, REGLES, VALEURS_NOUVEAU, carte_resultat, profils, valeurs_formulaire,
                    verifier_formulaire)


@pytest.fixture
def saisie_valide() -> dict:
    return dict(VALEURS_NOUVEAU)


def test_profils(examples):
    p = profils()
    assert p[NOUVEAU] == {}
    assert len(p) == 1 + len(examples["clients"])


def test_valeurs_nouveau_client():
    assert valeurs_formulaire(NOUVEAU) == [VALEURS_NOUVEAU.get(c) for c in CHAMPS_FORMULAIRE]
    assert set(VALEURS_NOUVEAU) == set(CHAMPS_FORMULAIRE)


def test_valeurs_client_exemple_arrondies():
    valeurs = dict(zip(CHAMPS_FORMULAIRE, valeurs_formulaire("Client exemple n°1")))
    assert valeurs["age"] == round(valeurs["age"], 2)
    assert valeurs["revenu"] is not None


@pytest.mark.parametrize("decision, couleur", [("accordé", "#1b7f3b"), ("refusé", "#b3261e")])
def test_carte_resultat(decision, couleur):
    html = carte_resultat({"probability": 0.237, "decision": decision, "threshold": 0.51})
    assert f"Crédit {decision}" in html
    assert "23.7%" in html and "51%" in html
    assert couleur in html


def test_regles_pour_chaque_champ_du_formulaire():
    assert set(REGLES) == set(CHAMPS_FORMULAIRE)


def test_saisie_valide_sans_erreur(saisie_valide):
    assert verifier_formulaire(saisie_valide) == []


def test_clients_d_exemple_valides():
    for depart in profils():
        assert verifier_formulaire(dict(zip(CHAMPS_FORMULAIRE, valeurs_formulaire(depart)))) == []


@pytest.mark.parametrize("champ", ["revenu", "annuite", "age", "genre", "type_contrat"])
@pytest.mark.parametrize("vide", [None, ""])
def test_champ_obligatoire_manquant(saisie_valide, champ, vide):
    saisie_valide[champ] = vide
    assert verifier_formulaire(saisie_valide) == [f"« {REGLES[champ].libelle} » est obligatoire."]


def test_aucun_score_externe(saisie_valide):
    saisie_valide.update(ext_source_1=None, ext_source_2=None, ext_source_3=None)
    assert verifier_formulaire(saisie_valide) == ["Au moins un score externe est obligatoire."]


@pytest.mark.parametrize("champ, valeur, attendu", [
    ("age", -5, "au moins 18"),
    ("age", 150, "au plus 100"),
    ("revenu", -1000, "strictement positif"),
    ("revenu", 0, "strictement positif"),
    ("credit", 0, "strictement positif"),
    ("annuite", -1, "strictement positif"),
    ("ext_source_1", 1.5, "au plus 1"),
    ("ext_source_2", -0.2, "au moins 0"),
    ("anciennete", -3, "au moins 0"),
    ("membres_foyer", 0, "au moins 1"),
    ("enfants", -1, "au moins 0"),
])
def test_valeur_hors_plage(saisie_valide, champ, valeur, attendu):
    saisie_valide[champ] = valeur
    erreurs = verifier_formulaire(saisie_valide)
    assert len(erreurs) == 1
    assert REGLES[champ].libelle in erreurs[0] and attendu in erreurs[0]


def test_plusieurs_erreurs_signalees_ensemble(saisie_valide):
    saisie_valide.update(age=-5, revenu=None, ext_source_1=7)
    assert len(verifier_formulaire(saisie_valide)) == 3


def test_champs_numeriques_bornes_par_gradio():
    """Gradio refuse aussi, côté navigateur/serveur, une valeur hors des bornes du champ."""
    age = gr.Number(minimum=REGLES["age"].minimum, maximum=REGLES["age"].maximum)
    with pytest.raises(gr.Error, match="less than minimum"):
        age.preprocess(-5)
    assert age.preprocess(40) == 40


@pytest.mark.parametrize("champ, obligatoire, minimum, strictement_positif, maximum", [
    ("age", True, 18, False, 100),            # DAYS_BIRTH entre -100 et -18 ans, converti en années
    ("anciennete", False, 0, False, 100),     # DAYS_EMPLOYED entre -100 ans et 0
    ("revenu", True, 0, True, None),          # AMT_INCOME_TOTAL > 0
    ("annuite", True, 0, True, None),
    ("ext_source_1", False, 0, False, 1),
    ("membres_foyer", False, 1, False, None),
    ("genre", True, None, False, None),       # catégorielle obligatoire
    ("credit", False, 0, True, None),         # pas une variable du modèle : règle propre au formulaire
])
def test_regles_deduites_de_l_api(champ, obligatoire, minimum, strictement_positif, maximum):
    r = REGLES[champ]
    assert (r.obligatoire, r.minimum, r.strictement_positif, r.maximum) ==         (obligatoire, minimum, strictement_positif, maximum)


def test_regles_suivent_les_bornes_de_l_api(monkeypatch):
    """Modifier une borne de l'API modifie la règle du formulaire : une seule source de vérité."""
    import app.ui as ui
    monkeypatch.setitem(ui.BORNES, "AMT_INCOME_TOTAL", {"ge": 1000})
    assert ui.regle("revenu").minimum == 1000 and not ui.regle("revenu").strictement_positif
