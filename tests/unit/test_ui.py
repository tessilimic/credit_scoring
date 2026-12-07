"""Tests unitaires des fonctions de l'interface web (sans navigateur ni modèle)."""
import pytest

from app.features import CHAMPS_FORMULAIRE
from app.ui import NOUVEAU, VALEURS_NOUVEAU, carte_resultat, profils, valeurs_formulaire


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
