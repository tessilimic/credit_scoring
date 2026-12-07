"""Tests d'intégration de l'interface web : servie par l'API, avec le vrai modèle."""
import gradio as gr
import pytest

from app.features import CHAMPS_FORMULAIRE
from app.model import categories, score
from app.ui import NOUVEAU, evaluer, valeurs_formulaire


def _evaluer_nouveau(**modifications):
    valeurs = dict(zip(CHAMPS_FORMULAIRE, valeurs_formulaire(NOUVEAU)), **modifications)
    return evaluer(NOUVEAU, *[valeurs[c] for c in CHAMPS_FORMULAIRE])


def test_interface_servie(client):
    response = client.get("/ui/")
    assert response.status_code == 200
    assert "gradio" in response.text.lower()


def test_configuration_de_l_interface(client):
    response = client.get("/ui/config")
    assert response.status_code == 200
    assert response.json()["title"] == "Credit Scoring"


def test_client_exemple_donne_le_meme_score_que_l_api(examples):
    """Évaluer un client d'exemple sans rien modifier : même probabilité que /predict
    (à l'arrondi près de l'affichage de l'âge et de l'ancienneté)."""
    for i, attendu in enumerate(examples["expected_probabilities"], 1):
        depart = f"Client exemple n°{i}"
        _, resultat, _ = evaluer(depart, *valeurs_formulaire(depart))
        assert resultat["probability"] == pytest.approx(attendu, abs=1e-3)


def test_nouveau_client(client):
    carte, resultat, variables = evaluer(NOUVEAU, *valeurs_formulaire(NOUVEAU))
    assert 0 <= resultat["probability"] <= 1
    assert f"Crédit {resultat['decision']}" in carte
    assert variables["EXT_SOURCE_MEAN"] == pytest.approx(0.5)
    # Même résultat que l'endpoint /predict avec les mêmes variables
    reponse = client.post("/predict", json={k: v for k, v in variables.items()}).json()
    assert reponse["probability"] == pytest.approx(resultat["probability"], abs=1e-12)


def test_meilleurs_scores_externes_baissent_le_risque():
    valeurs = dict(zip(CHAMPS_FORMULAIRE, valeurs_formulaire(NOUVEAU)))
    risques = []
    for note in (0.2, 0.8):
        valeurs.update(ext_source_1=note, ext_source_2=note, ext_source_3=note)
        risques.append(evaluer(NOUVEAU, *[valeurs[c] for c in CHAMPS_FORMULAIRE])[1]["probability"])
    assert risques[1] < risques[0]


def test_listes_deroulantes_alimentees_par_le_modele():
    assert "Cash loans" in categories("NAME_CONTRACT_TYPE")
    assert "MANQUANT" not in categories("CODE_GENDER")
    with pytest.raises(KeyError):
        categories("AMT_INCOME_TOTAL")


def test_score_coherent():
    resultat = score({})
    assert resultat["decision"] in ("accordé", "refusé")


# ---------- Saisies invalides : message d'erreur au lieu d'un score ----------

@pytest.mark.parametrize("modifications, message", [
    ({"revenu": None}, "« Revenu annuel » est obligatoire"),                     # champ obligatoire manquant
    ({"genre": None}, "« Genre » est obligatoire"),
    ({"ext_source_1": None, "ext_source_2": None, "ext_source_3": None}, "Au moins un score externe"),
    ({"age": -5}, "« Âge (années) » doit être au moins 18"),                     # hors plage
    ({"revenu": -1000}, "« Revenu annuel » doit être strictement positif"),
    ({"ext_source_2": 1.5}, "« Score externe 2 » doit être au plus 1"),
])
def test_saisie_invalide_affiche_une_erreur(modifications, message):
    with pytest.raises(gr.Error) as exc:
        _evaluer_nouveau(**modifications)
    assert message in exc.value.message


def test_valeur_refusee_par_l_api_affiche_une_erreur():
    """Dernier filet de sécurité : une valeur que seul le schéma de l'API refuse (ici une
    modalité inconnue, impossible à choisir dans la liste déroulante) est aussi signalée."""
    with pytest.raises(gr.Error) as exc:
        _evaluer_nouveau(genre="Z")
    assert "CODE_GENDER" in exc.value.message


def test_saisie_valide_donne_un_score():
    _, resultat, _ = _evaluer_nouveau()
    assert 0 <= resultat["probability"] <= 1
