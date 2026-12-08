"""Tests unitaires des schémas Pydantic : validation des entrées, sans passer par HTTP.

Trois familles de cas : champs obligatoires manquants, valeurs hors plage, types incorrects.
"""
import pytest
from pydantic import ValidationError

from app.model import load_metadata
from app.schemas import BORNES, CHAMPS_OBLIGATOIRES, JOURS_PAR_AN, SCORES_EXTERNES, ClientFeatures, Prediction

FEATURES = {f.name: f for f in load_metadata().features}


@pytest.fixture
def client_valide(examples) -> dict:
    return dict(examples["clients"][0])


def _champs_en_erreur(donnees: dict) -> set[str]:
    with pytest.raises(ValidationError) as exc:
        ClientFeatures.model_validate(donnees)
    return {str(err["loc"][0]) if err["loc"] else "client" for err in exc.value.errors()}


# ---------- Configuration ----------

def test_un_champ_par_variable_du_modele():
    alias = {champ.alias for champ in ClientFeatures.model_fields.values()}
    assert alias == set(FEATURES)


def test_regles_portent_sur_des_variables_du_modele():
    assert CHAMPS_OBLIGATOIRES <= set(FEATURES)
    assert set(BORNES) <= set(FEATURES)
    assert set(SCORES_EXTERNES) <= set(FEATURES)


def test_modalites_connues_pour_chaque_categorielle():
    for f in FEATURES.values():
        if f.type == "categorical":
            assert f.categories and "MANQUANT" not in f.categories


# ---------- Cas valides ----------

def test_clients_d_exemple_valides(examples):
    for client in examples["clients"]:
        ClientFeatures.model_validate(client)


def test_client_valide_restitue_les_noms_d_origine(client_valide):
    client = ClientFeatures.model_validate(client_valide)
    assert client.model_dump(by_alias=True) == client_valide


def test_variables_optionnelles_peuvent_etre_absentes(client_valide):
    minimal = {k: client_valide[k] for k in CHAMPS_OBLIGATOIRES} | {"EXT_SOURCE_2": 0.5}
    dump = ClientFeatures.model_validate(minimal).model_dump(by_alias=True)
    assert dump["AMT_GOODS_PRICE"] is None


def test_un_seul_score_externe_suffit(client_valide):
    ClientFeatures.model_validate({**client_valide, "EXT_SOURCE_1": None, "EXT_SOURCE_2": None, "EXT_SOURCE_3": 0.4})


@pytest.mark.parametrize("variable, valeur", [
    ("DAYS_BIRTH", -18 * JOURS_PAR_AN),      # 18 ans pile
    ("DAYS_BIRTH", -100 * JOURS_PAR_AN),     # 100 ans pile
    ("EXT_SOURCE_2", 0.0),
    ("EXT_SOURCE_2", 1.0),
    ("DAYS_EMPLOYED", 0.0),
    ("CNT_CHILDREN", 0),
    ("AMT_INCOME_TOTAL", 150000),            # entier accepté pour un nombre
])
def test_valeurs_aux_limites_acceptees(client_valide, variable, valeur):
    ClientFeatures.model_validate({**client_valide, variable: valeur})


# ---------- Champs obligatoires manquants ----------

def test_client_vide_refuse_avec_tous_les_champs_obligatoires():
    assert _champs_en_erreur({}) == CHAMPS_OBLIGATOIRES


@pytest.mark.parametrize("champ", sorted(CHAMPS_OBLIGATOIRES))
@pytest.mark.parametrize("absence", ["supprime", "null"])
def test_champ_obligatoire_manquant(client_valide, champ, absence):
    if absence == "supprime":
        del client_valide[champ]
    else:
        client_valide[champ] = None
    assert _champs_en_erreur(client_valide) == {champ}


def test_aucun_score_externe(client_valide):
    sans_score = {**client_valide, **{v: None for v in SCORES_EXTERNES}}
    with pytest.raises(ValidationError, match="Au moins un score externe"):
        ClientFeatures.model_validate(sans_score)


# ---------- Valeurs hors plage ----------

@pytest.mark.parametrize("variable, valeur", [
    ("DAYS_BIRTH", 5 * JOURS_PAR_AN),        # âge de -5 ans
    ("DAYS_BIRTH", -10 * JOURS_PAR_AN),      # 10 ans : mineur
    ("DAYS_BIRTH", -120 * JOURS_PAR_AN),     # 120 ans
    ("AMT_INCOME_TOTAL", -1000),
    ("AMT_INCOME_TOTAL", 0),
    ("AMT_ANNUITY", -1),
    ("AMT_GOODS_PRICE", 0),
    ("EXT_SOURCE_1", 1.5),
    ("EXT_SOURCE_3", -0.1),
    ("EXT_SOURCE_MEAN", 2),
    ("DAYS_EMPLOYED", 100),                  # ancienneté négative
    ("CNT_CHILDREN", -1),
    ("CNT_FAM_MEMBERS", 0),
    ("OWN_CAR_AGE", -2),
    ("CREDIT_TERM", -0.05),
])
def test_valeur_hors_plage(client_valide, variable, valeur):
    assert _champs_en_erreur({**client_valide, variable: valeur}) == {variable}


# ---------- Types incorrects ----------

@pytest.mark.parametrize("valeur", ["beaucoup", "150000", True, [150000], {"montant": 150000}])
def test_nombre_attendu(client_valide, valeur):
    assert _champs_en_erreur({**client_valide, "AMT_INCOME_TOTAL": valeur}) == {"AMT_INCOME_TOTAL"}


@pytest.mark.parametrize("valeur", ["Z", "f", "", 1, True])
def test_modalite_inconnue_ou_mauvais_type(client_valide, valeur):
    assert _champs_en_erreur({**client_valide, "CODE_GENDER": valeur}) == {"CODE_GENDER"}


def test_variable_inconnue_rejetee(client_valide):
    assert _champs_en_erreur({**client_valide, "VARIABLE_INCONNUE": 1}) == {"VARIABLE_INCONNUE"}



@pytest.mark.parametrize("valeur", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("variable", ["AMT_INCOME_TOTAL", "AMT_GOODS_PRICE", "BUREAU_COUNT"])
def test_nombre_non_fini_refuse(client_valide, variable, valeur):
    """NaN et Infinity sont refusés, y compris sur une variable sans bornes (BUREAU_COUNT)."""
    assert _champs_en_erreur({**client_valide, variable: valeur}) == {variable}


def test_descriptions_dans_le_schema():
    proprietes = ClientFeatures.model_json_schema(by_alias=True)["properties"]
    assert proprietes["AMT_INCOME_TOTAL"]["description"] == "Income of the client"
    assert all(p.get("description") for p in proprietes.values())

# ---------- Sortie ----------

@pytest.mark.parametrize("donnees", [
    {"probability": 1.2, "decision": "refusé", "threshold": 0.51},
    {"probability": 0.3, "decision": "peut-être", "threshold": 0.51},
])
def test_prediction_invalide_rejetee(donnees):
    with pytest.raises(ValidationError):
        Prediction(**donnees)
