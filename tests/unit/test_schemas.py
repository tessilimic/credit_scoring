"""Tests unitaires des schémas Pydantic (validation des entrées, sans passer par HTTP)."""
import pytest
from pydantic import ValidationError

from app.model import load_metadata
from app.schemas import ClientFeatures, Prediction


def test_client_un_champ_par_variable_du_modele():
    alias = {champ.alias for champ in ClientFeatures.model_fields.values()}
    assert alias == {f["name"] for f in load_metadata()["features"]}


def test_client_valide_restitue_les_noms_d_origine(examples):
    client = ClientFeatures.model_validate(examples["clients"][0])
    assert client.model_dump(by_alias=True) == examples["clients"][0]


def test_client_vide_accepte():
    assert all(v is None for v in ClientFeatures.model_validate({}).model_dump().values())


def test_variable_inconnue_rejetee():
    with pytest.raises(ValidationError):
        ClientFeatures.model_validate({"VARIABLE_INCONNUE": 1})


def test_mauvais_type_rejete():
    with pytest.raises(ValidationError):
        ClientFeatures.model_validate({"AMT_INCOME_TOTAL": "beaucoup"})


@pytest.mark.parametrize("donnees", [
    {"probability": 1.2, "decision": "refusé", "threshold": 0.51},
    {"probability": 0.3, "decision": "peut-être", "threshold": 0.51},
])
def test_prediction_invalide_rejetee(donnees):
    with pytest.raises(ValidationError):
        Prediction(**donnees)
