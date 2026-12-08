"""Tests unitaires de app/config.py : paramètres du service et métadonnées du modèle."""
import json

import pytest
from pydantic import ValidationError

from app.config import MODELS_DIR, ModelMetadata, Settings, load_feature_descriptions, load_metadata


# ---------- Paramètres (variables d'environnement) ----------

def test_parametres_par_defaut():
    settings = Settings()
    assert settings.model_path == MODELS_DIR / "model.joblib"
    assert settings.decision_threshold is None


def test_seuil_lu_dans_l_environnement(monkeypatch):
    monkeypatch.setenv("DECISION_THRESHOLD", "0.3")
    assert Settings().decision_threshold == pytest.approx(0.3)


@pytest.mark.parametrize("seuil", ["1.5", "0", "1", "-0.2", "abc", "nan"])
def test_seuil_invalide_refuse(monkeypatch, seuil):
    monkeypatch.setenv("DECISION_THRESHOLD", seuil)
    with pytest.raises(ValidationError, match="decision_threshold"):
        Settings()


@pytest.mark.parametrize("variable", ["MODEL_PATH", "MODEL_METADATA_PATH"])
def test_fichier_absent_refuse(monkeypatch, tmp_path, variable):
    monkeypatch.setenv(variable, str(tmp_path / "absent.joblib"))
    with pytest.raises(ValidationError, match="does not point to a file"):
        Settings()


# ---------- Métadonnées du modèle ----------

@pytest.fixture
def metadata_valides() -> dict:
    return json.loads((MODELS_DIR / "model_metadata.json").read_text(encoding="utf-8"))


def test_metadata_du_modele_valides():
    meta = load_metadata()
    assert meta.n_features == len(meta.feature_names) == 458
    assert 0 < meta.decision_threshold < 1
    assert meta.feature("CODE_GENDER").categories == ["F", "M"]
    with pytest.raises(KeyError):
        meta.feature("INCONNUE")


@pytest.mark.parametrize("modification, message", [
    (lambda m: m.update(n_features=12), "n_features"),
    (lambda m: m["features"].append(dict(m["features"][0])), "double"),
    (lambda m: m.update(decision_threshold=1.2), "decision_threshold"),
    (lambda m: m["features"][0].update(type="texte"), "type"),
    (lambda m: next(f for f in m["features"] if f["type"] == "categorical").pop("categories"), "sans modalités"),
    (lambda m: next(f for f in m["features"] if f["type"] == "numeric").update(categories=["a"]), "avec des modalités"),
    (lambda m: m.pop("versions"), "versions"),
])
def test_metadata_incoherentes_refusees(metadata_valides, modification, message):
    modification(metadata_valides)
    if message == "double":
        metadata_valides["n_features"] += 1
    with pytest.raises(ValidationError, match=message):
        ModelMetadata.model_validate(metadata_valides)


def test_metadata_invalides_detectees_au_chargement(monkeypatch, tmp_path, metadata_valides):
    chemin = tmp_path / "model_metadata.json"
    chemin.write_text(json.dumps({**metadata_valides, "decision_threshold": 7}), encoding="utf-8")
    monkeypatch.setenv("MODEL_METADATA_PATH", str(chemin))
    with pytest.raises(ValidationError):
        load_metadata()


# ---------- Descriptions des variables ----------

def test_toutes_les_variables_sont_decrites():
    assert set(load_feature_descriptions()) == set(load_metadata().feature_names)


def test_descriptions_absentes_toleres(monkeypatch, tmp_path):
    monkeypatch.setenv("FEATURE_DESCRIPTIONS_PATH", str(tmp_path / "absent.json"))
    assert load_feature_descriptions() == {}
