"""Tests unitaires de l'analyse du journal : PSI, dérive des données, taux d'erreur, latence."""
import asyncio
import json
import logging
import math
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from pydantic import ValidationError

from app.config import load_metadata
from app.journal import Appel, Journal, get_journal, horodatage
from app.monitoring import (NB_INTERVALLES, ProfilVariable, Seuils, analyser, analyser_derive,
                            analyser_operations, bornes_quantiles, load_reference_profile, main, psi,
                            rapport, repartition, statistiques_latence, surveiller, verifier)

T0 = datetime(2026, 12, 1, 12, tzinfo=timezone.utc)


# ---------- Outils : appels simulés ----------

def _tirer(profil: ProfilVariable, n: int, rng: np.random.Generator) -> list:
    """n valeurs tirées selon la distribution de référence (un représentant par case)."""
    cases = rng.choice(len(profil.proportions), size=n, p=np.array(profil.proportions) / sum(profil.proportions))
    if profil.type == "categorical":
        return [None if c == len(profil.categories) else profil.categories[c] for c in cases]
    e = profil.edges
    representants = ([e[0]] + [(a + b) / 2 for a, b in zip(e, e[1:])] + [e[-1] + 1] if e else [0.0]) + [None]
    return [representants[c] for c in cases]


def _appels_selon_reference(profil, n: int, seed: int = 0, modifs: dict | None = None, **champs) -> list[dict]:
    """Prédictions réussies dont les entrées et probabilités suivent la distribution de référence."""
    rng = np.random.default_rng(seed)
    colonnes = {nom: _tirer(p, n, rng) for nom, p in profil.features.items()}
    probas = _tirer(profil.probability, n, rng)
    appels = []
    for i in range(n):
        entrees = {nom: valeurs[i] for nom, valeurs in colonnes.items() if valeurs[i] is not None}
        entrees.update(modifs or {})
        appels.append(_ligne(inputs={k: v for k, v in entrees.items() if v is not None},
                             probability=probas[i], **champs))
    return appels


def _ligne(status="ok", latency_ms=20.0, heure=0, **champs) -> dict:
    """Un appel tel que relu dans le journal."""
    return {"timestamp": horodatage(T0 + timedelta(hours=heure)), "status": status, "latency_ms": latency_ms,
            "inputs": None, "probability": None, **champs}


@pytest.fixture(scope="module")
def profil():
    load_reference_profile.cache_clear()
    p = load_reference_profile()
    load_reference_profile.cache_clear()
    assert p is not None, "models/reference_profile.json manquant"
    return p


# ---------- Calculs de base ----------

def test_bornes_quantiles_deciles():
    assert bornes_quantiles(np.arange(1, 101)) == pytest.approx([10.9 + 9.9 * i for i in range(9)])


def test_bornes_quantiles_variable_binaire_et_manquants():
    assert bornes_quantiles([0] * 90 + [1] * 10 + [np.nan] * 50) == [0.0, pytest.approx(0.1)]   # NaN ignorés
    bornes = bornes_quantiles([0] * 95 + [1] * 5)
    assert bornes == [0.0]                      # déciles fusionnés : une seule borne
    assert bornes_quantiles([np.nan, np.nan]) == []


def test_repartition_numerique_intervalles_fermes_a_droite():
    profil = ProfilVariable(type="numeric", edges=[0.0, 10.0], proportions=[0.25, 0.25, 0.25, 0.25])
    # ]-inf, 0] ; ]0, 10] ; ]10, +inf[ ; manquant
    courant = repartition([-5, 0, 0.1, 10, 11, None, float("nan"), 3], profil)
    assert courant.tolist() == pytest.approx([2 / 8, 3 / 8, 1 / 8, 2 / 8])


def test_repartition_categorielle():
    profil = ProfilVariable(type="categorical", categories=["F", "M"], proportions=[0.5, 0.4, 0.1])
    assert repartition(["F", "F", "M", None, "inconnue"], profil).tolist() == pytest.approx([0.4, 0.2, 0.4])


def test_repartition_vide_refusee():
    with pytest.raises(ValueError):
        repartition([], ProfilVariable(type="categorical", categories=["a"], proportions=[1, 0]))


def test_psi_nul_pour_des_distributions_identiques():
    assert psi([0.2, 0.3, 0.5], [0.2, 0.3, 0.5]) == pytest.approx(0)


def test_psi_valeur_calculee_a_la_main():
    attendu = (0.5 - 0.25) * math.log(0.5 / 0.25) + (0.5 - 0.75) * math.log(0.5 / 0.75)
    assert psi([0.25, 0.75], [0.5, 0.5]) == pytest.approx(attendu)


def test_psi_fini_quand_une_case_est_vide():
    valeur = psi([0.5, 0.5, 0.0], [0.0, 0.5, 0.5])
    assert math.isfinite(valeur) and valeur > 1


def test_statistiques_latence():
    stats = statistiques_latence(range(1, 101))
    assert stats.n == 100 and stats.max == 100
    assert stats.p50 == pytest.approx(50.5) and stats.p95 == pytest.approx(95.05)
    assert statistiques_latence([]) is None


# ---------- Profil de référence ----------

@pytest.mark.parametrize("champs", [
    {"type": "numeric", "edges": [1.0], "proportions": [0.5, 0.5]},              # 3 cases attendues
    {"type": "numeric", "edges": [1.0], "proportions": [0.5, 0.4, 0.4]},         # somme != 1
    {"type": "numeric", "edges": [2.0, 1.0], "proportions": [0.25] * 4},         # bornes non triées
    {"type": "numeric", "proportions": [1.0]},                                   # bornes absentes
    {"type": "categorical", "proportions": [1.0]},                               # modalités absentes
    {"type": "categorical", "categories": ["a"], "proportions": [1.2, -0.2]},    # proportion négative
])
def test_profil_variable_incoherent_refuse(champs):
    with pytest.raises(ValidationError):
        ProfilVariable(**champs)


def test_profil_de_reference_coherent_avec_le_modele(profil):
    meta = load_metadata()
    assert list(profil.features) == meta.feature_names
    for f in meta.features:
        ref = profil.features[f.name]
        assert ref.type == f.type
        if f.type == "categorical":
            assert ref.categories == f.categories
        else:
            assert len(ref.edges) <= NB_INTERVALLES - 1
    assert profil.decision_threshold == meta.decision_threshold
    assert sum(p.importance for p in profil.features.values()) == pytest.approx(100, abs=0.1)
    assert 0.05 < profil.refusal_rate < 0.6
    # Variable la plus importante du modèle (cf. notebook)
    assert max(profil.features, key=lambda v: profil.features[v].importance) == "EXT_SOURCE_MEAN"


def test_profil_absent(monkeypatch, tmp_path):
    monkeypatch.setenv("REFERENCE_PROFILE_PATH", str(tmp_path / "absent.json"))
    assert load_reference_profile() is None


# ---------- Santé opérationnelle ----------

def test_operations_comptes_taux_et_detail_par_heure():
    appels = ([_ligne(latency_ms=10, heure=0)] * 6 + [_ligne(status="invalid", heure=0)] * 2
              + [_ligne(status="error", latency_ms=999, heure=1)] * 2)
    ops, _ = analyser_operations(appels, [], Seuils())
    assert (ops.n_calls, ops.n_ok, ops.n_invalid, ops.n_errors) == (10, 6, 2, 2)
    assert ops.error_rate == 0.2 and ops.invalid_rate == 0.2
    assert ops.latency_ms.n == 6 and ops.latency_ms.max == 10     # latence des appels réussis uniquement
    assert [(h.hour, h.n_calls, h.n_errors) for h in ops.hourly] == [
        ("2026-12-01T12:00", 8, 0), ("2026-12-01T13:00", 2, 2)]
    assert ops.hourly[1].latency_p95_ms is None


def test_operations_sans_appel():
    ops, alertes = analyser_operations([], [], Seuils())
    assert ops.n_calls == 0 and ops.error_rate is None and ops.latency_ms is None
    assert alertes == []


def test_alerte_taux_d_erreur():
    appels = [_ligne()] * 95 + [_ligne(status="error")] * 5
    _, alertes = analyser_operations(appels, [], Seuils())
    assert [(a.kind, a.severity) for a in alertes] == [("error_rate", "critical")]
    assert "5.0%" in alertes[0].message


def test_alerte_taux_de_demandes_invalides():
    _, alertes = analyser_operations([_ligne()] * 70 + [_ligne(status="invalid")] * 30, [], Seuils())
    assert [(a.kind, a.severity) for a in alertes] == [("invalid_rate", "warning")]


def test_alerte_latence_au_dessus_du_seuil():
    _, alertes = analyser_operations([_ligne(latency_ms=800)] * 30, [], Seuils())
    assert [a.kind for a in alertes] == ["latency"]
    assert "800 ms" in alertes[0].message


def test_alerte_latence_anormale_par_rapport_a_la_periode_precedente():
    precedents = [_ligne(latency_ms=20)] * 50
    _, alertes = analyser_operations([_ligne(latency_ms=90)] * 50, precedents, Seuils())
    assert len(alertes) == 1 and "anormale" in alertes[0].message and "x4.5" in alertes[0].message
    # Même latence que d'habitude : pas d'alerte
    assert analyser_operations([_ligne(latency_ms=21)] * 50, precedents, Seuils())[1] == []


def test_pas_d_alerte_operationnelle_avec_trop_peu_d_appels():
    appels = [_ligne(status="error")] * 5 + [_ligne(latency_ms=5000)] * 5
    assert analyser_operations(appels, [], Seuils())[1] == []


# ---------- Dérive des données ----------

def test_derive_sans_profil():
    derive, alertes = analyser_derive([_ligne(inputs={"a": 1})] * 100, None, Seuils())
    assert not derive.available and "Profil de référence absent" in derive.reason and alertes == []


def test_derive_avec_trop_peu_de_predictions(profil):
    derive, alertes = analyser_derive(_appels_selon_reference(profil, 10), profil, Seuils())
    assert not derive.available and derive.n_predictions == 10 and "500 nécessaires" in derive.reason
    assert alertes == []


def test_pas_de_derive_sur_des_clients_semblables_aux_donnees_d_entrainement(profil):
    derive, alertes = analyser_derive(_appels_selon_reference(profil, 2000), profil, Seuils())
    assert derive.available and derive.n_predictions == 2000
    assert derive.n_features_strong_drift == 0 and derive.n_features_moderate_drift == 0
    assert derive.probability_psi < 0.05
    assert derive.refusal_rate_current == pytest.approx(profil.refusal_rate, abs=0.05)
    assert alertes == []


@pytest.mark.parametrize("n", [500, 2000])
def test_pas_de_fausse_alerte_a_partir_du_minimum_de_predictions(profil, n):
    """Étude de dérive (docs/etude_derive.md) : sur 458 variables, le PSI d'un petit échantillon sans
    dérive signale de fausses dérives fortes ; à partir de 500 prédictions, plus aucune."""
    derive, alertes = analyser_derive(_appels_selon_reference(profil, n, seed=3), profil, Seuils())
    assert derive.available and derive.n_features_strong_drift == 0
    assert not [a for a in alertes if a.kind == "data_drift"]


def test_petit_echantillon_sans_derive_donnerait_de_fausses_alertes(profil):
    """Pourquoi le minimum existe : 50 prédictions sans dérive, analysées quand même."""
    derive, _ = analyser_derive(_appels_selon_reference(profil, 50, seed=3), profil, Seuils(nb_min_predictions=1))
    assert derive.n_features_strong_drift > 10


def test_minimum_de_predictions_configurable(monkeypatch):
    from app.monitoring import seuils_configures
    assert seuils_configures().nb_min_predictions == 500
    monkeypatch.setenv("MONITORING_MIN_PREDICTIONS", "50")
    from app.config import get_settings
    get_settings.cache_clear()
    assert seuils_configures().nb_min_predictions == 50


def test_derive_forte_d_une_variable_importante(profil):
    """Scores externes tous très bas (ex. changement de fournisseur) : alerte critique."""
    appels = _appels_selon_reference(profil, 600, modifs={"EXT_SOURCE_MEAN": 0.05, "EXT_SOURCE_MIN": 0.02})
    derive, alertes = analyser_derive(appels, profil, Seuils())
    en_derive = {d.feature: d for d in derive.features}
    assert en_derive["EXT_SOURCE_MEAN"].level == "fort" and en_derive["EXT_SOURCE_MEAN"].psi > 1
    assert derive.features[0].feature in {"EXT_SOURCE_MEAN", "EXT_SOURCE_MIN"}   # triées par PSI
    (alerte,) = [a for a in alertes if a.kind == "data_drift"]
    assert alerte.severity == "critical" and "EXT_SOURCE_MEAN" in alerte.message


def test_derive_d_une_variable_secondaire_seulement(profil):
    secondaire = min(profil.features, key=lambda v: profil.features[v].importance
                     if profil.features[v].type == "numeric" and profil.features[v].edges else 1e9)
    valeur = profil.features[secondaire].edges[0] - 1
    derive, alertes = analyser_derive(_appels_selon_reference(profil, 600, modifs={secondaire: valeur}),
                                      profil, Seuils())
    assert [d.feature for d in derive.features if d.level == "fort"] == [secondaire]
    assert [(a.kind, a.severity) for a in alertes] == [("data_drift", "warning")]


def test_hausse_des_valeurs_manquantes_detectee(profil):
    """EXT_SOURCE_3 n'est plus transmis : la case « manquant » se remplit."""
    appels = _appels_selon_reference(profil, 600, modifs={"EXT_SOURCE_3": None})
    derive, _ = analyser_derive(appels, profil, Seuils())
    ext3 = next(d for d in derive.features if d.feature == "EXT_SOURCE_3")
    assert ext3.missing_current == 1.0 and ext3.missing_reference == pytest.approx(0.198, abs=0.01)
    assert ext3.level == "fort"


def test_derive_des_probabilites_et_du_taux_de_refus(profil):
    appels = _appels_selon_reference(profil, 600)
    for a in appels:
        a["probability"] = 0.9
    derive, alertes = analyser_derive(appels, profil, Seuils())
    assert derive.refusal_rate_current == 1.0
    assert {(a.kind, a.severity) for a in alertes} == {("prediction_drift", "critical"), ("prediction_drift", "warning")}


def test_seules_les_predictions_reussies_comptent_pour_la_derive(profil):
    appels = _appels_selon_reference(profil, 60) + [_ligne(status="invalid", inputs={"AMT_INCOME_TOTAL": -1})] * 500
    derive, _ = analyser_derive(appels, profil, Seuils())
    assert derive.n_predictions == 60


# ---------- Rapport complet ----------

def test_statut_du_rapport(profil):
    debut, fin = T0, T0 + timedelta(hours=24)
    assert analyser([_ligne()] * 30, [], profil, debut, fin).status == "ok"
    assert analyser([_ligne(status="invalid")] * 30, [], profil, debut, fin).status == "warning"
    assert analyser([_ligne(status="error")] * 30, [], profil, debut, fin).status == "critical"


def test_rapport_sur_la_periode_du_journal(tmp_path):
    journal = Journal(tmp_path / "j.db")
    fin = T0 + timedelta(days=10)
    for jours, latence in [(-0.5, 30.0), (-2, 10.0), (-20, 999.0)]:   # dans la période / précédente / trop ancien
        for _ in range(25):
            journal.enregistrer(Appel(source="api", endpoint="/predict", status="ok", latency_ms=latence,
                                      timestamp=fin + timedelta(days=jours)))
    r = rapport(journal, heures=24, fin=fin)
    assert r.operations.n_calls == 25 and r.operations.latency_ms.p50 == 30
    assert r.operations.baseline_latency_ms.n == 25 and r.operations.baseline_latency_ms.p50 == 10
    assert [a.kind for a in r.alerts] == ["latency"]      # x3 par rapport à la période précédente
    assert r.window_end - r.window_start == timedelta(hours=24)


def test_rapport_en_direct_inclut_un_appel_du_meme_instant(tmp_path, monkeypatch):
    """Horloge de faible résolution (Windows) : l'appel a exactement l'horodatage de la fin de fenêtre."""
    instant = datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc)
    monkeypatch.setattr("app.monitoring.maintenant", lambda: instant)
    journal = Journal(tmp_path / "j.db")
    journal.enregistrer(Appel(source="api", endpoint="x", status="ok", latency_ms=1, timestamp=instant))
    assert rapport(journal, 1).operations.n_calls == 1
    assert rapport(journal, 1, fin=instant).operations.n_calls == 0   # fin explicite : exclue


def test_rapport_filtre_par_source(tmp_path):
    journal = Journal(tmp_path / "j.db")
    for source in ("api", "ui", "ui"):
        journal.enregistrer(Appel(source=source, endpoint="x", status="ok", latency_ms=1))
    assert rapport(journal, 1, source="ui").operations.n_calls == 2


# ---------- Surveillance périodique ----------

def test_verifier_logge_les_alertes(caplog):
    journal = get_journal()
    for statut in ["ok"] * 15 + ["error"] * 10:
        journal.enregistrer(Appel(source="api", endpoint="/predict", status=statut, latency_ms=5))
    with caplog.at_level(logging.INFO, logger="credit_scoring"):
        resultat = verifier()
    assert resultat.status == "critical"
    alerte = next(r for r in caplog.records if getattr(r, "champs", {}).get("event") == "alert")
    assert alerte.levelno == logging.ERROR and alerte.champs["kind"] == "error_rate"
    bilan = next(r for r in caplog.records if r.champs.get("event") == "monitoring")
    assert bilan.champs["n_alerts"] == 1 and bilan.champs["n_calls"] == 25


def test_verifier_sans_journal(monkeypatch):
    monkeypatch.setenv("LOG_ENABLED", "false")
    assert verifier() is None


def test_la_boucle_de_surveillance_continue_apres_une_erreur(monkeypatch, caplog):
    appels = []

    def verifier_simule():
        appels.append(1)
        if len(appels) == 1:
            raise RuntimeError("base verrouillée")

    monkeypatch.setattr("app.monitoring.verifier", verifier_simule)

    async def scenario():
        tache = asyncio.create_task(surveiller(0.01))
        while len(appels) < 3:
            await asyncio.sleep(0.01)
        tache.cancel()

    with caplog.at_level(logging.ERROR, logger="credit_scoring"):
        asyncio.run(scenario())
    assert "Échec de l'analyse du journal" in caplog.text


# ---------- Ligne de commande ----------

def test_cli_journal_introuvable(tmp_path, capsys):
    assert main(["--db", str(tmp_path / "absent.db")]) == 2
    assert "introuvable" in capsys.readouterr().err


def test_cli_rapport_sans_alerte(tmp_path, capsys):
    journal = get_journal()
    journal.enregistrer(Appel(source="api", endpoint="/predict", status="ok", latency_ms=12))
    sortie = tmp_path / "rapport.json"
    assert main(["--hours", "1", "--json", str(sortie)]) == 0
    texte = capsys.readouterr().out
    assert "Statut : OK" in texte and "Aucune alerte" in texte and "Dérive : non évaluée" in texte
    assert json.loads(sortie.read_text(encoding="utf-8"))["operations"]["n_calls"] == 1


def test_cli_code_retour_1_si_alerte_critique(tmp_path, capsys, profil):
    journal = Journal(tmp_path / "j.db")
    lignes = _appels_selon_reference(profil, 600, modifs={"EXT_SOURCE_MEAN": 0.05})
    for ligne in lignes:
        journal.enregistrer(Appel(source="api", endpoint="/predict", status="ok", latency_ms=10,
                                  inputs=ligne["inputs"], probability=ligne["probability"]))
    assert main(["--db", str(tmp_path / "j.db")]) == 1
    texte = capsys.readouterr().out
    assert "Statut : CRITICAL" in texte and "EXT_SOURCE_MEAN" in texte and "[critical]" in texte
