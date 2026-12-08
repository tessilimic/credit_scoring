"""Analyse automatique du journal des prédictions : dérive des données et santé opérationnelle.

Dérive des données (data drift)
    Pour chaque variable, la distribution des clients reçus en production est comparée à celle
    des données d'entraînement (models/reference_profile.json, produit par
    scripts/build_reference_profile.py) avec le PSI (Population Stability Index), l'indicateur
    de référence en credit scoring :

        PSI = somme sur les intervalles de (p_prod - p_ref) x ln(p_prod / p_ref)

    Intervalles : déciles des données d'entraînement (numériques) ou modalités (catégorielles),
    plus une case « valeur manquante » : une hausse des manquants est aussi une dérive.
    Lecture usuelle : < 0,1 stable ; 0,1 à 0,25 dérive modérée ; > 0,25 dérive forte.
    La même mesure est appliquée aux probabilités prédites (dérive des scores), complétée par
    l'écart de taux de refus.

Santé opérationnelle
    Taux d'erreurs serveur (500), taux de demandes invalides (422), latence (médiane, p95, p99),
    comparée à un seuil absolu et à la période précédente (latence anormale), détail par heure.

Utilisation : endpoint GET /monitoring, tâche périodique de l'API (alertes dans les logs) et
ligne de commande :

    python -m app.monitoring --hours 24 [--db logs/predictions.db] [--json rapport.json]
"""
import argparse
import asyncio
import json
import logging
import sys
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, model_validator

from app.config import get_settings
from app.journal import Journal, get_journal, maintenant

logger = logging.getLogger("credit_scoring")

NB_INTERVALLES = 10       # déciles
EPSILON = 1e-4            # proportion plancher : évite ln(0) quand un intervalle est vide
PERIODE_DE_COMPARAISON = timedelta(days=7)   # latence « normale » : celle des 7 jours précédents


# ---------- Profil de référence ----------

class ProfilVariable(BaseModel):
    """Distribution de référence d'une variable : proportions par intervalle (ou modalité),
    la dernière case étant celle des valeurs manquantes."""
    type: Literal["numeric", "categorical"]
    edges: list[float] | None = None
    categories: list[str] | None = None
    proportions: list[float]
    importance: float = 0.0

    @model_validator(mode="after")
    def _coherent(self):
        attendu = (len(self.edges) + 2 if self.type == "numeric" and self.edges is not None
                   else len(self.categories) + 1 if self.type == "categorical" and self.categories
                   else None)
        if attendu is None:
            raise ValueError("bornes (numérique) ou modalités (catégorielle) manquantes")
        if len(self.proportions) != attendu:
            raise ValueError(f"{len(self.proportions)} proportions au lieu de {attendu}")
        if any(p < 0 for p in self.proportions) or abs(sum(self.proportions) - 1) > 1e-3:
            raise ValueError("les proportions doivent être positives et sommer à 1")
        if self.edges is not None and self.edges != sorted(set(self.edges)):
            raise ValueError("les bornes doivent être strictement croissantes")
        return self


class ProfilReference(BaseModel):
    created_at: str
    model_name: str
    model_version: int | str | None = None
    n_bins: int
    n_reference: int = Field(gt=0)
    n_reference_predictions: int = Field(gt=0)
    decision_threshold: float = Field(gt=0, lt=1)
    refusal_rate: float = Field(ge=0, le=1)
    probability: ProfilVariable
    features: dict[str, ProfilVariable]


@lru_cache(maxsize=1)
def load_reference_profile() -> ProfilReference | None:
    """Profil de référence (REFERENCE_PROFILE_PATH), ou None s'il n'existe pas."""
    chemin = get_settings().reference_profile_path
    if not chemin.exists():
        return None
    return ProfilReference.model_validate_json(chemin.read_text(encoding="utf-8"))


# ---------- Calculs ----------

def bornes_quantiles(valeurs, nb: int = NB_INTERVALLES) -> list[float]:
    """Bornes intérieures des nb quantiles des valeurs connues (doublons fusionnés : une variable
    binaire n'a qu'une borne)."""
    valeurs = np.asarray(valeurs, dtype="float64")
    valeurs = valeurs[~np.isnan(valeurs)]
    if len(valeurs) == 0:
        return []
    return [float(b) for b in np.unique(np.quantile(valeurs, np.linspace(0, 1, nb + 1)[1:-1]))]


def repartition(valeurs, profil: ProfilVariable) -> np.ndarray:
    """Proportions des valeurs dans les cases du profil (intervalles ou modalités, puis manquants)."""
    valeurs = list(valeurs)
    if not valeurs:
        raise ValueError("aucune valeur")
    if profil.type == "numeric":
        v = pd.to_numeric(pd.Series(valeurs, dtype="object"), errors="coerce").to_numpy(dtype="float64")
        connues = v[~np.isnan(v)]
        comptes = np.bincount(np.searchsorted(profil.edges, connues, side="left"), minlength=len(profil.edges) + 1)
        comptes = np.append(comptes, len(v) - len(connues))
    else:
        index = {m: i for i, m in enumerate(profil.categories)}
        manquant = len(profil.categories)
        comptes = np.zeros(manquant + 1)
        for x in valeurs:   # modalité inconnue (impossible via l'API) : comptée avec les manquants
            comptes[index.get(x, manquant)] += 1
    return comptes / len(valeurs)


def psi(reference, courant, epsilon: float = EPSILON) -> float:
    """Population Stability Index entre deux distributions sur les mêmes cases."""
    p = np.clip(np.asarray(reference, dtype="float64"), epsilon, None)
    q = np.clip(np.asarray(courant, dtype="float64"), epsilon, None)
    p, q = p / p.sum(), q / q.sum()
    return float(np.sum((q - p) * np.log(q / p)))


def statistiques_latence(latences) -> "StatsLatence | None":
    latences = np.asarray(list(latences), dtype="float64")
    if len(latences) == 0:
        return None
    p50, p95, p99 = np.percentile(latences, [50, 95, 99])
    return StatsLatence(n=len(latences), p50=round(p50, 2), p95=round(p95, 2), p99=round(p99, 2),
                        max=round(float(latences.max()), 2))


# ---------- Rapport ----------

class Seuils(BaseModel):
    """Seuils d'alerte."""
    psi_modere: float = 0.1
    psi_fort: float = 0.25
    nb_min_predictions: int = Field(500, description=(
        "en dessous, la dérive n'est pas évaluée : sur 458 variables, le PSI d'un petit échantillon signale de "
        "fausses dérives (90 en moyenne sur 50 prédictions sans dérive, 0 à partir de 500 ; docs/etude_derive.md)"))
    nb_variables_importantes: int = Field(20, description="variables les plus importantes du modèle, surveillées en priorité")
    part_max_variables_en_derive: float = 0.10
    ecart_max_taux_refus: float = 0.10
    nb_min_appels: int = Field(20, description="en dessous, les taux et la latence ne déclenchent pas d'alerte")
    taux_erreur_max: float = 0.01
    taux_invalides_max: float = 0.20
    latence_p95_max_ms: float = 500.0
    facteur_latence_anormale: float = Field(2.0, description="p95 actuelle / p95 de la période précédente")


class StatsLatence(BaseModel):
    n: int
    p50: float
    p95: float
    p99: float
    max: float


class StatsHeure(BaseModel):
    hour: str
    n_calls: int
    n_invalid: int
    n_errors: int
    latency_p95_ms: float | None


class AnalyseOperations(BaseModel):
    n_calls: int
    n_ok: int
    n_invalid: int
    n_errors: int
    error_rate: float | None
    invalid_rate: float | None
    latency_ms: StatsLatence | None = Field(description="appels réussis de la période")
    baseline_latency_ms: StatsLatence | None = Field(description="appels réussis des 7 jours précédents")
    hourly: list[StatsHeure]


class DeriveVariable(BaseModel):
    feature: str
    psi: float
    level: Literal["stable", "modere", "fort"]
    importance: float = Field(description="part du gain LightGBM, en %")
    missing_reference: float
    missing_current: float


class AnalyseDerive(BaseModel):
    available: bool
    reason: str | None = None
    n_predictions: int
    n_features_moderate_drift: int = 0
    n_features_strong_drift: int = 0
    features: list[DeriveVariable] = Field(default_factory=list, description="variables les plus en dérive")
    probability_psi: float | None = None
    refusal_rate_reference: float | None = None
    refusal_rate_current: float | None = None


class Alerte(BaseModel):
    kind: Literal["data_drift", "prediction_drift", "error_rate", "invalid_rate", "latency"]
    severity: Literal["warning", "critical"]
    message: str


class Rapport(BaseModel):
    generated_at: datetime
    window_start: datetime
    window_end: datetime
    status: Literal["ok", "warning", "critical"]
    alerts: list[Alerte]
    operations: AnalyseOperations
    drift: AnalyseDerive


def _niveau(valeur: float, seuils: Seuils) -> str:
    return "fort" if valeur >= seuils.psi_fort else "modere" if valeur >= seuils.psi_modere else "stable"


def _taux(n: int, total: int) -> float | None:
    return round(n / total, 4) if total else None


def analyser_operations(appels: list[dict], appels_precedents: list[dict], seuils: Seuils
                        ) -> tuple[AnalyseOperations, list[Alerte]]:
    statuts = [a["status"] for a in appels]
    n, n_invalides, n_erreurs = len(appels), statuts.count("invalid"), statuts.count("error")
    latence = statistiques_latence(a["latency_ms"] for a in appels if a["status"] == "ok")
    reference = statistiques_latence(a["latency_ms"] for a in appels_precedents if a["status"] == "ok")

    par_heure: dict[str, list[dict]] = {}
    for a in appels:
        par_heure.setdefault(a["timestamp"][:13] + ":00", []).append(a)
    heures = []
    for heure, groupe in sorted(par_heure.items()):
        stats = statistiques_latence(a["latency_ms"] for a in groupe if a["status"] == "ok")
        heures.append(StatsHeure(hour=heure, n_calls=len(groupe),
                                 n_invalid=sum(a["status"] == "invalid" for a in groupe),
                                 n_errors=sum(a["status"] == "error" for a in groupe),
                                 latency_p95_ms=stats.p95 if stats else None))

    analyse = AnalyseOperations(n_calls=n, n_ok=statuts.count("ok"), n_invalid=n_invalides, n_errors=n_erreurs,
                                error_rate=_taux(n_erreurs, n), invalid_rate=_taux(n_invalides, n),
                                latency_ms=latence, baseline_latency_ms=reference, hourly=heures)

    alertes = []
    if n >= seuils.nb_min_appels:
        if analyse.error_rate > seuils.taux_erreur_max:
            alertes.append(Alerte(kind="error_rate", severity="critical", message=(
                f"Taux d'erreurs serveur de {analyse.error_rate:.1%} ({n_erreurs}/{n} appels), "
                f"seuil {seuils.taux_erreur_max:.1%}")))
        if analyse.invalid_rate > seuils.taux_invalides_max:
            alertes.append(Alerte(kind="invalid_rate", severity="warning", message=(
                f"Taux de demandes invalides de {analyse.invalid_rate:.1%} ({n_invalides}/{n} appels), "
                f"seuil {seuils.taux_invalides_max:.0%} : intégration cliente ou données sources à vérifier")))
    if latence and latence.n >= seuils.nb_min_appels:
        if latence.p95 > seuils.latence_p95_max_ms:
            alertes.append(Alerte(kind="latency", severity="warning", message=(
                f"Latence p95 de {latence.p95:.0f} ms, seuil {seuils.latence_p95_max_ms:.0f} ms")))
        if reference and reference.n >= seuils.nb_min_appels \
                and latence.p95 > seuils.facteur_latence_anormale * reference.p95:
            alertes.append(Alerte(kind="latency", severity="warning", message=(
                f"Latence anormale : p95 de {latence.p95:.0f} ms contre {reference.p95:.0f} ms "
                f"sur la période précédente (x{latence.p95 / reference.p95:.1f})")))
    return analyse, alertes


def analyser_derive(appels: list[dict], profil: ProfilReference | None, seuils: Seuils
                    ) -> tuple[AnalyseDerive, list[Alerte]]:
    """Dérive des entrées et des scores des prédictions réussies, par rapport au profil de référence."""
    reussis = [a for a in appels if a["status"] == "ok" and isinstance(a.get("inputs"), dict)]
    n = len(reussis)
    if profil is None:
        return AnalyseDerive(available=False, n_predictions=n,
                             reason="Profil de référence absent (scripts/build_reference_profile.py)"), []
    if n < seuils.nb_min_predictions:
        return AnalyseDerive(available=False, n_predictions=n, reason=(
            f"{n} prédictions sur la période, {seuils.nb_min_predictions} nécessaires pour évaluer la dérive")), []

    donnees = pd.DataFrame([a["inputs"] for a in reussis])
    probas = [a["probability"] for a in reussis if a["probability"] is not None]
    analyse, alertes, _ = mesurer_derive(donnees, probas, profil, seuils)
    return analyse, alertes


def mesurer_derive(donnees: pd.DataFrame, probas, profil: ProfilReference, seuils: Seuils
                   ) -> tuple[AnalyseDerive, list[Alerte], list[DeriveVariable]]:
    """Dérive d'un lot de clients (une ligne par client, une colonne par variable ; absente = manquante)
    et de leurs probabilités prédites. Renvoie aussi la dérive de chaque variable, triée par PSI."""
    n = len(donnees)
    donnees = donnees.reindex(columns=list(profil.features))
    derives = []
    for nom, ref in profil.features.items():
        courant = repartition(donnees[nom].astype(object).where(donnees[nom].notna(), None), ref)
        valeur = psi(ref.proportions, courant)
        derives.append(DeriveVariable(feature=nom, psi=round(valeur, 4), level=_niveau(valeur, seuils),
                                      importance=ref.importance, missing_reference=round(ref.proportions[-1], 4),
                                      missing_current=round(float(courant[-1]), 4)))
    derives.sort(key=lambda d: d.psi, reverse=True)
    fortes = [d for d in derives if d.level == "fort"]
    moderees = [d for d in derives if d.level == "modere"]

    probas = np.asarray(list(probas), dtype="float64")
    psi_proba = psi(profil.probability.proportions, repartition(probas, profil.probability))
    taux_refus = float(np.mean(probas >= profil.decision_threshold))
    analyse = AnalyseDerive(
        available=True, n_predictions=n, n_features_moderate_drift=len(moderees),
        n_features_strong_drift=len(fortes), features=[d for d in derives if d.level != "stable"][:15],
        probability_psi=round(psi_proba, 4), refusal_rate_reference=profil.refusal_rate,
        refusal_rate_current=round(taux_refus, 4))

    alertes = []
    importantes = set(sorted(profil.features, key=lambda v: profil.features[v].importance,
                             reverse=True)[:seuils.nb_variables_importantes])
    fortes_importantes = [d for d in fortes if d.feature in importantes]
    detail = lambda ds: ", ".join(f"{d.feature} (PSI {d.psi:.2f})" for d in ds[:5])  # noqa: E731
    if fortes_importantes or len(fortes) > seuils.part_max_variables_en_derive * len(derives):
        alertes.append(Alerte(kind="data_drift", severity="critical", message=(
            f"Dérive forte des données : {len(fortes)} variables sur {len(derives)}, dont "
            f"{len(fortes_importantes)} parmi les {seuils.nb_variables_importantes} plus importantes du modèle : "
            f"{detail(fortes_importantes or fortes)}")))
    elif fortes or any(d.feature in importantes for d in moderees):
        alertes.append(Alerte(kind="data_drift", severity="warning", message=(
            f"Dérive des données : {len(fortes)} variables en dérive forte, {len(moderees)} en dérive modérée : "
            f"{detail(fortes + [d for d in moderees if d.feature in importantes])}")))

    if psi_proba >= seuils.psi_modere:
        alertes.append(Alerte(kind="prediction_drift", severity="critical" if psi_proba >= seuils.psi_fort else "warning",
                              message=f"Dérive des probabilités prédites : PSI {psi_proba:.2f}"))
    if abs(taux_refus - profil.refusal_rate) > seuils.ecart_max_taux_refus:
        alertes.append(Alerte(kind="prediction_drift", severity="warning", message=(
            f"Taux de refus de {taux_refus:.1%} contre {profil.refusal_rate:.1%} sur les données de référence")))
    return analyse, alertes, derives


def analyser(appels: list[dict], appels_precedents: list[dict], profil: ProfilReference | None,
             debut: datetime, fin: datetime, seuils: Seuils | None = None) -> Rapport:
    seuils = seuils or Seuils()
    operations, alertes_ops = analyser_operations(appels, appels_precedents, seuils)
    derive, alertes_derive = analyser_derive(appels, profil, seuils)
    alertes = alertes_ops + alertes_derive
    statut = ("critical" if any(a.severity == "critical" for a in alertes)
              else "warning" if alertes else "ok")
    return Rapport(generated_at=maintenant(), window_start=debut, window_end=fin, status=statut,
                   alerts=alertes, operations=operations, drift=derive)


def rapport(journal: Journal, heures: float, profil: ProfilReference | None = None,
            seuils: Seuils | None = None, fin: datetime | None = None, source: str | None = None) -> Rapport:
    """Rapport sur les `heures` dernières heures du journal (jusqu'à `fin` exclue, ou jusqu'à maintenant)."""
    en_direct = fin is None
    fin = fin or maintenant()
    debut = fin - timedelta(hours=heures)
    # En direct : tout ce qui est déjà enregistré, y compris dans le tic d'horloge en cours. Sous Windows,
    # l'horloge n'avance que par pas de 1 à 15 ms : un appel enregistré juste avant aurait le même
    # horodatage que `fin`, et la borne de fin (stricte) l'exclurait.
    appels = journal.lire(depuis=debut, jusqu_a=None if en_direct else fin, source=source)
    precedents = journal.lire(depuis=debut - PERIODE_DE_COMPARAISON, jusqu_a=debut, source=source)
    return analyser(appels, precedents, profil, debut, fin, seuils)


# ---------- Surveillance périodique (tâche de fond de l'API) ----------

def seuils_configures() -> Seuils:
    """Seuils d'alerte, avec le minimum de prédictions de la configuration (MONITORING_MIN_PREDICTIONS)."""
    return Seuils(nb_min_predictions=get_settings().monitoring_min_predictions)


def verifier() -> Rapport | None:
    """Analyse la fenêtre configurée et écrit les alertes dans les logs."""
    journal = get_journal()
    if journal is None:
        return None
    resultat = rapport(journal, get_settings().monitoring_window_h, load_reference_profile(), seuils_configures())
    for alerte in resultat.alerts:
        niveau = logging.ERROR if alerte.severity == "critical" else logging.WARNING
        logger.log(niveau, alerte.message, extra={"champs": {"event": "alert", **alerte.model_dump()}})
    logger.info("Analyse du journal terminée", extra={"champs": {
        "event": "monitoring", "status": resultat.status, "n_calls": resultat.operations.n_calls,
        "n_alerts": len(resultat.alerts)}})
    return resultat


async def surveiller(intervalle_s: float) -> None:
    """Boucle de surveillance : une analyse toutes les `intervalle_s` secondes."""
    while True:
        await asyncio.sleep(intervalle_s)
        try:
            await asyncio.to_thread(verifier)
        except Exception:
            logger.exception("Échec de l'analyse du journal", extra={"champs": {"event": "monitoring_error"}})


# ---------- Ligne de commande ----------

def afficher(r: Rapport) -> str:
    ops, d = r.operations, r.drift
    lignes = [f"Période : {r.window_start:%Y-%m-%d %H:%M} -> {r.window_end:%Y-%m-%d %H:%M} (UTC)",
              f"Statut : {r.status.upper()}",
              f"Appels : {ops.n_calls} (ok {ops.n_ok}, invalides {ops.n_invalid}, erreurs {ops.n_errors})"]
    if ops.latency_ms:
        lat = ops.latency_ms
        lignes.append(f"Latence : p50 {lat.p50:.1f} ms, p95 {lat.p95:.1f} ms, p99 {lat.p99:.1f} ms, max {lat.max:.1f} ms")
    if d.available:
        lignes.append(f"Dérive : {d.n_features_strong_drift} variables en dérive forte, "
                      f"{d.n_features_moderate_drift} modérée ; PSI des probabilités {d.probability_psi:.3f} ; "
                      f"taux de refus {d.refusal_rate_current:.1%} (référence {d.refusal_rate_reference:.1%})")
        lignes += [f"  {v.feature:<40} PSI {v.psi:6.3f}  {v.level:<7} importance {v.importance:5.2f} %"
                   for v in d.features[:10]]
    else:
        lignes.append(f"Dérive : non évaluée ({d.reason})")
    lignes += ["Alertes :"] + [f"  [{a.severity}] {a.message}" for a in r.alerts] if r.alerts else ["Aucune alerte"]
    return "\n".join(lignes)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyse du journal des prédictions (dérive, erreurs, latence).")
    parser.add_argument("--db", type=Path, help="journal SQLite (défaut : LOG_DB_PATH)")
    parser.add_argument("--hours", type=float, default=24, help="période analysée, en heures (défaut : 24)")
    parser.add_argument("--json", type=Path, help="écrit aussi le rapport complet dans ce fichier JSON")
    args = parser.parse_args(argv)

    chemin = args.db or get_settings().log_db_path
    if not chemin.exists():
        print(f"Journal introuvable : {chemin}", file=sys.stderr)
        return 2
    resultat = rapport(Journal(chemin), args.hours, load_reference_profile(), seuils_configures())
    print(afficher(resultat))
    if args.json:
        args.json.write_text(json.dumps(resultat.model_dump(mode="json"), indent=2, ensure_ascii=False), encoding="utf-8")
    return 1 if resultat.status == "critical" else 0


if __name__ == "__main__":
    sys.exit(main())
