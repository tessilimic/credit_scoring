"""Étude de dérive : clients de application_test.csv (production simulée) contre les données d'entraînement.

Produit les résultats et les figures de docs/etude_derive.md :
- dérive de chaque variable (PSI, même calcul que l'API : app/monitoring.py) et des probabilités ;
- contrôle : le jeu de validation du notebook, de même origine que l'entraînement, ne doit pas dériver ;
- sensibilité du PSI à la taille de l'échantillon (fausses alertes sur des données sans dérive) ;
- rapport Evidently sur les 30 variables les plus importantes, avec deux tests (Kolmogorov-Smirnov / khi-deux,
  puis PSI) pour comparer leur comportement sur un gros volume ;
- figures (docs/etude_derive/*.png) et résultats chiffrés (docs/etude_derive/resultats.json).

Entrées (locales, non versionnées) : data/reference_sample.csv.gz (scripts/build_reference_profile.py)
et data/production_simulee.csv.gz (scripts/simulate_production.py). Les sorties ne contiennent que
des statistiques agrégées.

Environnement de surveillance (requirements-monitoring.txt) :

    .venv-monitoring/Scripts/python scripts/drift_study.py
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("DO_NOT_TRACK", "1")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))
sys.path.insert(0, str(RACINE / "scripts"))

import evidently_report  # noqa: E402

from app.monitoring import ProfilReference, Seuils, mesurer_derive  # noqa: E402

DONNEES = RACINE / "data"
SORTIE = RACINE / "docs" / "etude_derive"
RAPPORT_EVIDENTLY = RACINE / "reports" / "evidently_application_test.html"
TAILLES = [50, 100, 200, 500, 1000, 2000, 5000]
REPETITIONS = 10

# Palette de référence (validée daltonisme) : 2 séries comparées, encres et grille
REFERENCE, PRODUCTION = "#257de0", "#f47230"
ENCRE, ENCRE_2, GRILLE = "#191919", "#666666", "#e7e7e7"
LIBELLES = {"reference": "Référence (jeu de validation)", "production": "Production simulée (application_test)"}

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 110, "savefig.bbox": "tight", "font.size": 10,
    "axes.edgecolor": GRILLE, "axes.labelcolor": ENCRE_2, "axes.titlecolor": ENCRE, "axes.titleweight": "bold",
    "axes.titlesize": 11, "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRILLE, "grid.linewidth": 0.8, "xtick.color": ENCRE_2, "ytick.color": ENCRE_2,
    "legend.frameon": False, "legend.labelcolor": ENCRE,
})


def charger() -> tuple[ProfilReference, pd.DataFrame, pd.DataFrame, dict[str, str]]:
    profil = ProfilReference.model_validate_json((RACINE / "models" / "reference_profile.json").read_text(encoding="utf-8"))
    lire = lambda nom: pd.read_csv(DONNEES / nom, low_memory=False, float_precision="round_trip")  # noqa: E731
    return profil, lire("reference_sample.csv.gz"), lire("production_simulee.csv.gz"), evidently_report.types_des_variables()


def sensibilite(reference: pd.DataFrame, profil: ProfilReference, seuils: Seuils) -> list[dict]:
    """Variables en dérive sur des échantillons SANS dérive (tirés du jeu de validation), selon leur taille."""
    rng = np.random.default_rng(0)
    variables = list(profil.features)
    resultats = []
    for n in TAILLES:
        fortes, moderees, psi_proba = [], [], []
        for _ in range(REPETITIONS):
            echantillon = reference.sample(n=n, random_state=int(rng.integers(1_000_000)))
            analyse, _, _ = mesurer_derive(echantillon[variables], echantillon["probability"], profil, seuils)
            fortes.append(analyse.n_features_strong_drift)
            moderees.append(analyse.n_features_moderate_drift)
            psi_proba.append(analyse.probability_psi)
        resultats.append({"n": n, "strong_mean": float(np.mean(fortes)), "moderate_mean": float(np.mean(moderees)),
                          "probability_psi_mean": float(np.mean(psi_proba))})
        print(f"  n = {n:>5} : {np.mean(fortes):5.1f} variables en dérive forte, {np.mean(moderees):5.1f} modérée "
              f"(moyenne sur {REPETITIONS} tirages sans dérive)")
    return resultats


# ---------- Figures ----------

def figure_psi(derives, n_barres=20):
    top = sorted(derives, key=lambda d: d.importance, reverse=True)[:n_barres][::-1]
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    ax.barh([f"{d.feature}  ({d.importance:.1f} %)" for d in top], [d.psi for d in top], color=REFERENCE, height=0.7)
    for i, d in enumerate(top):
        ax.text(d.psi, i, f" {d.psi:.2f}", va="center", color=ENCRE, fontsize=8.5)
    for seuil, libelle, cote in [(0.1, "modérée (0,1) ", "right"), (0.25, " forte (0,25)", "left")]:
        ax.axvline(seuil, color=ENCRE_2, linestyle="--", linewidth=1)
        ax.text(seuil, n_barres - 0.3, libelle, color=ENCRE_2, fontsize=8, va="bottom", ha=cote)
    ax.set_xlabel("PSI (production simulée contre entraînement)")
    ax.set_title(f"Dérive des {n_barres} variables les plus importantes (entre parenthèses : part du gain du modèle)")
    ax.grid(axis="y", visible=False)
    ax.set_ylim(-0.6, n_barres + 0.6)
    return fig


def figure_psi_importance(derives):
    fig, ax = plt.subplots(figsize=(8.5, 5))
    x = [max(d.importance, 0.005) for d in derives]
    y = [max(d.psi, 1e-4) for d in derives]
    ax.scatter(x, y, s=22, color=REFERENCE, alpha=0.7, edgecolors="white", linewidths=0.5)
    ax.set_xscale("log")
    ax.set_yscale("log")
    for seuil in (0.1, 0.25):
        ax.axhline(seuil, color=ENCRE_2, linestyle="--", linewidth=1)
    ax.text(0.006, 0.25, " dérive forte", color=ENCRE_2, fontsize=8, va="bottom")
    ax.text(0.006, 0.1, " dérive modérée", color=ENCRE_2, fontsize=8, va="bottom")
    # Les variables BUREAU_BB_* forment un amas (même cause : taux de manquants) : une seule étiquette
    bureau_bb = [d for d in derives if d.feature.startswith("BUREAU_BB_")]
    autres = [d for d in derives if not d.feature.startswith("BUREAU_BB_")]
    a_nommer = sorted(autres, key=lambda d: d.psi * max(d.importance, 0.01), reverse=True)[:4]
    for i, d in enumerate(sorted(a_nommer, key=lambda d: d.psi, reverse=True)):
        ax.annotate(d.feature, (max(d.importance, 0.005), max(d.psi, 1e-4)), xytext=(6, 4 if i % 2 else -11),
                    textcoords="offset points", fontsize=7.5, color=ENCRE)
    if bureau_bb:
        repere = max(bureau_bb, key=lambda d: d.importance)
        ax.annotate(f"{len(bureau_bb)} variables BUREAU_BB_*", (max(repere.importance, 0.005), repere.psi),
                    xytext=(6, 4), textcoords="offset points", fontsize=7.5, color=ENCRE)
    ax.set_xlabel("Importance dans le modèle (% du gain LightGBM, échelle log)")
    ax.set_ylabel("PSI (échelle log)")
    ax.set_title("Dérive et importance des 458 variables : en haut à droite, les dérives qui comptent")
    return fig


def figure_distributions(reference, production, variables, types):
    lignes = (len(variables) + 2) // 3
    fig, axes = plt.subplots(lignes, 3, figsize=(11, 3.2 * lignes))
    for ax, variable in zip(axes.flat, variables):
        ref, prod = reference[variable], production[variable]
        if types[variable] == "categorical":
            modalites = ref.value_counts(normalize=True).index[:6]
            largeur = 0.38
            x = np.arange(len(modalites))
            for decalage, serie, couleur in [(-largeur / 2, ref, REFERENCE), (largeur / 2, prod, PRODUCTION)]:
                parts = serie.value_counts(normalize=True).reindex(modalites, fill_value=0)
                ax.bar(x + decalage, parts.values, width=largeur - 0.04, color=couleur)
            ax.set_xticks(x, [str(m)[:14] for m in modalites], rotation=25, ha="right", fontsize=8)
            ax.set_ylabel("part des clients")
        else:
            bas, haut = np.nanpercentile(ref, [1, 99])
            bornes = np.linspace(bas, haut, 40)
            for serie, couleur in [(ref, REFERENCE), (prod, PRODUCTION)]:
                ax.hist(serie.dropna().clip(bas, haut), bins=bornes, density=True, histtype="step",
                        linewidth=2, color=couleur)
            ax.set_yticks([])
            ax.set_ylabel("densité")
        manquants = f"manquants : {ref.isna().mean():.0%} / {prod.isna().mean():.0%}"
        ax.set_title(variable, fontsize=9.5)
        ax.text(0.99, 0.97, manquants, transform=ax.transAxes, ha="right", va="top", fontsize=7.5, color=ENCRE_2)
    for ax in list(axes.flat)[len(variables):]:
        ax.axis("off")
    poignees = [plt.Line2D([], [], color=REFERENCE, linewidth=2), plt.Line2D([], [], color=PRODUCTION, linewidth=2)]
    fig.legend(poignees, [LIBELLES["reference"], LIBELLES["production"]], loc="upper center", ncol=2,
               bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout()
    return fig


def figure_probabilites(reference, production, seuil):
    fig, ax = plt.subplots(figsize=(8.5, 4))
    bornes = np.linspace(0, 1, 41)
    for serie, couleur, cle in [(reference["probability"], REFERENCE, "reference"),
                                (production["probability"], PRODUCTION, "production")]:
        ax.hist(serie, bins=bornes, density=True, histtype="step", linewidth=2, color=couleur,
                label=f"{LIBELLES[cle]} : {np.mean(serie >= seuil):.1%} de refus")
    ax.axvline(seuil, color=ENCRE, linestyle="--", linewidth=1)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.3)   # place pour la légende au-dessus des courbes
    ax.text(seuil, ax.get_ylim()[1] * 0.03, f" seuil de décision {seuil:.2f}", color=ENCRE, fontsize=8.5, va="bottom")
    ax.set_xlabel("probabilité de défaut prédite")
    ax.set_yticks([])
    ax.set_ylabel("densité")
    ax.legend(loc="upper right")
    ax.set_title("Distribution des probabilités prédites")
    return fig


def figure_sensibilite(resultats, minimum):
    fig, ax = plt.subplots(figsize=(8.5, 4))
    n = [r["n"] for r in resultats]
    for cle, couleur, libelle in [("moderate_mean", PRODUCTION, "dérive modérée (PSI 0,1 à 0,25)"),
                                  ("strong_mean", REFERENCE, "dérive forte (PSI ≥ 0,25)")]:
        valeurs = [r[cle] for r in resultats]
        ax.plot(n, valeurs, color=couleur, linewidth=2, marker="o", markersize=6, label=libelle)
        ax.annotate(f"{valeurs[0]:.0f}", (n[0], valeurs[0]), xytext=(6, 2), textcoords="offset points",
                    fontsize=8, color=ENCRE)
    ax.axvline(minimum, color=ENCRE_2, linestyle="--", linewidth=1)
    ax.text(minimum, ax.get_ylim()[1] * 0.5, f" minimum actuel : {minimum} prédictions", color=ENCRE_2,
            fontsize=8, va="top")
    ax.set_xscale("log")
    ax.set_xticks(n, [str(v) for v in n])
    ax.minorticks_off()
    ax.set_xlabel("nombre de prédictions analysées (échelle log)")
    ax.set_ylabel("variables signalées (sur 458)")
    ax.legend(loc="upper right")
    ax.set_title(f"Fausses alertes du PSI sur des échantillons sans dérive (moyenne de {REPETITIONS} tirages)")
    return fig


def enregistrer(fig, nom):
    SORTIE.mkdir(parents=True, exist_ok=True)
    fig.savefig(SORTIE / nom, facecolor="white")
    plt.close(fig)


# ---------- Étude ----------

def main() -> None:
    profil, reference, production, types = charger()
    seuils = Seuils()
    variables = list(profil.features)
    print(f"Référence : {len(reference)} clients (jeu de validation) ; production simulée : {len(production)} clients")

    analyse, alertes, derives = mesurer_derive(production[variables], production["probability"], profil, seuils)
    controle, alertes_controle, _ = mesurer_derive(reference[variables], reference["probability"], profil, seuils)
    print(f"Production simulée : {analyse.n_features_strong_drift} variables en dérive forte, "
          f"{analyse.n_features_moderate_drift} modérée ; PSI probabilités {analyse.probability_psi} ; "
          f"refus {analyse.refusal_rate_current:.1%} (référence {analyse.refusal_rate_reference:.1%})")
    print(f"Contrôle (validation) : {controle.n_features_strong_drift} forte, {controle.n_features_moderate_drift} "
          f"modérée ; PSI probabilités {controle.probability_psi}")
    for a in alertes:
        print(f"  [{a.severity}] {a.message}")

    print("Sensibilité à la taille de l'échantillon :")
    resultats_sensibilite = sensibilite(reference, profil, seuils)

    print("Rapport Evidently (30 variables les plus importantes + probabilité)...")
    colonnes = evidently_report.variables_suivies(30) + ["probability"]
    bilans_evidently = {}
    for nom, methode in [("ks", "tests"), ("psi", "psi")]:
        snapshot = evidently_report.construire_rapport(reference[colonnes], production[colonnes], types, methode)
        bilan = evidently_report.resume(snapshot)
        bilans_evidently[nom] = {"drifted_columns": bilan["drifted_columns"], "n_columns": len(bilan["columns"]),
                                 "drifted": [c for c in colonnes if bilan["columns"].get(c, {}).get("drift")]}
        if methode == evidently_report.methode_retenue("auto", len(production)):   # rapport par défaut : PSI
            RAPPORT_EVIDENTLY.parent.mkdir(exist_ok=True)
            snapshot.save_html(str(RAPPORT_EVIDENTLY))
        print(f"  {nom} : {bilan['drifted_columns']}/{len(bilan['columns'])} variables en dérive")

    importantes = sorted(variables, key=lambda v: profil.features[v].importance, reverse=True)[:seuils.nb_variables_importantes]
    a_montrer = [d.feature for d in sorted((d for d in derives if d.feature in importantes),
                                           key=lambda d: d.psi, reverse=True)[:3]]
    a_montrer += [v for v in ["EXT_SOURCE_MEAN", "NAME_CONTRACT_TYPE", "DAYS_BIRTH", "AMT_ANNUITY"]
                  if v not in a_montrer][:6 - len(a_montrer)]

    enregistrer(figure_psi(derives), "psi_importantes.png")
    enregistrer(figure_psi_importance(derives), "psi_importance.png")
    enregistrer(figure_distributions(reference, production, a_montrer, types), "distributions.png")
    enregistrer(figure_probabilites(reference, production, profil.decision_threshold), "probabilites.png")
    enregistrer(figure_sensibilite(resultats_sensibilite, seuils.nb_min_predictions), "sensibilite.png")

    rang = {v: i + 1 for i, v in enumerate(sorted(variables, key=lambda v: profil.features[v].importance, reverse=True))}
    resultats = {
        "n_reference_profile": profil.n_reference, "n_reference_sample": len(reference), "n_production": len(production),
        "production": analyse.model_dump(), "alerts": [a.model_dump() for a in alertes],
        "control": controle.model_dump(), "control_alerts": [a.model_dump() for a in alertes_controle],
        "features": [{**d.model_dump(), "importance_rank": rang[d.feature]} for d in derives],
        "sensitivity": resultats_sensibilite, "evidently": bilans_evidently,
        "distributions_shown": a_montrer,
    }
    (SORTIE / "resultats.json").write_text(json.dumps(resultats, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Figures et résultats -> {SORTIE.relative_to(RACINE)} ; rapport Evidently -> {RAPPORT_EVIDENTLY.relative_to(RACINE)}")


if __name__ == "__main__":
    main()
