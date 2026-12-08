"""Rapport Evidently : dérive des données de production par rapport aux données de référence.

Complète l'analyse automatique de l'API (app/monitoring.py, PSI sur les 458 variables, alertes) par
un rapport HTML interactif : distributions de référence et de production superposées, test
statistique par variable, valeurs manquantes, statistiques descriptives.

- Production : prédictions réussies du journal SQLite (entrées et probabilité prédite) sur la période.
- Référence : data/reference_sample.csv.gz, clients du jeu de validation du notebook et leur
  probabilité (produit par scripts/build_reference_profile.py ; reste en local, non versionné).
- Variables : les plus importantes du modèle (gain LightGBM, models/reference_profile.json), plus la
  probabilité prédite (dérive des scores). Toutes les variables avec --features 0.
- Test de dérive choisi selon le volume de production analysé (--method auto, défaut) :
  - moins de 1 000 prédictions : tests statistiques, Kolmogorov-Smirnov (numériques) et khi-deux
    (catégorielles), au seuil de 5 % ; ils tiennent compte de la taille de l'échantillon, alors qu'une
    distance à seuil fixe (Wasserstein, choisie par Evidently dès 1 000 lignes de référence) signale de
    fausses dérives sur quelques centaines de prédictions ;
  - à partir de 1 000 : PSI (seuil 0,1). Sur de gros volumes, les tests statistiques détectent la moindre
    différence sans importance pratique (29 variables sur 31 sur les 48 744 clients de l'étude).
  Voir docs/etude_derive.md. Autres choix : --method tests, psi, wasserstein, jensenshannon...

Evidently 0.7 n'est pas compatible avec pandas 3 (imposé à l'API par le modèle) : ce script
s'exécute dans un environnement séparé, qui n'a pas besoin du modèle.

    python -m venv .venv-monitoring
    .venv-monitoring/Scripts/pip install -r requirements-monitoring.txt
    .venv-monitoring/Scripts/python scripts/evidently_report.py --hours 168

Code retour 1 si la dérive du jeu de données est détectée (part des variables en dérive >= --drift-share).
"""
import argparse
import json
import os
import sys
from datetime import timedelta
from pathlib import Path

os.environ.setdefault("DO_NOT_TRACK", "1")   # pas de télémétrie Evidently

import pandas as pd  # noqa: E402
from evidently import DataDefinition, Dataset, Report  # noqa: E402
from evidently.presets import DataDriftPreset, DataSummaryPreset  # noqa: E402

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))

from app.journal import Journal, maintenant  # noqa: E402

METADATA = RACINE / "models" / "model_metadata.json"
PROFIL = RACINE / "models" / "reference_profile.json"
REFERENCE = RACINE / "data" / "reference_sample.csv.gz"
JOURNAL = RACINE / "logs" / "predictions.db"
SORTIE = RACINE / "reports" / "evidently_report.html"
PROBABILITE = "probability"


def variables_suivies(nb: int) -> list[str]:
    """Les nb variables les plus importantes du modèle (toutes si nb = 0)."""
    features = json.loads(PROFIL.read_text(encoding="utf-8"))["features"]
    par_importance = sorted(features, key=lambda v: features[v]["importance"], reverse=True)
    return par_importance[:nb] if nb else par_importance


def types_des_variables() -> dict[str, str]:
    return {f["name"]: f["type"] for f in json.loads(METADATA.read_text(encoding="utf-8"))["features"]}


def donnees_de_production(journal: Journal, heures: float, colonnes: list[str]) -> pd.DataFrame:
    """Prédictions réussies de la période : une ligne par client, variables absentes = manquantes."""
    fin = maintenant()
    appels = [a for a in journal.lire(depuis=fin - timedelta(hours=heures), jusqu_a=fin)
              if a["status"] == "ok" and isinstance(a["inputs"], dict)]
    lignes = [{**a["inputs"], PROBABILITE: a["probability"]} for a in appels]
    return pd.DataFrame(lignes).reindex(columns=colonnes)


def preparer(df: pd.DataFrame, types: dict[str, str]) -> pd.DataFrame:
    """Types homogènes entre référence et production (numériques en float, catégorielles en texte)."""
    df = df.copy()
    for colonne in df.columns:
        if types.get(colonne, "numeric") == "numeric":
            df[colonne] = pd.to_numeric(df[colonne], errors="coerce").astype("float64")
        else:
            df[colonne] = df[colonne].astype(object).where(df[colonne].notna(), None)
    return df


def colonnes_vides(reference: pd.DataFrame, production: pd.DataFrame) -> list[str]:
    """Variables sans aucune valeur d'un côté : Evidently ne peut pas les tester. En production,
    c'est en soi une anomalie (variable plus transmise), signalée à part."""
    return [c for c in production.columns if production[c].isna().all() or reference[c].isna().all()]


METHODE_NUMERIQUES, METHODE_CATEGORIELLES = "ks", "chisquare"
GRAND_ECHANTILLON = 1000     # à partir de ce nombre de prédictions, PSI plutôt que tests statistiques


def methode_retenue(methode: str, n_production: int) -> str:
    """auto -> tests statistiques sous GRAND_ECHANTILLON prédictions, PSI au-delà."""
    if methode == "auto":
        return "tests" if n_production < GRAND_ECHANTILLON else "psi"
    return methode


def construire_rapport(reference: pd.DataFrame, production: pd.DataFrame, types: dict[str, str],
                       methode: str = "auto", part_derive: float = 0.5):
    colonnes = [c for c in production.columns if c not in colonnes_vides(reference, production)]
    definition = DataDefinition(
        numerical_columns=[c for c in colonnes if types.get(c, "numeric") == "numeric"],
        categorical_columns=[c for c in colonnes if types.get(c) == "categorical"])
    methode = methode_retenue(methode, len(production))
    tests = ({"num_method": METHODE_NUMERIQUES, "cat_method": METHODE_CATEGORIELLES} if methode == "tests"
             else {"method": methode})
    rapport = Report([DataDriftPreset(drift_share=part_derive, **tests), DataSummaryPreset()], include_tests=True)
    return rapport.run(
        current_data=Dataset.from_pandas(preparer(production[colonnes], types), data_definition=definition),
        reference_data=Dataset.from_pandas(preparer(reference[colonnes], types), data_definition=definition))


def resume(snapshot) -> dict:
    """Part des variables en dérive et, pour chaque variable, le test retenu par Evidently
    (selon le type et la taille des données), son score et son verdict."""
    contenu = snapshot.dict()
    compte = next(m for m in contenu["metrics"] if m["config"]["type"].endswith("DriftedColumnsCount"))
    colonnes = {}
    for test in contenu["tests"]:
        params = test["metric_config"]["params"]
        if params["type"].endswith(":ValueDrift"):
            colonnes[params["column"]] = {"method": params.get("method"), "threshold": params.get("threshold"),
                                          "drift": test["status"] == "FAIL", "description": test["description"]}
    return {"drifted_columns": int(compte["value"]["count"]), "drifted_share": compte["value"]["share"],
            "drift_share_threshold": compte["config"]["drift_share"], "columns": colonnes}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db", type=Path, default=JOURNAL, help=f"journal SQLite (défaut : {JOURNAL.relative_to(RACINE)})")
    parser.add_argument("--reference", type=Path, default=REFERENCE, help="échantillon de référence (CSV)")
    parser.add_argument("--current", type=Path,
                        help="clients à analyser en CSV (ex. data/production_simulee.csv.gz), à la place du journal")
    parser.add_argument("--hours", type=float, default=24 * 7, help="période analysée, en heures (défaut : 7 jours)")
    parser.add_argument("--features", type=int, default=30,
                        help="nombre de variables suivies, par importance décroissante (0 : toutes ; défaut : 30)")
    parser.add_argument("--method", default="auto",
                        help="auto (défaut) : tests statistiques sous 1 000 prédictions, PSI au-delà ; "
                             "tests : Kolmogorov-Smirnov et khi-deux ; ou un test d'Evidently (psi, wasserstein...)")
    parser.add_argument("--drift-share", type=float, default=0.5,
                        help="part des variables en dérive à partir de laquelle le jeu de données dérive (défaut : 0.5)")
    parser.add_argument("--min-predictions", type=int, default=50, help="prédictions minimum sur la période (défaut : 50)")
    parser.add_argument("--output", type=Path, default=SORTIE, help="rapport HTML")
    parser.add_argument("--json", type=Path, help="écrit aussi le rapport Evidently complet en JSON")
    args = parser.parse_args(argv)

    source = ((args.current, "python scripts/simulate_production.py <dossier des CSV>") if args.current
              else (args.db, "lancer l'API pour créer le journal"))
    for chemin, aide in [source, (args.reference, "python scripts/build_reference_profile.py <dossier des CSV>")]:
        if not chemin.exists():
            print(f"Fichier introuvable : {chemin} ({aide})", file=sys.stderr)
            return 2

    colonnes = variables_suivies(args.features) + [PROBABILITE]
    # round_trip : relit exactement les nombres écrits (le lecteur rapide par défaut peut différer
    # au dernier chiffre, et des valeurs égales en production ne le seraient plus en référence)
    lire = lambda chemin: pd.read_csv(chemin, usecols=colonnes, low_memory=False, float_precision="round_trip")  # noqa: E731
    if args.current:
        production, periode = lire(args.current)[colonnes], args.current.name
    else:
        production = donnees_de_production(Journal(args.db), args.hours, colonnes)
        periode = f"{args.hours:g} dernières heures"
    if len(production) < args.min_predictions:
        print(f"{len(production)} prédictions ({periode}) : "
              f"{args.min_predictions} nécessaires pour un rapport fiable", file=sys.stderr)
        return 2
    reference = lire(args.reference)

    snapshot = construire_rapport(reference, production, types_des_variables(), args.method, args.drift_share)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(args.output))
    if args.json:
        snapshot.save_json(str(args.json))

    bilan = resume(snapshot)
    vides = colonnes_vides(reference, production)
    en_derive = [c for c in colonnes if bilan["columns"].get(c, {}).get("drift")]
    derive = bilan["drifted_share"] >= bilan["drift_share_threshold"]
    print(f"Référence : {len(reference)} clients ; production : {len(production)} prédictions ({periode})")
    print(f"Variables en dérive : {bilan['drifted_columns']}/{len(bilan['columns'])} ({bilan['drifted_share']:.0%}) : "
          f"{', '.join(en_derive) or 'aucune'}")
    if vides:
        print(f"Variables sans aucune valeur, non testées : {', '.join(vides)}")
    if PROBABILITE in bilan["columns"]:
        print(f"Dérive des probabilités prédites : {'OUI' if bilan['columns'][PROBABILITE]['drift'] else 'non'} "
              f"({bilan['columns'][PROBABILITE]['method']})")
    methode = methode_retenue(args.method, len(production))
    print(f"Test de dérive : {'Kolmogorov-Smirnov / khi-deux' if methode == 'tests' else methode}"
          f"{' (choisi selon le volume)' if args.method == 'auto' else ''}")
    print(f"Dérive du jeu de données : {'OUI' if derive else 'non'} (seuil {bilan['drift_share_threshold']:.0%})")
    print(f"Rapport : {args.output}")
    return 1 if derive else 0


if __name__ == "__main__":
    sys.exit(main())
