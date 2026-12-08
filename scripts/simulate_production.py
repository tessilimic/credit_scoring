"""Simule des données de production à partir de application_test.csv, pour l'étude de dérive.

application_test.csv contient 48 744 vrais clients du jeu Home Credit, jamais vus à l'entraînement
(ils n'ont pas de cible). Ils sont préparés exactement comme les données d'entraînement (agrégation
des tables secondaires, feature engineering du notebook), puis notés par le modèle. Résultat :
data/production_simulee.csv.gz, les 458 variables et la probabilité prédite de chaque client,
comme si ces demandes étaient passées par l'API.

Ce sont des données individuelles : le fichier reste en local (data/ n'est pas versionné).
Étape suivante, dans l'environnement de surveillance : scripts/drift_study.py.

    python scripts/simulate_production.py <dossier contenant les CSV Home Credit>
"""
import argparse
import json
import sys
from pathlib import Path

import joblib

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))
sys.path.insert(0, str(RACINE / "scripts"))

from build_reference_profile import agregats, preparer_application  # noqa: E402

from app.model import build_frame  # noqa: E402

SORTIE = RACINE / "data" / "production_simulee.csv.gz"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dossier_donnees", type=Path, help="dossier des CSV Home Credit (application_test.csv...)")
    args = parser.parse_args()

    metadata = json.loads((RACINE / "models" / "model_metadata.json").read_text(encoding="utf-8"))
    variables = [f["name"] for f in metadata["features"]]
    X = preparer_application(args.dossier_donnees, "application_test.csv", agregats(args.dossier_donnees))[variables]

    # Même préparation des types que l'API avant la prédiction (app/model.py)
    probas = joblib.load(RACINE / "models" / "model.joblib").predict_proba(build_frame(X.to_dict("records")))[:, 1]
    SORTIE.parent.mkdir(exist_ok=True)
    X.assign(probability=probas).to_csv(SORTIE, index=False, compression="gzip")
    seuil = metadata["decision_threshold"]
    print(f"{len(X)} clients, taux de refus {(probas >= seuil).mean():.1%} (seuil {seuil}) -> {SORTIE.relative_to(RACINE)}")


if __name__ == "__main__":
    main()
