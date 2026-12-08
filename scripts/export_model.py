"""Exporte le modèle LightGBM final, enregistré par le notebook dans le Model Registry MLflow, en joblib.

À lancer avec l'environnement Python du notebook (mlflow et skops installés) :

    python scripts/export_model.py                      # dernière version, serveur MLflow local
    python scripts/export_model.py --version 2
    python scripts/export_model.py --tracking-uri "sqlite:///<chemin>/mlflow.db"   # sans serveur

Le modèle est retrouvé par son nom dans le registre (pret_a_depenser_scoring). Le seuil de
décision est lu dans les artefacts du run qui l'a enregistré (lightgbm_final, seuil_decision.json).

Produit dans models/ :
- model.joblib         : pipeline scikit-learn complet (prétraitement + LGBMClassifier)
- model_metadata.json  : variables attendues (ordre et type), seuil de décision, versions
- input_example.json   : quelques clients d'exemple + probabilités de référence (tests)
"""
import argparse
import json
import os
import sys
from pathlib import Path

import joblib
import lightgbm
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import sklearn
from mlflow import MlflowClient

RACINE = Path(__file__).resolve().parent.parent
DOSSIER_MODELES = RACINE / "models"
NOM_MODELE = "pret_a_depenser_scoring"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tracking-uri", default=os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"),
                        help="URI de tracking MLflow (défaut : $MLFLOW_TRACKING_URI ou http://127.0.0.1:5000)")
    parser.add_argument("--model-name", default=NOM_MODELE, help=f"Nom dans le Model Registry (défaut : {NOM_MODELE})")
    parser.add_argument("--version", help="Version à exporter (défaut : la plus récente)")
    parser.add_argument("--run-id", help="Run contenant seuil_decision.json, si la version n'est pas rattachée "
                                         "à un run (modèles enregistrés avant la correction du notebook)")
    return parser.parse_args()


def trouver_version(client: MlflowClient, nom: str, version: str | None):
    if version:
        return client.get_model_version(nom, version)
    versions = client.search_model_versions(f"name='{nom}'")
    if not versions:
        sys.exit(f"Aucune version du modèle '{nom}' dans le registre.")
    return max(versions, key=lambda v: int(v.version))


def typer_comme_a_l_entrainement(X: pd.DataFrame, types: dict) -> pd.DataFrame:
    """Numériques en float, manquants en NaN (et non None, que le SimpleImputer
    des catégorielles ne reconnaît pas comme manquant)."""
    X = X.copy()
    for v, t in types.items():
        if t == "numeric":
            X[v] = pd.to_numeric(X[v]).astype("float64")
        else:
            X[v] = X[v].astype(object).where(X[v].notna(), np.nan)
    return X


def main() -> None:
    args = parse_args()
    mlflow.set_tracking_uri(args.tracking_uri)
    client = MlflowClient()

    mv = trouver_version(client, args.model_name, args.version)
    run_id = args.run_id or mv.run_id
    if not run_id:
        sys.exit(f"La version {mv.version} de '{mv.name}' n'est rattachée à aucun run : impossible de "
                 "retrouver le seuil de décision. Relancer l'enregistrement du modèle depuis le notebook, "
                 "ou indiquer le run 'lightgbm_final' avec --run-id.")

    model_uri = f"models:/{mv.name}/{mv.version}"
    pipeline = mlflow.sklearn.load_model(model_uri)
    dossier_modele = Path(mlflow.artifacts.download_artifacts(artifact_uri=model_uri))
    seuil = mlflow.artifacts.load_dict(f"runs:/{run_id}/seuil_decision.json")

    # Variables attendues, dans l'ordre vu à l'entraînement, et leur type
    variables = list(pipeline.feature_names_in_)
    categorielles = {c for nom, _, cols in pipeline.named_steps["prep"].transformers_ if nom == "cat" for c in cols}
    types = {v: ("categorical" if v in categorielles else "numeric") for v in variables}

    # Modalités vues à l'entraînement (hors "MANQUANT", valeur d'imputation) : l'API refuse les autres
    modalites = {}
    for nom, transformeur, colonnes in pipeline.named_steps["prep"].transformers_:
        if nom == "cat":
            encodeur = transformeur.steps[-1][1]
            for col, cats in zip(colonnes, encodeur.categories_):
                modalites[col] = sorted(str(c) for c in cats if c != "MANQUANT")

    # Exemples d'entrée enregistrés avec le modèle (format pandas "split")
    exemple = json.loads((dossier_modele / "input_example.json").read_text(encoding="utf-8"))
    X_exemple = typer_comme_a_l_entrainement(
        pd.DataFrame(exemple["data"], columns=exemple["columns"])[variables], types)
    probas = pipeline.predict_proba(X_exemple)[:, 1]

    DOSSIER_MODELES.mkdir(exist_ok=True)
    joblib.dump(pipeline, DOSSIER_MODELES / "model.joblib", compress=3)

    metadata = {
        "model_name": mv.name,
        "model_version": mv.version,
        "algorithm": "LightGBM",
        "mlflow_model_source": mv.source,
        "mlflow_run_id": run_id,
        "decision_threshold": seuil["seuil_decision"],
        "cost_fn": seuil["cout_fn"],
        "cost_fp": seuil["cout_fp"],
        "n_features": len(variables),
        "features": [
            {"name": v, "type": types[v], **({"categories": modalites[v]} if v in modalites else {})}
            for v in variables
        ],
        "versions": {
            "python": sys.version.split()[0],
            "scikit-learn": sklearn.__version__,
            "lightgbm": lightgbm.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
        },
    }
    (DOSSIER_MODELES / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    # Exemples + probabilités de référence, pour vérifier que l'API redonne les mêmes valeurs
    exemples = {
        "clients": json.loads(X_exemple.to_json(orient="records")),
        "expected_probabilities": [float(p) for p in probas],
    }
    (DOSSIER_MODELES / "input_example.json").write_text(
        json.dumps(exemples, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"{mv.name} v{mv.version} (run {run_id}) exporté : {len(variables)} variables "
          f"({len(categorielles)} catégorielles), seuil {seuil['seuil_decision']}")
    print("Probabilités des exemples :", np.round(probas, 4))


if __name__ == "__main__":
    main()
