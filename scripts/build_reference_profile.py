"""Génère models/reference_profile.json : distributions de référence pour détecter la dérive des données.

Reproduit la préparation des données du notebook (agrégation des tables secondaires, feature
engineering, découpage train / holdout identique : test_size=0.2, stratify, random_state=42), puis
calcule pour chaque variable du modèle :
- numérique : bornes des déciles (calculées sur les valeurs connues) et part des clients dans
  chaque intervalle, plus la part de valeurs manquantes ;
- catégorielle : part de chaque modalité, plus la part de valeurs manquantes ;
- son importance dans le modèle (gain LightGBM, en %), pour classer les alertes.

Distributions des variables : X_train (les données d'entraînement du modèle).
Distribution des probabilités prédites : X_holdout (clients jamais vus à l'entraînement, comme
en production), avec le taux de refus au seuil de décision.

Le profil ne contient que des statistiques agrégées (aucune donnée individuelle).

Le script écrit aussi data/reference_sample.csv.gz : un échantillon de clients de X_holdout avec
leur probabilité prédite, référence du rapport Evidently (scripts/evidently_report.py). Ce sont
des données individuelles : le fichier reste en local (data/ n'est pas versionné).

    python scripts/build_reference_profile.py <dossier contenant les CSV Home Credit>
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))

from app.monitoring import NB_INTERVALLES, bornes_quantiles  # noqa: E402

MODELE = RACINE / "models" / "model.joblib"
METADATA = RACINE / "models" / "model_metadata.json"
EXEMPLES = RACINE / "models" / "input_example.json"
SORTIE = RACINE / "models" / "reference_profile.json"
ECHANTILLON = RACINE / "data" / "reference_sample.csv.gz"


# ---------- Préparation des données : copie fidèle du notebook ----------

def agreger(df, cle, prefixe, a_exclure=None, stats=("mean", "min", "max")):
    df = df.drop(columns=a_exclure or [])
    cols_num = df.select_dtypes("number").columns.drop(cle)
    agg = df.groupby(cle)[cols_num].agg(list(stats))
    agg.columns = [f"{prefixe}_{col}_{stat}".upper() for col, stat in agg.columns]
    cols_cat = df.select_dtypes(exclude="number").columns
    if len(cols_cat) > 0:
        dummies = pd.get_dummies(df[cols_cat], dummy_na=True, dtype="uint8")
        dummies[cle] = df[cle].values
        agg_cat = dummies.groupby(cle).mean()
        agg_cat.columns = [f"{prefixe}_{col}_MEAN".upper() for col in agg_cat.columns]
        agg = agg.join(agg_cat)
    agg[f"{prefixe}_COUNT"] = df.groupby(cle).size()
    return agg


def diviser(a, b):
    return (a / b).replace([np.inf, -np.inf], np.nan)


def fe_post_agregation(df):
    df = df.copy()
    df["DAYS_EMPLOYED_ANOM"] = (df["DAYS_EMPLOYED"] == 365243).astype("int8")
    df["DAYS_EMPLOYED"] = df["DAYS_EMPLOYED"].replace(365243, np.nan)
    df["CODE_GENDER"] = df["CODE_GENDER"].replace("XNA", np.nan)
    for p in ["BUREAU", "PREV", "POS", "CC", "INST"]:
        df[f"{p}_COUNT"] = df[f"{p}_COUNT"].fillna(0)

    df["CREDIT_INCOME_RATIO"] = diviser(df["AMT_CREDIT"], df["AMT_INCOME_TOTAL"])
    df["ANNUITY_INCOME_RATIO"] = diviser(df["AMT_ANNUITY"], df["AMT_INCOME_TOTAL"])
    df["CREDIT_TERM"] = diviser(df["AMT_ANNUITY"], df["AMT_CREDIT"])
    df["GOODS_CREDIT_RATIO"] = diviser(df["AMT_GOODS_PRICE"], df["AMT_CREDIT"])
    df["INCOME_PER_PERSON"] = diviser(df["AMT_INCOME_TOTAL"], df["CNT_FAM_MEMBERS"])
    df["EMPLOYED_AGE_RATIO"] = diviser(df["DAYS_EMPLOYED"], df["DAYS_BIRTH"])

    ext = df[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]]
    df["EXT_SOURCE_MEAN"] = ext.mean(axis=1)
    df["EXT_SOURCE_MIN"] = ext.min(axis=1)
    df["EXT_SOURCE_MAX"] = ext.max(axis=1)
    df["EXT_SOURCE_NB_NAN"] = ext.isna().sum(axis=1)

    cols_doc = [c for c in df.columns if c.startswith("FLAG_DOCUMENT_")]
    df["NB_DOCUMENTS"] = df[cols_doc].sum(axis=1)

    df["BUREAU_DEBT_TOTAL"] = df["BUREAU_AMT_CREDIT_SUM_DEBT_MEAN"] * df["BUREAU_COUNT"]
    df["BUREAU_DEBT_INCOME_RATIO"] = diviser(df["BUREAU_DEBT_TOTAL"], df["AMT_INCOME_TOTAL"])
    df["BUREAU_DEBT_CREDIT_RATIO"] = diviser(df["BUREAU_AMT_CREDIT_SUM_DEBT_MEAN"], df["BUREAU_AMT_CREDIT_SUM_MEAN"])
    df["BUREAU_NB_ACTIFS"] = df["BUREAU_CREDIT_ACTIVE_ACTIVE_MEAN"] * df["BUREAU_COUNT"]
    df["BUREAU_OVERDUE_FLAG"] = (df["BUREAU_AMT_CREDIT_SUM_OVERDUE_MAX"] > 0).astype("int8")
    cols_retard_bb = [f"BUREAU_BB_STATUS_{k}_MEAN_MEAN" for k in "12345"
                      if f"BUREAU_BB_STATUS_{k}_MEAN_MEAN" in df.columns]
    df["BUREAU_BB_PART_RETARD"] = df[cols_retard_bb].sum(axis=1, min_count=1)

    df["PREV_NB_REFUS"] = df["PREV_NAME_CONTRACT_STATUS_REFUSED_MEAN"] * df["PREV_COUNT"]
    df["PREV_APP_CREDIT_RATIO"] = diviser(df["PREV_AMT_APPLICATION_MEAN"], df["PREV_AMT_CREDIT_MEAN"])
    df["CREDIT_VS_PREV_RATIO"] = diviser(df["AMT_CREDIT"], df["PREV_AMT_CREDIT_MEAN"])

    df["INST_RETARD_MOYEN_JOURS"] = df["INST_DAYS_ENTRY_PAYMENT_MEAN"] - df["INST_DAYS_INSTALMENT_MEAN"]
    df["INST_IMPAYE_MOYEN"] = df["INST_AMT_INSTALMENT_MEAN"] - df["INST_AMT_PAYMENT_MEAN"]
    df["INST_PAYMENT_RATIO"] = diviser(df["INST_AMT_PAYMENT_MEAN"], df["INST_AMT_INSTALMENT_MEAN"])

    df["POS_DPD_FLAG"] = (df["POS_SK_DPD_MAX"] > 0).astype("int8")
    df["CC_UTILISATION_MEAN"] = diviser(df["CC_AMT_BALANCE_MEAN"], df["CC_AMT_CREDIT_LIMIT_ACTUAL_MEAN"])
    df["CC_DPD_FLAG"] = (df["CC_SK_DPD_MAX"] > 0).astype("int8")
    return df


def preparer(dossier: Path, variables: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    df = preparer_application(dossier, "application_train.csv", agregats(dossier))
    X, y = df[variables], df["TARGET"]
    X_train, X_holdout, y_train, y_holdout = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    return X_train, X_holdout, y_train, y_holdout


def preparer_application(dossier: Path, fichier: str, aggs: list[pd.DataFrame]) -> pd.DataFrame:
    """Une table de demandes (application_train.csv ou application_test.csv), enrichie des agrégats
    des tables secondaires et du feature engineering, comme dans le notebook."""
    df = pd.read_csv(dossier / fichier)
    for agg in aggs:
        df = df.merge(agg, left_on="SK_ID_CURR", right_index=True, how="left")
    return fe_post_agregation(df)


def agregats(dossier: Path) -> list[pd.DataFrame]:
    """Agrégats par client des tables secondaires (bureau, demandes précédentes, POS, cartes, échéances)."""
    lire = lambda nom: pd.read_csv(dossier / nom)  # noqa: E731
    print("Lecture et agrégation des tables (quelques minutes)...", flush=True)
    previous = lire("previous_application.csv")
    cols_days_prev = ["DAYS_FIRST_DRAWING", "DAYS_FIRST_DUE", "DAYS_LAST_DUE_1ST_VERSION",
                      "DAYS_LAST_DUE", "DAYS_TERMINATION"]
    previous[cols_days_prev] = previous[cols_days_prev].replace(365243, np.nan)

    bb_agg = agreger(lire("bureau_balance.csv"), "SK_ID_BUREAU", "BB")
    bureau = lire("bureau.csv").merge(bb_agg, left_on="SK_ID_BUREAU", right_index=True, how="left")
    del bb_agg
    aggs = [agreger(bureau, "SK_ID_CURR", "BUREAU", a_exclure=["SK_ID_BUREAU"])]
    del bureau
    aggs.append(agreger(previous, "SK_ID_CURR", "PREV", a_exclure=["SK_ID_PREV"]))
    del previous
    for fichier, prefixe in [("POS_CASH_balance.csv", "POS"), ("credit_card_balance.csv", "CC"),
                             ("installments_payments.csv", "INST")]:
        aggs.append(agreger(lire(fichier), "SK_ID_CURR", prefixe, a_exclure=["SK_ID_PREV"]))
    return aggs


# ---------- Profil ----------

def profil_numerique(serie: pd.Series) -> dict:
    valeurs = serie.to_numpy(dtype="float64")
    connues = valeurs[~np.isnan(valeurs)]
    bornes = bornes_quantiles(connues)
    # Intervalles fermés à droite : ]-inf, b0], ]b0, b1], ..., ]b_last, +inf[ ; puis les manquants
    comptes = np.bincount(np.searchsorted(bornes, connues, side="left"), minlength=len(bornes) + 1)
    proportions = np.append(comptes, len(valeurs) - len(connues)) / len(valeurs)
    return {"type": "numeric", "edges": bornes, "proportions": proportions.round(6).tolist()}


def profil_categoriel(serie: pd.Series, modalites: list[str]) -> dict:
    parts = serie.value_counts(normalize=True, dropna=False)
    proportions = [float(parts.get(m, 0.0)) for m in modalites] + [float(serie.isna().mean())]
    return {"type": "categorical", "categories": modalites, "proportions": np.round(proportions, 6).tolist()}


def importances(pipeline, metadata: dict) -> dict[str, float]:
    """Gain LightGBM par variable d'origine (les modalités one-hot sont regroupées), en %."""
    noms = pipeline[:-1].get_feature_names_out()
    gains = pipeline[-1].booster_.feature_importance("gain")
    categorielles = sorted((f["name"] for f in metadata["features"] if f["type"] == "categorical"),
                           key=len, reverse=True)
    total: dict[str, float] = {}
    for nom, gain in zip(noms, gains):
        transfo, _, colonne = nom.partition("__")
        if transfo == "cat":
            colonne = next(c for c in categorielles if colonne.startswith(c + "_"))
        total[colonne] = total.get(colonne, 0.0) + float(gain)
    somme = sum(total.values())
    return {k: round(100 * v / somme, 4) for k, v in total.items()}


def verifier_reproduction(X: pd.DataFrame) -> None:
    """Les clients d'exemple (extraits par le notebook) doivent se retrouver à l'identique."""
    exemples = pd.DataFrame(json.loads(EXEMPLES.read_text(encoding="utf-8"))["clients"]).reindex(columns=X.columns)
    num = X.select_dtypes("number").columns
    for _, client in exemples.iterrows():
        cle = (X["DAYS_BIRTH"] == client["DAYS_BIRTH"]) & (X["AMT_ANNUITY"] == client["AMT_ANNUITY"])
        assert cle.sum() == 1, "client d'exemple introuvable : préparation des données différente du notebook"
        ligne = X.loc[cle].iloc[0]
        np.testing.assert_allclose(ligne[num].astype(float), client[num].astype(float), rtol=1e-9, equal_nan=True)
    print(f"Contrôle : les {len(exemples)} clients d'exemple sont reproduits à l'identique")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dossier_donnees", type=Path, help="dossier des CSV Home Credit (application_train.csv...)")
    parser.add_argument("--taille-echantillon", type=int, default=20_000,
                        help="clients de l'échantillon de référence pour Evidently (défaut : 20 000)")
    args = parser.parse_args()

    metadata = json.loads(METADATA.read_text(encoding="utf-8"))
    variables = [f["name"] for f in metadata["features"]]
    X_train, X_holdout, _, _ = preparer(args.dossier_donnees, variables)
    verifier_reproduction(pd.concat([X_train, X_holdout]))

    pipeline = joblib.load(MODELE)
    importance = importances(pipeline, metadata)
    features = {}
    for f in metadata["features"]:
        nom = f["name"]
        profil = (profil_numerique(X_train[nom]) if f["type"] == "numeric"
                  else profil_categoriel(X_train[nom], f["categories"]))
        features[nom] = {**profil, "importance": importance.get(nom, 0.0)}

    probas = pipeline.predict_proba(X_holdout)[:, 1]
    bornes = bornes_quantiles(probas)
    comptes = np.bincount(np.searchsorted(bornes, probas, side="left"), minlength=len(bornes) + 1)
    seuil = metadata["decision_threshold"]

    profil = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_name": metadata["model_name"],
        "model_version": metadata["model_version"],
        "n_bins": NB_INTERVALLES,
        "n_reference": len(X_train),
        "n_reference_predictions": len(probas),
        "decision_threshold": seuil,
        "refusal_rate": round(float((probas >= seuil).mean()), 6),
        "probability": {"type": "numeric", "edges": bornes,
                        "proportions": np.append(comptes / len(probas), 0.0).round(6).tolist()},
        "features": features,
    }
    SORTIE.write_text(json.dumps(profil, indent=1, ensure_ascii=False), encoding="utf-8")

    echantillon = X_holdout.assign(probability=probas).sample(
        n=min(args.taille_echantillon, len(X_holdout)), random_state=42)
    ECHANTILLON.parent.mkdir(exist_ok=True)
    echantillon.to_csv(ECHANTILLON, index=False, compression="gzip")
    print(f"Échantillon de référence pour Evidently : {len(echantillon)} clients -> {ECHANTILLON.relative_to(RACINE)}")
    print(f"{len(features)} variables, {len(X_train)} clients de référence, "
          f"taux de refus de référence {profil['refusal_rate']:.1%} -> {SORTIE.relative_to(RACINE)}")


if __name__ == "__main__":
    main()
