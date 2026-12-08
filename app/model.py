"""Chargement du modèle, préparation des entrées et prédiction.

Deux chemins de prédiction, qui donnent exactement les mêmes probabilités :

- **référence** : `build_frame` (DataFrame pandas) puis le pipeline scikit-learn complet
  (ColumnTransformer, puis LGBMClassifier). Générique, mais lent pour un seul client :
  environ 130 ms, dont plus de 100 ms de manipulations pandas colonne par colonne ;
- **rapide** (`PreparationRapide`) : la matrice d'entrée du modèle est construite directement
  en numpy, à partir des paramètres du pipeline entraîné (colonnes, modalités du one-hot,
  valeur d'imputation), puis passée au booster LightGBM, sur un seul thread pour un petit lot.
  Moins d'une milliseconde par client.

Le chemin rapide est vérifié au démarrage : sur les clients d'exemple et des cas limites, il doit
redonner exactement les probabilités du pipeline. Sinon (pipeline d'une autre forme après un
réentraînement, écart de résultat), l'API utilise le pipeline et le signale dans les logs.
Détails et mesures : docs/optimisation.md.
"""
import json
import logging
import math
from dataclasses import dataclass
from functools import lru_cache

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

from app.config import MODELS_DIR, get_settings, load_metadata  # noqa: F401  (réexportés)

logger = logging.getLogger("credit_scoring")

# En dessous de cette taille de lot, LightGBM prédit sur un seul thread : pour un client, répartir
# le calcul sur tous les cœurs coûte bien plus cher (environ 2,5 ms) que le calcul lui-même (0,1 ms).
PETIT_LOT = 256


@lru_cache(maxsize=1)
def load_model():
    """Pipeline scikit-learn complet : prétraitement + LGBMClassifier."""
    return joblib.load(get_settings().model_path)


def get_threshold() -> float:
    """Seuil de décision : celui optimisé dans le notebook, sauf surcharge (DECISION_THRESHOLD)."""
    surcharge = get_settings().decision_threshold
    return surcharge if surcharge is not None else load_metadata().decision_threshold


def decide(probability: float, threshold: float) -> str:
    """Crédit refusé dès que la probabilité de défaut atteint le seuil."""
    return "refusé" if probability >= threshold else "accordé"


def build_frame(clients: list[dict]) -> pd.DataFrame:
    """Met les données clients au format vu à l'entraînement (chemin de référence).

    - colonnes dans l'ordre d'entraînement, variables absentes = manquantes ;
    - numériques en float64 ;
    - catégorielles manquantes en NaN : le SimpleImputer du pipeline ne reconnaît
      pas None comme une valeur manquante.
    """
    meta = load_metadata()
    df = pd.DataFrame(clients).reindex(columns=meta.feature_names)
    for f in meta.features:
        col = f.name
        if f.type == "numeric":
            df[col] = pd.to_numeric(df[col]).astype("float64")
        else:
            df[col] = df[col].astype(object).where(df[col].notna(), np.nan)
    return df


def predict_proba_pipeline(clients: list[dict]) -> np.ndarray:
    """Chemin de référence : DataFrame pandas puis pipeline scikit-learn complet."""
    return load_model().predict_proba(build_frame(clients))[:, 1]


def _manquant(valeur) -> bool:
    return valeur is None or (isinstance(valeur, float) and math.isnan(valeur))


@dataclass(frozen=True)
class PreparationRapide:
    """Matrice d'entrée du modèle construite directement en numpy, équivalente au ColumnTransformer.

    Colonnes de sortie, dans l'ordre du ColumnTransformer entraîné :
    - variables numériques passées telles quelles (`numeriques`, à partir de la colonne `debut_numeriques`),
      valeurs manquantes en NaN (LightGBM les gère) ;
    - one-hot des variables catégorielles : pour chacune, sa modalité -> l'indice de sa colonne
      (`categorielles`) ; une valeur manquante est d'abord remplacée par `remplacement`, comme le
      SimpleImputer ; une modalité inconnue donne des zéros (handle_unknown="ignore").
    """
    numeriques: tuple[str, ...]
    debut_numeriques: int
    categorielles: tuple[tuple[str, dict[str, int]], ...]
    remplacement: str
    n_colonnes: int
    booster: lgb.Booster

    @classmethod
    def depuis_pipeline(cls, pipeline) -> "PreparationRapide":
        """Lit les paramètres du pipeline entraîné. ValueError si sa forme n'est pas celle attendue
        (ColumnTransformer [numériques telles quelles ; SimpleImputer constant + OneHotEncoder],
        puis classifieur LightGBM binaire)."""
        if not (isinstance(pipeline, Pipeline) and len(pipeline.steps) == 2):
            raise ValueError("pipeline attendu : prétraitement puis classifieur")
        ct, clf = pipeline.steps[0][1], pipeline.steps[1][1]
        if not isinstance(ct, ColumnTransformer) or not hasattr(clf, "booster_") or len(clf.classes_) != 2:
            raise ValueError("pipeline attendu : ColumnTransformer puis classifieur LightGBM binaire")

        numeriques, debut, categorielles, remplacement = None, None, [], None
        for nom, transformeur, colonnes in ct.transformers_:
            sortie = ct.output_indices_[nom]
            if transformeur == "drop" or len(colonnes) == 0:
                continue
            if transformeur == "passthrough" or (isinstance(transformeur, FunctionTransformer)
                                                 and transformeur.func is None):
                if numeriques is not None:
                    raise ValueError("un seul bloc de variables passées telles quelles est pris en charge")
                numeriques, debut = tuple(colonnes), sortie.start
            elif isinstance(transformeur, Pipeline) and len(transformeur.steps) == 2:
                imputer, ohe = transformeur.steps[0][1], transformeur.steps[1][1]
                if not (isinstance(imputer, SimpleImputer) and imputer.strategy == "constant"
                        and _manquant(imputer.missing_values)):
                    raise ValueError(f"{nom} : SimpleImputer(strategy='constant') attendu")
                if not (isinstance(ohe, OneHotEncoder) and ohe.drop is None and ohe.handle_unknown == "ignore"
                        and ohe.min_frequency is None and ohe.max_categories is None):
                    raise ValueError(f"{nom} : OneHotEncoder(handle_unknown='ignore') sans regroupement attendu")
                remplacement = imputer.fill_value
                indice = sortie.start
                for variable, modalites in zip(colonnes, ohe.categories_):
                    categorielles.append((variable, {m: indice + k for k, m in enumerate(modalites)}))
                    indice += len(modalites)
            else:
                raise ValueError(f"{nom} : transformation non prise en charge ({type(transformeur).__name__})")
        if numeriques is None:
            raise ValueError("aucune variable numérique")
        n_colonnes = max(s.stop for s in ct.output_indices_.values())
        if clf.n_features_in_ != n_colonnes:
            raise ValueError(f"{n_colonnes} colonnes préparées, {clf.n_features_in_} attendues par le modèle")
        return cls(numeriques, debut, tuple(categorielles), remplacement, n_colonnes, clf.booster_)

    def matrice(self, clients: list[dict]) -> np.ndarray:
        X = np.zeros((len(clients), self.n_colonnes))
        # None -> NaN lors de la conversion en float64
        X[:, self.debut_numeriques:self.debut_numeriques + len(self.numeriques)] = np.array(
            [[client.get(v) for v in self.numeriques] for client in clients], dtype="float64")
        for i, client in enumerate(clients):
            for variable, colonnes in self.categorielles:
                valeur = client.get(variable)
                j = colonnes.get(self.remplacement if _manquant(valeur) else valeur)
                if j is not None:
                    X[i, j] = 1.0
        return X

    def predict_proba(self, clients: list[dict]) -> np.ndarray:
        X = self.matrice(clients)
        # num_threads=0 : nombre de threads par défaut d'OpenMP (tous les cœurs)
        return self.booster.predict(X, num_threads=1 if len(X) < PETIT_LOT else 0)


def cas_de_verification() -> list[dict]:
    """Clients sur lesquels le chemin rapide doit redonner les probabilités du pipeline : les
    clients d'exemple, et des cas limites (aucune variable, catégorielles manquantes, tout à null)."""
    meta = load_metadata()
    clients = json.loads((MODELS_DIR / "input_example.json").read_text(encoding="utf-8"))["clients"]
    cas = [*clients, {}]
    for client in clients:
        cas.append({k: v for k, v in client.items() if meta.feature(k).type == "numeric"})
        cas.append({k: None for k in client})
    return cas


@lru_cache(maxsize=1)
def load_preparation_rapide() -> PreparationRapide | None:
    """Chemin rapide, s'il est applicable à ce modèle et vérifié ; sinon None (pipeline complet)."""
    try:
        preparation = PreparationRapide.depuis_pipeline(load_model())
        cas = cas_de_verification()
        ecart = float(np.max(np.abs(preparation.predict_proba(cas) - predict_proba_pipeline(cas))))
        if ecart > 1e-12:
            raise ValueError(f"probabilités différentes de celles du pipeline (écart maximal {ecart:.2e})")
        return preparation
    except Exception as exc:
        logger.warning(f"Préparation rapide non utilisée, prédiction par le pipeline complet : {exc}",
                       extra={"champs": {"event": "model", "fast_path": False}})
        return None


def predict_proba(clients: list[dict]) -> np.ndarray:
    """Probabilité de défaut (classe 1) de chaque client."""
    preparation = load_preparation_rapide()
    if preparation is None:
        return predict_proba_pipeline(clients)
    return preparation.predict_proba(clients)


def score(features: dict) -> dict:
    """Score d'un client : probabilité de défaut, décision et seuil.

    Point d'entrée unique de la prédiction, utilisé par l'endpoint /predict et par
    l'interface web : les deux renvoient toujours exactement le même résultat.
    """
    probability = float(predict_proba([features])[0])
    threshold = get_threshold()
    return {"probability": probability, "decision": decide(probability, threshold), "threshold": threshold}


def categories(variable: str) -> list[str]:
    """Modalités connues du modèle pour une variable catégorielle (vues à l'entraînement)."""
    try:
        f = load_metadata().feature(variable)
    except KeyError:
        f = None
    if f is None or f.type != "categorical":
        raise KeyError(f"{variable} n'est pas une variable catégorielle du modèle")
    return f.categories
