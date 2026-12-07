# credit_scoring

API de credit scoring : expose le modèle LightGBM entraîné dans `notebooks/credit_scoring.ipynb`.
Pour un client, l'API renvoie sa probabilité de défaut et la décision d'octroi du crédit.

## Modèle

- Pipeline scikit-learn : variables numériques telles quelles (LightGBM gère les NaN),
  catégorielles imputées (`"MANQUANT"`) puis encodées en one-hot, puis `LGBMClassifier`
  (hyperparamètres choisis par GridSearch).
- 458 variables en entrée : variables de la demande, agrégats des tables secondaires
  (bureau, previous, POS_CASH, credit_card, installments) et variables construites.
- Seuil de décision : **0.51**, choisi pour minimiser le coût métier
  (défaut non détecté = 10, bon client refusé = 1).
- Validation finale (holdout) : AUC 0.789, recall 0.70, coût métier 0.484 (contre 0.807 en acceptant tout le monde).

## Structure

```
app/                      code de l'API (FastAPI)
  main.py                 endpoints
  model.py                chargement du modèle, préparation des entrées, prédiction
  schemas.py              schémas d'entrée / sortie (générés depuis model_metadata.json)
models/
  model.joblib            pipeline complet (prétraitement + LightGBM)
  model_metadata.json     variables attendues (ordre, type), seuil, versions des librairies
  input_example.json      clients d'exemple + probabilités de référence (tests)
notebooks/                exploration et entraînement
scripts/export_model.py   export du modèle MLflow vers models/
tests/
  unit/                   tests unitaires : logique pure, sans HTTP ni inférence
  integration/            tests d'intégration : API complète avec le vrai modèle
.github/workflows/ci.yml  CI/CD GitHub Actions
```

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows (source .venv/bin/activate sous Linux/macOS)
pip install -r requirements-dev.txt
```

`requirements.txt` contient les dépendances de l'API seule (utilisées par l'image Docker),
`requirements-dev.txt` y ajoute les outils de test.

## Lancer l'API

```bash
uvicorn app.main:app --reload
```

Documentation interactive (Swagger) : http://127.0.0.1:8000/docs

| Endpoint      | Méthode | Description                                        |
|---------------|---------|----------------------------------------------------|
| `/health`     | GET     | Vérifie que l'API répond                           |
| `/model-info` | GET     | Modèle, seuil, liste et type des variables         |
| `/predict`    | POST    | Probabilité de défaut et décision pour un client   |

Exemple :

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
     -d '{"EXT_SOURCE_MEAN": 0.45, "AMT_INCOME_TOTAL": 157500, "CODE_GENDER": "M"}'
```

```json
{"probability": 0.297, "decision": "accordé", "threshold": 0.51}
```

Toutes les variables sont optionnelles : une variable absente ou `null` est traitée comme manquante.
Une variable inconnue ou de mauvais type est rejetée (HTTP 422).

Variables d'environnement : `MODEL_PATH`, `MODEL_METADATA_PATH`, `DECISION_THRESHOLD`
(par défaut, le seuil de `model_metadata.json`).

## Tests

```bash
pytest                      # tous les tests
pytest tests/unit           # tests unitaires
pytest tests/integration    # tests d'intégration (API lancée en mémoire)
```

Les tests d'intégration peuvent aussi viser une API réellement lancée (conteneur Docker,
déploiement...) : `API_URL=http://localhost:8000 pytest tests/integration`.

Les tests d'intégration vérifient notamment que l'API redonne exactement les probabilités calculées par le
modèle d'origine (enregistré dans MLflow) sur des clients du jeu de validation.

## Mettre à jour le modèle

Après un nouvel entraînement, le notebook enregistre le modèle dans le Model Registry MLflow
(`pret_a_depenser_scoring`), rattaché au run `lightgbm_final` qui contient le seuil de décision.
L'exporter ensuite vers `models/` avec l'environnement Python du notebook (qui contient MLflow) :

```bash
python scripts/export_model.py                     # dernière version, serveur MLflow sur http://127.0.0.1:5000
python scripts/export_model.py --version 2         # version précise
python scripts/export_model.py --tracking-uri "sqlite:///<chemin>/mlflow.db"   # sans serveur MLflow
```

La version 1 du modèle a été enregistrée sans être rattachée à son run : pour elle, préciser
le run avec `--run-id 797c3b406ea8476c948839ec700fc44a`.

Les versions de scikit-learn / LightGBM de `requirements.txt` doivent rester celles de l'entraînement,
puis relancer `pytest` pour vérifier le modèle exporté.

## Docker

```bash
docker build -t credit-scoring .
docker run -p 8000:8000 credit-scoring
```

L'image tourne avec un utilisateur non-root et expose un healthcheck sur `/health`.
Le port d'écoute peut être imposé par la variable `PORT` (8000 par défaut).

## CI/CD (GitHub Actions)

Le workflow [.github/workflows/ci.yml](.github/workflows/ci.yml) enchaîne :

1. **Tests unitaires**
2. **Tests d'intégration** (API en mémoire), si les tests unitaires passent
3. **Build et test de l'image Docker**, si les tests d'intégration passent : l'image est construite,
   lancée, et les tests d'intégration sont rejoués contre le conteneur
4. **Publication de l'image** sur `ghcr.io/<owner>/credit-scoring-api` (tags `latest` et `sha-xxxxxxx`),
   uniquement sur `main` (après fusion d'une PR)

Il se déclenche sur chaque pull request vers `main`, sur chaque push sur `main`, et à la demande
(onglet Actions > CI > Run workflow). Les rapports de tests (JUnit XML) sont attachés à chaque run.
