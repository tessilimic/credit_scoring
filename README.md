# credit_scoring

API de credit scoring : expose le modèle LightGBM entraîné dans `notebooks/credit_scoring.ipynb`.
Pour un client, l'API renvoie sa probabilité de défaut et la décision d'octroi du crédit.
Une interface web (Gradio), servie par la même application sur `/ui`, permet de saisir un client
et de voir son score sans écrire de requête.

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
  main.py                 endpoints, et montage de l'interface web sur /ui
  ui.py                   interface web (Gradio)
  features.py             formulaire (unités lisibles) -> variables du modèle (formules du notebook)
  config.py               paramètres (variables d'environnement) et métadonnées du modèle, validés au démarrage
  model.py                chargement du modèle, préparation des entrées, prédiction
  schemas.py              schémas d'entrée / sortie et règles de validation (générés depuis model_metadata.json)
models/
  model.joblib            pipeline complet (prétraitement + LightGBM)
  model_metadata.json     variables attendues (ordre, type), seuil, versions des librairies
  input_example.json      clients d'exemple + probabilités de référence (tests)
  feature_descriptions.json  description de chaque variable (affichée dans Swagger)
notebooks/                exploration et entraînement
scripts/
  export_model.py         export du modèle MLflow vers models/
  build_feature_descriptions.py  génération de models/feature_descriptions.json
  deploy_hf_space.py      déploiement sur le Space Hugging Face (git + LFS)
deploy/huggingface/       carte (README) du Space Hugging Face
tests/
  unit/                   tests unitaires : logique pure, sans HTTP ni inférence
  integration/            tests d'intégration : API complète en mémoire, avec le vrai modèle
  e2e/                    tests de bout en bout : API réellement lancée (conteneur, Space)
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

- Interface web : http://127.0.0.1:8000/ui
- Documentation interactive (Swagger) : http://127.0.0.1:8000/docs

| Endpoint      | Méthode | Description                                        |
|---------------|---------|----------------------------------------------------|
| `/`           | GET     | Redirige vers l'interface web (`/ui`)              |
| `/ui`         | GET     | Interface web : formulaire client et score         |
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

### Validation des entrées

Toute requête qui ne respecte pas ces règles est refusée (HTTP 422, avec la variable en cause).
Elles sont définies dans [app/schemas.py](app/schemas.py) et s'appliquent aussi à l'interface web.

- **Champs obligatoires** : `AMT_INCOME_TOTAL`, `AMT_ANNUITY`, `DAYS_BIRTH`, `CODE_GENDER`,
  `NAME_CONTRACT_TYPE`, et au moins un score externe (`EXT_SOURCE_1`, `_2` ou `_3`).
  Les autres variables sont optionnelles : absentes ou `null`, elles sont traitées comme manquantes.
- **Plages de valeurs** : montants strictement positifs, âge entre 18 et 100 ans
  (`DAYS_BIRTH`), ancienneté et autres durées `DAYS_*` négatives ou nulles, scores externes entre 0 et 1,
  effectifs positifs ou nuls, ratios du crédit strictement positifs. Ces bornes ont été vérifiées
  sur les données d'entraînement et de test : aucun client réel n'en sort.
- **Types stricts** : un nombre doit être un nombre JSON fini (`"150000"`, `true`, `NaN` ou
  `Infinity` sont refusés) ;
  une variable catégorielle n'accepte que les modalités vues à l'entraînement
  (listées par `/model-info`) ; une variable inconnue est refusée.

Ces règles sont testées à chaque niveau : schéma (unitaires), API et formulaire (intégration),
API déployée (e2e).

Chaque variable est décrite dans Swagger (`/docs`), d'après la documentation officielle du jeu de données.

### Configuration

| Variable d'environnement      | Défaut                             | Validation                    |
|-------------------------------|------------------------------------|-------------------------------|
| `MODEL_PATH`                  | `models/model.joblib`              | fichier existant              |
| `MODEL_METADATA_PATH`         | `models/model_metadata.json`       | fichier existant, contenu cohérent |
| `FEATURE_DESCRIPTIONS_PATH`   | `models/feature_descriptions.json` | facultatif                    |
| `DECISION_THRESHOLD`          | seuil de `model_metadata.json` (0.51) | nombre strictement entre 0 et 1 |

Paramètres et métadonnées sont validés par Pydantic au démarrage ([app/config.py](app/config.py)) :
une valeur invalide empêche l'API de démarrer, avec un message explicite.


## Interface web

Servie sur `/ui` par la même application que l'API (même conteneur, même port), et page d'accueil
du Space Hugging Face. Elle passe par la même fonction de score que `/predict` : résultat identique.

- **Profil de départ** : nouveau client, ou client d'exemple du jeu de validation. Un client d'exemple
  apporte aussi son historique de crédit (autres organismes, demandes précédentes...), qui ne se saisit pas.
- **Formulaire** : les variables les plus importantes du modèle, en unités lisibles (scores externes,
  montants, âge et ancienneté en années...). Les variables dérivées (moyenne des scores externes,
  durée du crédit, taux d'effort...) sont recalculées avec les formules du notebook
  ([app/features.py](app/features.py)) ; un test vérifie qu'elles redonnent exactement les valeurs du notebook.
- **Résultat** : décision, probabilité de défaut positionnée par rapport au seuil, réponse de l'API
  et variables envoyées au modèle.

## Tests

Trois catégories, dans trois dossiers :

| Dossier              | Ce qui est testé                                                           | Lancement                                 |
|----------------------|----------------------------------------------------------------------------|-------------------------------------------|
| `tests/unit/`        | logique pure : préparation des données, décision, schémas (ni HTTP, ni modèle) | `pytest tests/unit`                    |
| `tests/integration/` | l'API complète lancée en mémoire, avec le vrai modèle                      | `pytest tests/integration`                |
| `tests/e2e/`         | une API réellement lancée : conteneur Docker, Space Hugging Face           | `API_URL=http://localhost:8000 pytest tests/e2e` |

Sans `API_URL`, les tests de bout en bout sont ignorés. Les tests vérifient notamment que l'API
redonne exactement les probabilités calculées par le modèle d'origine (enregistré dans MLflow)
sur des clients du jeu de validation.

Couverture du code (`app/`), exigée à 85 % minimum en CI :

```bash
pytest --cov --cov-fail-under=85
```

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

Si la liste des variables change, régénérer leurs descriptions (un test vérifie que chaque variable
du modèle est décrite) :

```bash
python scripts/build_feature_descriptions.py <chemin>/HomeCredit_columns_description.csv
```

## Docker

```bash
docker build -t credit-scoring .
docker run -p 8000:8000 credit-scoring
```

L'image tourne avec un utilisateur non-root et expose un healthcheck sur `/health`.
Le port d'écoute peut être imposé par la variable `PORT` (8000 par défaut).

## CI/CD (GitHub Actions)

Tout passe par GitHub : le Space Hugging Face n'est jamais modifié à la main.

```
Branche + PR ──> tests unitaires ──> tests d'intégration ──> couverture ≥ 85 % ──> build Docker + tests e2e
                                                                                          │
Fusion dans main ──────────────────────── (mêmes étapes, puis) ──────────────────────────┴─> Space Hugging Face
                                                                                             (git push LFS + tests e2e)
```

Le workflow [.github/workflows/ci.yml](.github/workflows/ci.yml) se déclenche à chaque push
(toutes branches), à chaque pull request vers `main`, et à la demande (onglet Actions > CI > Run workflow).
Chaque étape ne démarre que si la précédente a réussi :

1. **Tests unitaires**
2. **Tests d'intégration** (API en mémoire)
3. **Couverture** : fusion des mesures des tests unitaires et d'intégration, échec sous 85 %
   (rapport dans le résumé du run et en artefact HTML)
4. **Build Docker et tests e2e** : construction de l'image de production, lancement du conteneur,
   tests de bout en bout contre celui-ci
5. **Déploiement Hugging Face**, uniquement sur `main` : push sur le Space, attente de son
   redémarrage, puis tests de bout en bout contre l'API en ligne

Les rapports de tests (JUnit XML) et de couverture sont attachés à chaque run.

## Déploiement sur Hugging Face Spaces

- Space : [tessilimic/credit_scoring](https://huggingface.co/spaces/tessilimic/credit_scoring)
- Interface web : https://tessilimic-credit-scoring.hf.space (page d'accueil du Space)
- API : https://tessilimic-credit-scoring.hf.space/predict (documentation sur `/docs`)

Le Space est de type Docker : Hugging Face construit l'image à partir du `Dockerfile`.
Le script [scripts/deploy_hf_space.py](scripts/deploy_hf_space.py) clone le dépôt git du Space,
y remplace le contenu par le nécessaire (`Dockerfile`, `requirements.txt`, `app/`, `models/`)
et par la carte du Space ([deploy/huggingface/README.md](deploy/huggingface/README.md), dont
l'en-tête YAML déclare `sdk: docker` et `app_port: 8000`), suit le modèle (`*.joblib`) avec
**Git LFS**, puis commit et push.

Le déploiement est fait par la CI à chaque fusion sur `main`. Pour le lancer à la main
(git et git-lfs requis) :

```bash
export HF_TOKEN=hf_xxx                          # jeton Hugging Face avec droit d'écriture
python scripts/deploy_hf_space.py --dry-run     # prépare le commit sans le pousser
python scripts/deploy_hf_space.py --wait        # pousse et attend le redémarrage du Space
```
