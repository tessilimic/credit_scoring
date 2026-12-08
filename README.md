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
  model.py                chargement du modèle, préparation des entrées (rapide, vérifiée), prédiction
  schemas.py              schémas d'entrée / sortie et règles de validation (générés depuis model_metadata.json)
  journal.py              journal SQLite des prédictions, logs JSON
  securite.py             contrôle d'accès : clé d'API, mot de passe de l'interface et de Swagger
  monitoring.py           analyse du journal : dérive des données, erreurs, latence
models/
  model.joblib            pipeline complet (prétraitement + LightGBM)
  model_metadata.json     variables attendues (ordre, type), seuil, versions des librairies
  input_example.json      clients d'exemple + probabilités de référence (tests)
  feature_descriptions.json  description de chaque variable (affichée dans Swagger)
  reference_profile.json  distributions des données d'entraînement (détection de la dérive)
logs/predictions.db       journal des prédictions (créé au lancement, non versionné)
data/                     échantillon de référence, production simulée (local, non versionné)
docs/etude_derive.md      étude de dérive des données et points de vigilance (figures dans docs/etude_derive/)
docs/optimisation.md      profilage et optimisation de la latence de /predict, non-régression
notebooks/
  credit_scoring.ipynb    exploration et entraînement
  etude_derive.ipynb      étude de dérive, version exécutable de docs/etude_derive.md (environnement séparé)
scripts/
  export_model.py         export du modèle MLflow vers models/
  build_feature_descriptions.py  génération de models/feature_descriptions.json
  build_reference_profile.py     génération de models/reference_profile.json (et de l'échantillon Evidently)
  evidently_report.py            rapport HTML de dérive Evidently (environnement séparé)
  simulate_production.py         production simulée à partir de application_test.csv (étude de dérive)
  drift_study.py                 étude de dérive : mesures, figures de docs/etude_derive.md (environnement séparé)
  benchmark_inference.py         profilage (cProfile) et latence de /predict, non-régression (docs/optimisation.md)
  deploy_hf_space.py      déploiement sur le Space Hugging Face (git + LFS)
deploy/huggingface/       carte (README) du Space Hugging Face
tests/
  unit/                   tests unitaires : logique pure, sans HTTP ni inférence
  integration/            tests d'intégration : API complète en mémoire, avec le vrai modèle
  e2e/                    tests de bout en bout : API réellement lancée (conteneur, Space)
  rapport_evidently/      tests du rapport Evidently (environnement requirements-monitoring.txt)
.github/workflows/ci.yml  CI/CD GitHub Actions
```

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows (source .venv/bin/activate sous Linux/macOS)
pip install -r requirements-dev.txt
```

`requirements.txt` contient les dépendances de l'API seule (utilisées par l'image Docker),
`requirements-dev.txt` y ajoute les outils de test. `requirements-monitoring.txt` est à part : c'est
l'environnement du rapport Evidently (voir [Rapport Evidently](#rapport-evidently)).

## Lancer l'API

```bash
uvicorn app.main:app --reload --no-access-log
```

- Interface web : http://127.0.0.1:8000/ui
- Documentation interactive (Swagger) : http://127.0.0.1:8000/docs

| Endpoint      | Méthode | Accès              | Description                                        |
|---------------|---------|--------------------|----------------------------------------------------|
| `/`           | GET     | public             | Redirige vers l'interface web (`/ui`)              |
| `/health`     | GET     | public             | Vérifie que l'API répond                           |
| `/ui`         | GET     | mot de passe       | Interface web : formulaire client et score         |
| `/docs`       | GET     | mot de passe       | Documentation interactive (Swagger), aussi `/redoc` et `/openapi.json` |
| `/model-info` | GET     | clé d'API          | Modèle, seuil, liste et type des variables         |
| `/predict`    | POST    | clé d'API          | Probabilité de défaut et décision pour un client   |
| `/monitoring` | GET     | clé d'API          | Analyse du journal : dérive, erreurs, latence (`?hours=24`) |

Exemple (avec une clé d'API configurée, voir [Sécurité](#sécurité)) :

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -H "X-API-Key: $API_KEY" \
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
| `LOG_ENABLED`                 | `true`                             | booléen                       |
| `LOG_DB_PATH`                 | `logs/predictions.db`              | dossier créé si besoin        |
| `LOG_LEVEL`                   | `INFO`                             | `DEBUG`, `INFO`, `WARNING`, `ERROR` |
| `REFERENCE_PROFILE_PATH`      | `models/reference_profile.json`    | facultatif (sans lui, pas d'analyse de dérive) |
| `MONITORING_INTERVAL_S`       | `300`                              | secondes, ≥ 0 (0 : analyse périodique désactivée) |
| `MONITORING_WINDOW_H`         | `24`                               | heures, > 0                   |
| `MONITORING_MIN_PREDICTIONS`  | `500`                              | ≥ 1 ; prédictions minimum pour évaluer la dérive |
| `API_KEY`                     | non défini (endpoints ouverts)     | 16 caractères minimum         |
| `UI_USERNAME`                 | `admin`                            | non vide                      |
| `UI_PASSWORD`                 | non défini (pages ouvertes)        | 12 caractères minimum         |
| `REQUIRE_AUTH`                | `false` (`true` dans l'image Docker) | si `true`, `API_KEY` et `UI_PASSWORD` obligatoires |

Paramètres et métadonnées sont validés par Pydantic au démarrage ([app/config.py](app/config.py)) :
une valeur invalide empêche l'API de démarrer, avec un message explicite.

### Sécurité

Contrôle d'accès ([app/securite.py](app/securite.py)) :

- **Endpoints de l'API** (`/predict`, `/model-info`, `/monitoring`) : clé d'API dans l'en-tête
  `X-API-Key` (variable `API_KEY`), pour les appels de machine à machine. Dans Swagger : bouton **Authorize**.
- **Interface web et documentation** (`/ui`, `/docs`, `/redoc`, `/openapi.json`) : identifiant et mot de
  passe (`UI_USERNAME`, `UI_PASSWORD`), demandés par le navigateur (HTTP Basic). Tout `/ui` est couvert,
  y compris l'API interne de Gradio, qui permettrait sinon d'obtenir un score sans clé.
- `/health` et `/` restent publics (sondes de disponibilité de Docker et du Space).

Une protection non configurée est désactivée, avec un avertissement dans les logs au démarrage :
pratique en développement. L'image Docker impose les deux (`REQUIRE_AUTH=true`) : sans identifiants,
elle refuse de démarrer. Les comparaisons se font en temps constant ; les secrets ne sont jamais loggés
ni enregistrés dans le journal ; une tentative refusée apparaît dans les logs (code 401) et, pour
`/predict`, dans le journal. HTTPS est assuré par Hugging Face.

Générer des secrets :

```bash
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

Limites : pas de limitation du nombre de requêtes (essais de mots de passe), une seule clé partagée
(pas de comptes ni de droits différenciés), pas de déconnexion avec HTTP Basic (fermer le navigateur).
Si la fenêtre de connexion ne s'affiche pas dans la page du Space sur huggingface.co (page intégrée),
ouvrir directement https://tessilimic-credit-scoring.hf.space.

## Journalisation et surveillance

### Ce qui est enregistré

- **Journal des prédictions** (SQLite, `LOG_DB_PATH`, table `prediction_calls`) : une ligne par demande
  de score, venue de `/predict` (`source = api`) ou de l'interface web (`source = ui`), qu'elle réussisse
  (`ok`), soit refusée par la validation (`invalid`, HTTP 422) ou échoue (`error`, HTTP 500) :
  horodatage UTC, identifiant de requête, entrées (telles que reçues si invalides), probabilité,
  décision, seuil, version du modèle, durée de traitement (ms), message d'erreur.
- **Logs applicatifs** : une ligne JSON par requête HTTP (méthode, chemin, code, durée, identifiant),
  sur la sortie standard, donc visibles dans `docker logs` et dans les logs du Space.
  Le healthcheck et les fichiers de l'interface ne sont loggés qu'au niveau `DEBUG`.
  Le log d'accès texte d'uvicorn, qui ferait doublon, est désactivé (`--no-access-log`).
- **Identifiant de requête** : renvoyé dans l'en-tête `X-Request-ID` (repris de la requête si le client
  en envoie un), il relie la réponse, la ligne de log et l'enregistrement du journal.

L'écriture dans le journal ne fait jamais échouer une prédiction : une erreur d'écriture est loggée,
la réponse est renvoyée normalement.

```bash
sqlite3 logs/predictions.db "SELECT timestamp, status, probability, decision, latency_ms FROM prediction_calls ORDER BY id DESC LIMIT 10"
```

### Analyse automatique

[app/monitoring.py](app/monitoring.py) analyse le journal sur une période (24 h par défaut) :

- **Dérive des données** : pour chacune des 458 variables, la distribution des clients reçus est comparée
  à celle des données d'entraînement par le PSI (Population Stability Index), sur les déciles de
  l'entraînement (ou les modalités), plus une case « valeur manquante ». Une hausse des valeurs
  manquantes est donc aussi détectée. Lecture : PSI < 0,1 stable, 0,1 à 0,25 dérive modérée, > 0,25 dérive forte.
  Alerte critique si une des 20 variables les plus importantes du modèle (gain LightGBM) dérive fortement,
  ou plus de 10 % des variables. Au moins 500 prédictions sur la période sont nécessaires
  (`MONITORING_MIN_PREDICTIONS`) : en dessous, le PSI signale de fausses dérives (voir l'étude ci-dessous).
- **Dérive des prédictions** : PSI des probabilités prédites par rapport à celles du jeu de validation
  du notebook, et écart du taux de refus (29,5 % en référence ; alerte au-delà de 10 points).
- **Problèmes opérationnels** : taux d'erreurs serveur (alerte critique au-delà de 1 %), taux de demandes
  invalides (au-delà de 20 % : intégration cliente à vérifier), latence p50 / p95 / p99 (alerte si p95
  dépasse 500 ms, ou le double de celle des 7 jours précédents : latence anormale), détail par heure.
  Ces alertes ne sont évaluées qu'à partir de 20 appels sur la période.

Le résultat est disponible de trois façons :

| Moyen                       | Usage                                                                   |
|-----------------------------|-------------------------------------------------------------------------|
| `GET /monitoring?hours=24`  | rapport JSON (statistiques agrégées uniquement, aucune donnée client)   |
| tâche de fond de l'API      | analyse toutes les `MONITORING_INTERVAL_S` secondes ; alertes écrites dans les logs (`"event": "alert"`) |
| `python -m app.monitoring --hours 24 [--db logs/predictions.db] [--json rapport.json]` | rapport lisible ; code retour 1 si alerte critique (utilisable dans une tâche planifiée) |

Le profil de référence est calculé une fois à partir des données d'entraînement, avec la même préparation
que le notebook (le script vérifie qu'il retrouve exactement les clients d'exemple). À regénérer à chaque
nouveau modèle :

```bash
python scripts/build_reference_profile.py <dossier des CSV Home Credit>
```

### Rapport Evidently

En complément, [scripts/evidently_report.py](scripts/evidently_report.py) produit avec
[Evidently](https://github.com/evidentlyai/evidently) un rapport HTML interactif pour explorer une
dérive : distributions de référence et de production superposées, test statistique et verdict par
variable, valeurs manquantes, statistiques descriptives.

- Production : prédictions réussies du journal sur la période (7 jours par défaut).
- Référence : `data/reference_sample.csv.gz`, 20 000 clients du jeu de validation du notebook avec leur
  probabilité prédite, écrit par `scripts/build_reference_profile.py`. Ce sont des données individuelles :
  le fichier reste en local (non versionné, ni dans l'image, ni sur le Space).
- Variables : les 30 plus importantes du modèle (`--features 0` : toutes), plus la probabilité prédite.
- Test choisi selon le volume (`--method auto`, défaut) : sous 1 000 prédictions, Kolmogorov-Smirnov
  (numériques) et khi-deux (catégorielles) au seuil de 5 %, qui tiennent compte de la taille de
  l'échantillon ; au-delà, PSI (seuil 0,1), car sur de gros volumes les tests statistiques signalent
  la moindre différence. Autres choix : `--method tests`, `--method psi`, `--method wasserstein`...
- `--current fichier.csv` : analyse un fichier de clients au lieu du journal (ex. la production simulée).
- Une variable jamais transmise en production ne peut pas être testée par Evidently : elle est signalée à part.

Evidently 0.7 n'est pas compatible avec pandas 3, imposé à l'API par le modèle : le rapport s'exécute
dans un environnement séparé, qui n'a pas besoin du modèle. La télémétrie d'Evidently est désactivée
(`DO_NOT_TRACK=1`).

```bash
python -m venv .venv-monitoring
.venv-monitoring\Scripts\pip install -r requirements-monitoring.txt
.venv-monitoring\Scripts\python scripts/evidently_report.py --hours 168      # -> reports/evidently_report.html
```

Code retour 1 si la dérive du jeu de données est détectée (au moins 50 % des variables en dérive,
`--drift-share`), 2 si le journal ou l'échantillon manque ou s'il y a moins de 50 prédictions.

### Étude de dérive

[docs/etude_derive.md](docs/etude_derive.md) présente l'étude de dérive menée sur une production
simulée (les 48 744 clients de `application_test.csv`, préparés et notés comme par l'API) : variables qui
dérivent et pourquoi, stabilité des scores, fiabilité des tests selon le volume, points de vigilance.
Elle a fixé le minimum de 500 prédictions et le choix automatique du test Evidently.
Le notebook [notebooks/etude_derive.ipynb](notebooks/etude_derive.ipynb) mène la même étude pas à pas,
avec les mêmes fonctions (à ouvrir avec le noyau de `.venv-monitoring`).

```bash
python scripts/simulate_production.py <dossier des CSV Home Credit>   # .venv de l'API
.venv-monitoring\Scripts\python scripts/drift_study.py              # figures et résultats -> docs/etude_derive/
.venv-monitoring\Scripts\python -m nbconvert --to notebook --execute --inplace notebooks/etude_derive.ipynb
```

**Limites** : le journal contient des données personnelles (entrées des clients) : il n'est pas versionné,
pas copié dans l'image Docker, et n'est jamais renvoyé par l'API ; une durée de conservation est à
définir avant un usage réel. Sur Hugging Face, le disque du conteneur est effacé à chaque redémarrage :
pour conserver le journal, activer le stockage persistant du Space et définir `LOG_DB_PATH=/data/predictions.db`.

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

## Performances

La latence de `/predict` a été profilée (cProfile) et réduite : le temps passait presque entièrement
dans la mise en forme pandas des 458 variables, colonne par colonne, et dans l'ouverture d'une connexion
SQLite à chaque écriture du journal. Le modèle reçoit maintenant sa matrice d'entrée construite
directement en numpy, à partir des paramètres du pipeline entraîné ; le journal garde sa connexion
ouverte. Les probabilités sont **exactement** celles du pipeline scikit-learn : vérifié au démarrage
(sinon l'API utilise le pipeline et le signale dans les logs), en test sur 2 000 clients synthétiques,
et sur les 61 503 clients du holdout du notebook (AUC, coût métier, décisions par sexe et par âge
inchangés). Mesures, analyse et pistes : [docs/optimisation.md](docs/optimisation.md).

```bash
python scripts/benchmark_inference.py                                     # profils cProfile, latence avant / après
python scripts/benchmark_inference.py --donnees <dossier des CSV Home Credit>   # + non-régression sur le holdout
```

## Tests

Trois catégories, dans trois dossiers :

| Dossier              | Ce qui est testé                                                           | Lancement                                 |
|----------------------|----------------------------------------------------------------------------|-------------------------------------------|
| `tests/unit/`        | logique pure : préparation des données, décision, schémas, journal, PSI et alertes (ni HTTP, ni modèle) | `pytest tests/unit` |
| `tests/integration/` | l'API complète lancée en mémoire, avec le vrai modèle                      | `pytest tests/integration`                |
| `tests/e2e/`         | une API réellement lancée : conteneur Docker, Space Hugging Face           | `API_URL=http://localhost:8000 pytest tests/e2e` |

Les tests du rapport Evidently (`tests/rapport_evidently/`) tournent dans l'environnement séparé
(`.venv-monitoring\Scripts\python -m pytest tests/rapport_evidently`) et sont ignorés ailleurs.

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
docker run -p 8000:8000 -e API_KEY=<clé> -e UI_PASSWORD=<mot de passe> credit-scoring
```

L'image refuse de démarrer sans `API_KEY` ni `UI_PASSWORD` (`REQUIRE_AUTH=true`).
Elle tourne avec un utilisateur non-root et expose un healthcheck sur `/health`.
Le port d'écoute peut être imposé par la variable `PORT` (8000 par défaut).

## CI/CD (GitHub Actions)

Tout passe par GitHub : le Space Hugging Face n'est jamais modifié à la main.

```
Branche + PR ──> tests unitaires ──> tests d'intégration ──> couverture ≥ 85 % ──┬─> build Docker + tests e2e
             └─> tests du rapport Evidently (environnement séparé) ─────────────────┘            │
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
   En parallèle : **tests du rapport Evidently**, dans l'environnement de `requirements-monitoring.txt`
4. **Build Docker et tests e2e** : construction de l'image de production, vérification qu'elle refuse
   de démarrer sans identifiants, lancement du conteneur avec des identifiants générés pour le run
   (masqués dans les logs), tests de bout en bout contre celui-ci (y compris les refus d'accès)
5. **Déploiement Hugging Face**, uniquement sur `main` : copie des secrets d'accès dans le Space, push,
   attente de son redémarrage, puis tests de bout en bout contre l'API en ligne

Secrets de l'environnement GitHub `huggingface` (*Settings > Environments > huggingface*) :

| Secret        | Rôle                                                                          |
|---------------|-------------------------------------------------------------------------------|
| `HF_TOKEN`    | jeton Hugging Face avec droit d'écriture (push et secrets du Space)           |
| `API_KEY`     | clé d'API, copiée dans les secrets du Space à chaque déploiement              |
| `UI_PASSWORD` | mot de passe de l'interface et de Swagger, copié de même                      |

GitHub est la seule source de vérité : pour changer une clé, modifier le secret GitHub puis relancer
le déploiement (onglet Actions > CI > Run workflow sur `main`).

Les rapports de tests (JUnit XML) et de couverture sont attachés à chaque run.

## Déploiement sur Hugging Face Spaces

- Space : [tessilimic/credit_scoring](https://huggingface.co/spaces/tessilimic/credit_scoring)
- Interface web : https://tessilimic-credit-scoring.hf.space (page d'accueil du Space, mot de passe)
- API : https://tessilimic-credit-scoring.hf.space/predict (clé d'API ; documentation sur `/docs`)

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
export API_KEY=... UI_PASSWORD=...              # copiés dans les secrets du Space
python scripts/deploy_hf_space.py --dry-run     # prépare le commit sans le pousser
python scripts/deploy_hf_space.py --wait        # pousse et attend le redémarrage du Space
```
