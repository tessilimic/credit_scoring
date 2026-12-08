# Étude de dérive des données

Le modèle reçoit-il en production des données semblables à celles de son entraînement ? Comment le détecter de façon fiable ? Cette étude répond sur une production simulée. Elle en tire les règles de surveillance appliquées par l'API et les points de vigilance.

## En bref

- **Le dispositif ne signale rien quand il n'y a rien à signaler.** Comparé au profil d'entraînement, le jeu de validation du notebook ne montre aucune dérive : 0 variable en dérive sur 458, PSI des probabilités de 0,0002.
- **La production simulée dérive en entrée.** 38 variables sont en dérive forte et 4 en dérive modérée.
  - 35 de ces 38 variables traduisent un changement de couverture des données du bureau de crédit : beaucoup moins de valeurs manquantes. Elles pèsent très peu dans le modèle.
  - Une seule fait partie des 20 variables les plus importantes : **CREDIT_TERM** (rang 3, PSI 1,16). Elle traduit un changement du mix de produits : les crédits renouvelables ont presque disparu.
- **Les sorties du modèle restent stables.**
  - Le PSI des probabilités est de 0,006.
  - Le taux de refus est de 27,9 %, contre 29,5 % sur la référence.
  - La dérive en entrée ne se traduit donc pas, à ce stade, par une dérive des décisions.
- **La fiabilité dépend du volume analysé.** Il en découle deux règles, désormais appliquées par le code :
  - **minimum de 500 prédictions** avant d'évaluer la dérive : avec 50 prédictions sans aucune dérive, le PSI signale en moyenne 90 fausses dérives fortes ;
  - **test adapté au volume** dans le rapport Evidently : sur 48 744 clients, le test de Kolmogorov-Smirnov déclare 29 variables sur 31 en dérive, contre 3 pour le PSI.

## 1. Données et méthode

### Référence

Le modèle a appris sur les données d'entraînement du notebook. La référence en est tirée sous deux formes.

| Jeu | Contenu | Rôle |
|---|---|---|
| Profil de référence ([models/reference_profile.json](../models/reference_profile.json)) | Pour chacune des 458 variables, ses déciles et sa distribution sur les 246 008 clients d'entraînement, plus son importance dans le modèle | Utilisé par l'API pour calculer le PSI |
| Échantillon de référence (`data/reference_sample.csv.gz`, non versionné) | 20 000 clients du jeu de validation, avec leur probabilité prédite | Sert de contrôle, de référence pour Evidently et de base au test de sensibilité |

Le script [scripts/build_reference_profile.py](../scripts/build_reference_profile.py) produit les deux. Il reprend la préparation des données du notebook et vérifie que les clients d'exemple de l'API sont reproduits à l'identique.

### Production simulée

L'API vient d'être déployée : elle n'a pas encore de trafic réel. La production est donc simulée avec **`application_test.csv`**.

- Ce fichier contient 48 744 vrais clients Home Credit, jamais vus à l'entraînement, sans cible.
- Ils sont préparés exactement comme les données d'entraînement (agrégation des tables secondaires, feature engineering du notebook), puis notés par le modèle.
- Le script est [scripts/simulate_production.py](../scripts/simulate_production.py).

Le modèle refuse 27,9 % de ces clients.

### Mesures

| Mesure | Calcul | Seuils |
|---|---|---|
| **PSI** (Population Stability Index) par variable | Répartition dans les 10 déciles d'entraînement, plus une case « valeur manquante » : un changement du taux de manquants compte donc comme une dérive | < 0,1 : stable ; 0,1 à 0,25 : dérive modérée ; ≥ 0,25 : dérive forte |
| PSI des probabilités prédites, écart de taux de refus | Même calcul, sur la sortie du modèle | Mêmes seuils |
| Rapport Evidently | 30 variables les plus importantes, plus la probabilité ; deux tests comparés | Seuil propre à chaque test |

Le PSI de l'étude est **le même code que celui de l'API** (`mesurer_derive` dans [app/monitoring.py](../app/monitoring.py)). Ce que montre l'étude correspond donc à ce que verra l'endpoint `/monitoring`.

L'importance d'une variable est sa part du gain total du modèle LightGBM. Les variables catégorielles encodées sont regroupées sous leur nom d'origine.

## 2. Résultats

### 2.1 Contrôle : pas de fausse alerte sur des données sans dérive

Le jeu de validation (20 000 clients) a été comparé au profil d'entraînement. Les deux proviennent de la même source et de la même période.

| | Contrôle (validation) | Production simulée |
|---|---|---|
| Clients | 20 000 | 48 744 |
| Variables en dérive forte (PSI ≥ 0,25) | 0 | 38 |
| Variables en dérive modérée (0,1 à 0,25) | 0 | 4 |
| PSI des probabilités | 0,0002 | 0,0062 |
| Taux de refus (référence : 29,5 %) | 29,6 % | 27,9 % |
| Alerte de l'API | aucune | **critique** |

Avec un volume suffisant, les dérives signalées sur la production ne sont donc pas des artefacts de la mesure.

### 2.2 Ce qui dérive

![Dérive et importance des 458 variables](etude_derive/psi_importance.png)

Le graphique croise la dérive de chaque variable (axe vertical) et son importance dans le modèle (axe horizontal). Les dérives à surveiller sont celles du **quart en haut à droite** : fortes, sur des variables qui pèsent dans les décisions.

**a) Changement de couverture du bureau de crédit (35 variables, impact faible)**

- **Ce qu'on observe :**
  - Les 33 variables `BUREAU_BB_*` (historique mensuel des crédits déclarés au bureau) passent de 70,1 % à 13,2 % de valeurs manquantes. Leur PSI va de 1,56 à 3,45.
  - `BUREAU_AMT_ANNUITY_MIN` et `_MAX` passent de 74,0 % à 21,6 % de manquants.
- **Ce que cela signifie :** les distributions elles-mêmes ne changent pas tellement. C'est la source qui renseigne beaucoup plus de clients.
- **Impact :** faible. La plus importante de ces variables n'est qu'au 98e rang sur 458, et chacune pèse au plus 0,12 % du gain.

Dans un vrai déploiement, ce type de signal vient d'un changement de source ou de chaîne d'alimentation : nouveau fournisseur, correction ou panne d'une jointure. Il faut le comprendre avant de l'accepter, même sans impact immédiat.

**b) Changement du mix de produits (impact à surveiller)**

![Dérive des 20 variables les plus importantes](etude_derive/psi_importantes.png)

Parmi les 20 variables les plus importantes, une seule dérive : **CREDIT_TERM** (annuité / montant du crédit). Elle est au 3e rang d'importance, avec 3,2 % du gain, et son PSI est de 1,16.

![Distributions comparées](etude_derive/distributions.png)

- **Les crédits renouvelables ont presque disparu :** ils passent de 9,9 % à 0,9 % des demandes (NAME_CONTRACT_TYPE, PSI 0,21). Ces crédits ont tous un CREDIT_TERM de 0,05 exactement : le pic de la référence disparaît.
- **Les crédits les plus longs ont disparu :** le minimum de CREDIT_TERM passe de 0,022 à 0,031. Les crédits sous ce minimum, absents en production, représentent 14,2 % de l'échantillon de référence.
- **Conclusion :** ce n'est pas la même population de crédits qui se présente. Le modèle n'a pas appris de règles différentes pour ces produits, mais il est extrapolé sur un mix pour lequel sa performance n'a pas été mesurée.

**c) Autres signaux**

| Variable | PSI | Rang d'importance | Lecture |
|---|---|---|---|
| AMT_REQ_CREDIT_BUREAU_MON / _QRT | 0,44 / 0,31 | 319 / 92 | Nombre de consultations du bureau de crédit : pratique de consultation différente |
| NB_DOCUMENTS | 0,14 | 43 | Pièces fournies : changement de processus de dossier |
| FLAG_EMAIL | 0,12 | 290 | Email fourni |
| CREDIT_INCOME_RATIO | 0,11 | 76 | Lié au mix de produits |
| AMT_GOODS_PRICE | 0,085 | 22 | Juste sous le seuil, lié au mix de produits |
| EXT_SOURCE_1 | 0,084 | 10 | Moins de manquants : 56 % → 42 % |

Les variables des demandes et remboursements antérieurs (`PREV_*`, `INST_*`, `POS_*`) ont toutes un PSI entre 0,04 et 0,05. Leur taux de manquants passe d'environ 5 % à 2 % : c'est le même phénomène de couverture, en plus faible.

Le score externe **EXT_SOURCE_MEAN**, de loin la variable la plus importante (33 % du gain), est stable : PSI de 0,011.

### 2.3 Les sorties du modèle restent stables

![Distribution des probabilités prédites](etude_derive/probabilites.png)

- **Les probabilités sont pratiquement superposées :** le PSI est de 0,006.
- **Le taux de refus varie peu :** 1,6 point d'écart (27,9 % contre 29,5 %).

La dérive de CREDIT_TERM est compensée par la stabilité des scores externes, qui dominent le modèle.

Une sortie stable ne prouve pas une performance stable. Sans la cible (défaut réel), on ne peut pas savoir si le modèle classe aussi bien ces clients. On sait seulement qu'il ne les juge pas globalement plus risqués.

### 2.4 Fiabilité du PSI selon le volume analysé

Pour mesurer les fausses alertes, on tire au hasard *n* clients dans le jeu de validation, donc sans aucune dérive. On calcule le PSI des 458 variables et on répète 10 fois.

![Fausses alertes selon le volume](etude_derive/sensibilite.png)

| Prédictions analysées | 50 | 100 | 200 | 500 | 1 000 | 2 000 | 5 000 |
|---|---|---|---|---|---|---|---|
| Fausses dérives fortes | 90 | 11,3 | 1,3 | 0 | 0 | 0 | 0 |
| Fausses dérives modérées | 113 | 78,5 | 10,1 | 0,9 | 0 | 0 | 0 |
| PSI des probabilités | 0,21 | 0,10 | 0,045 | 0,022 | 0,008 | 0,004 | 0,002 |

Avec 50 prédictions, chaque décile ne contient que 5 clients en moyenne. Le hasard du tirage suffit alors à dépasser les seuils : l'API aurait déclenché une alerte critique à tort. **À partir de 500 prédictions, les fausses alertes disparaissent.**

### 2.5 Evidently : le choix du test dépend du volume

Le rapport Evidently a été produit sur les 30 variables les plus importantes, plus la probabilité, avec deux tests.

| Test | Variables en dérive | Lesquelles |
|---|---|---|
| Kolmogorov-Smirnov (numériques) et khi-deux (catégorielles), seuil 5 % | **29 / 31**, dont la probabilité | Presque toutes |
| PSI (seuil 0,1) | **3 / 31** | CREDIT_TERM, OWN_CAR_AGE, AMT_GOODS_PRICE |

- **Sur 48 744 clients, un test statistique détecte la moindre différence**, même sans importance pratique. Il signale par exemple la probabilité, dont le PSI vaut 0,006. Un test répond à la question « les deux distributions sont-elles exactement identiques ? », et la réponse est presque toujours non sur de gros volumes.
- **Sur quelques centaines de prédictions, c'est l'inverse.** Les tests tiennent compte de la taille de l'échantillon. Une distance à seuil fixe (Wasserstein, choisie par défaut par Evidently) ou le PSI y donne de fausses alertes (§ 2.4).

Le PSI d'Evidently et celui de l'API ne découpent pas les variables de la même façon : l'API utilise les déciles d'entraînement et une case pour les manquants. Les valeurs diffèrent donc un peu : OWN_CAR_AGE vaut 0,006 pour l'API, AMT_GOODS_PRICE 0,085. CREDIT_TERM ressort dans les deux cas.

Le rapport interactif complet est dans `reports/evidently_application_test.html`. Il pèse environ 6 Mo, n'est pas versionné et se régénère avec le script de l'étude.

## 3. Changements apportés suite à l'étude

| Constat | Changement | Où |
|---|---|---|
| Avec 50 prédictions, 90 fausses dérives fortes en moyenne | Minimum de prédictions pour évaluer la dérive porté de 50 à **500**, et rendu configurable (`MONITORING_MIN_PREDICTIONS`) | [app/config.py](../app/config.py), [app/monitoring.py](../app/monitoring.py) |
| Kolmogorov-Smirnov sur-détecte sur de gros volumes ; une distance à seuil fixe sur-détecte sur de petits volumes | Rapport Evidently en `--method auto` (défaut) : tests statistiques sous 1 000 prédictions, PSI au-delà | [scripts/evidently_report.py](../scripts/evidently_report.py) |
| Le calcul de dérive doit être le même dans l'API et dans l'étude | Calcul extrait dans `mesurer_derive`, utilisé par les deux | [app/monitoring.py](../app/monitoring.py) |

Des tests vérifient ces règles :
- absence de fausse alerte à partir de 500 prédictions ;
- fausses alertes sur un petit échantillon sans dérive ;
- choix du test selon le volume.

Ils sont dans [tests/unit/test_monitoring.py](../tests/unit/test_monitoring.py) et [tests/rapport_evidently/](../tests/rapport_evidently/).

## 4. Points de vigilance

1. **Surveiller CREDIT_TERM et le mix de produits.**
   - C'est la seule dérive forte sur une variable importante.
   - Si la part des crédits renouvelables ou des crédits longs change en production, la performance du modèle n'est plus garantie sur ces segments.
   - Il faudra suivre la décision par type de contrat, et pas seulement globalement.
2. **Un changement du taux de valeurs manquantes est un signal de chaîne de données, pas de clientèle.**
   - Dans l'API, les variables absentes de la requête sont considérées comme manquantes.
   - Une hausse soudaine des manquants signale donc souvent un appelant qui n'envoie plus un champ, ou une source en panne, plutôt qu'un changement de population.
   - Le PSI le détecte grâce à sa case « manquant », mais la cause est à chercher côté intégration.
3. **Ne pas juger la dérive sur trop peu de données.**
   - Sous 500 prédictions sur la période, l'API ne conclut pas : elle indique « n prédictions sur la période, 500 nécessaires pour évaluer la dérive ».
   - À faible trafic, il faut élargir la fenêtre (paramètre `hours` de `/monitoring`, ou `MONITORING_WINDOW_H`) plutôt qu'abaisser le minimum.
4. **Adapter le test au volume, et regarder l'ampleur, pas seulement la significativité.**
   - Sur de gros volumes, tout est « significatif ». Le PSI, avec ses seuils, mesure si l'écart compte.
5. **Une dérive en entrée sans dérive en sortie n'impose pas de réentraîner tout de suite**, mais elle oblige à vérifier.
   - Seuils de décision proposés :
     - PSI des probabilités > 0,1 ;
     - écart de taux de refus > 5 points ;
     - dérive forte durable sur une variable du top 20 ;
     - sur plusieurs fenêtres consécutives : analyse approfondie, puis réentraînement sur des données récentes.
6. **Récupérer la cible avec retard.**
   - La dérive des données n'est qu'un indicateur indirect.
   - La vraie mesure est la performance (AUC, coût métier FN/FP) sur les clients dont on connaît l'issue du crédit, quelques mois plus tard.
   - Le journal conserve l'identifiant de requête (`request_id`) pour permettre ce rapprochement.

## 5. Limites

- **Pas de cible sur `application_test`.** La performance réelle sur ces clients ne peut pas être mesurée. On ne mesure que la dérive des entrées et des sorties.
- **Pas de dérive temporelle.** `application_test` provient de la même période que l'entraînement. L'écart observé tient à la façon dont le jeu a été constitué (mix de produits, couverture du bureau), pas au temps qui passe. Une vraie production ajouterait l'évolution économique et celle des comportements.
- **Variables considérées une par une.** Le PSI ne voit pas un changement des relations entre variables quand chaque distribution reste stable. Le suivi des probabilités couvre en partie ce cas.

## 6. Reproduire l'étude

Les données Home Credit (CSV) et les fichiers intermédiaires restent en local (`data/` n'est pas versionné). Les sorties versionnées (`docs/etude_derive/`) ne contiennent que des statistiques agrégées.

```bash
# Environnement de l'API (.venv) : référence et production simulée
python scripts/build_reference_profile.py <dossier des CSV Home Credit>
python scripts/simulate_production.py <dossier des CSV Home Credit>

# Environnement de surveillance (.venv-monitoring, requirements-monitoring.txt) : mesures, figures, rapport Evidently
.venv-monitoring/Scripts/python scripts/drift_study.py
```

- Le dernier script régénère les figures de ce document et les résultats chiffrés ([docs/etude_derive/resultats.json](etude_derive/resultats.json)). Il produit aussi le rapport `reports/evidently_application_test.html`.
- Il s'exécute en moins de 2 minutes.

Le notebook [notebooks/etude_derive.ipynb](../notebooks/etude_derive.ipynb) mène la même étude pas à pas, avec les mêmes fonctions que le script. Il s'exécute dans le même environnement :

```bash
.venv-monitoring/Scripts/python -m nbconvert --to notebook --execute --inplace notebooks/etude_derive.ipynb
```

Pour surveiller les vraies prédictions de l'API :
- `/monitoring` (clé d'API requise) ;
- `python -m app.monitoring` ;
- `.venv-monitoring/Scripts/python scripts/evidently_report.py --hours 168`.

Pour analyser un fichier de clients plutôt que le journal, utiliser `evidently_report.py --current data/production_simulee.csv.gz`.
