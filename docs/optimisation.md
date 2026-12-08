# Optimisation de la latence de `/predict`

On a profilé une demande de score, éliminé les deux postes qui faisaient l'essentiel du temps, et vérifié que les décisions du modèle n'avaient pas changé.

## En bref

| `POST /predict`, un client | p50 | p95 | p99 | Requêtes/s (une à la fois) |
|---|---|---|---|---|
| **Avant** | 184 ms | 256 ms | 312 ms | 5 |
| **Après** | **3,9 ms** | **6,7 ms** | **18,8 ms** | **196** |

- **47 fois plus rapide** en latence médiane.
- **Aucune régression.** Sur les 61 503 clients du holdout du notebook et les 48 744 clients de la production simulée, les probabilités sont **identiques au bit près**. Aucune décision ne change ; l'AUC, le coût métier et les indicateurs par sexe et par âge sont inchangés.
- **Deux causes, trouvées au profilage (cProfile) :**
  1. La mise en forme des données en pandas, colonne par colonne : **97 ms**, alors que le modèle lui-même calcule en 0,07 ms. Elle est remplacée par une construction directe de la matrice d'entrée en numpy.
  2. Une connexion SQLite ouverte à chaque écriture du journal : **17 ms**, à cause du mode WAL. La connexion est désormais gardée ouverte.

Mesures faites sur un poste Windows à 12 cœurs (Python 3.11, scikit-learn 1.9.1, LightGBM 4.7.0, pandas 3.1.1), avec un vrai serveur uvicorn et une connexion HTTP gardée ouverte. Les valeurs absolues diffèrent sur le Space Hugging Face (Linux, 2 vCPU partagés), mais les rapports entre postes restent les mêmes.

## 1. Profilage

### Méthode

Le script [scripts/benchmark_inference.py](../scripts/benchmark_inference.py) fait quatre mesures :
- un profil **cProfile** de `score()`, la fonction de prédiction partagée par `/predict` et l'interface web ;
- le chronométrage de chaque étape d'une demande ;
- la latence de bout en bout de `POST /predict` sur un serveur uvicorn ;
- la non-régression.

La configuration « avant » rejoue exactement l'ancien code : pipeline complet et une connexion SQLite par écriture. Les profils complets sont écrits dans `reports/profil_avant.prof` et `reports/profil_apres.prof`, non versionnés. On peut les explorer avec `snakeviz` ou `pstats`.

### Ce que montre cProfile (avant)

Une prédiction exécutait **304 899 appels de fonctions Python**, dont **73 % du temps dans pandas**.

| Fonction (temps propre) | Appels par prédiction | Rôle |
|---|---|---|
| `isinstance` | 80 945 | Vérifications de types internes à pandas |
| `pandas … managers.py (iset)` | 458 | Remplacement d'une colonne dans le DataFrame |
| `pandas … dtypes/base.py (find)`, `construct_from_string` | 921 / 9 724 | Résolution du type cible de `astype` |
| `pandas … construction.py (sanitize_array)` | 928 | Conversion de chaque colonne |
| `pandas … blocks.py (delete)`, `_iset_split_block` | 444 / 444 | Réorganisation des blocs mémoire après chaque remplacement |

Ces 458 appels viennent de `build_frame`. Pour **chacune des 458 variables**, elle faisait trois opérations :
- `pd.to_numeric` ;
- `astype("float64")` ;
- une réaffectation `df[col] = …`, qui oblige pandas à découper et recopier ses blocs mémoire.

C'est le coût fixe de la manipulation d'un DataFrame, répété 458 fois. Il est indépendant du volume de données : une seule ligne coûtait presque autant qu'un lot.

### Temps par étape

| Étape | Avant (p50) | Après (p50) |
|---|---|---|
| Validation de la requête (Pydantic) | 0,18 ms | 0,18 ms |
| Mise en forme des données | **97 ms** (`build_frame`, pandas) | **0,05 ms** (matrice numpy) |
| Prétraitement (`ColumnTransformer` : one-hot des catégorielles) | 9,8 ms | inclus ci-dessus |
| Modèle LightGBM | 2,6 ms (tous les cœurs) | **0,07 ms** (un thread) |
| **`score()` complet** | **169 ms** | **0,15 ms** |
| Écriture dans le journal SQLite | **17,4 ms** | **0,46 ms** |

Le total « avant » de `score()` dépasse la somme des étapes : la création du DataFrame et la validation des noms de colonnes par scikit-learn s'y ajoutent.

## 2. Optimisations

### 2.1 Matrice d'entrée construite directement (≈ 169 ms gagnés)

Le pipeline du notebook fait peu de choses au moment de prédire :
- les 442 variables numériques sont passées **telles quelles** ;
- les 16 catégorielles sont **imputées** (valeur `MANQUANT`), puis **encodées en one-hot** (146 colonnes) ;
- les 588 colonnes résultantes vont au modèle LightGBM.

`PreparationRapide` ([app/model.py](../app/model.py)) produit cette matrice directement en numpy :
- une ligne de 588 zéros ;
- les valeurs numériques copiées en une seule opération, `None` devenant `NaN` ;
- pour chaque catégorielle, un 1 dans la colonne de sa modalité.

La matrice est ensuite passée au booster LightGBM.

**Les paramètres sont lus dans le pipeline entraîné lui-même, pas recopiés à la main.** On y prend l'ordre des colonnes, les modalités apprises par le OneHotEncoder et la valeur d'imputation. Un nouveau modèle exporté est donc pris en compte sans modifier le code.

Le chemin d'origine (`build_frame` puis pipeline complet) reste dans le code comme **référence**. Il sert à trois choses :

1. **Vérification au démarrage.** Sur les clients d'exemple et des cas limites (aucune variable, catégorielles manquantes, tout à `null`), le chemin rapide doit redonner exactement les probabilités du pipeline.
2. **Repli automatique.** Si le pipeline change de forme après un réentraînement (autre transformation, autre modèle) ou si un écart apparaît, l'API utilise le pipeline complet. Elle reste correcte, simplement plus lente, et le signale dans les logs (`"fast_path": false`).
3. **Comparaison dans les tests.**

### 2.2 LightGBM sur un seul thread pour les petits lots (≈ 2,5 ms gagnés)

Le modèle a été entraîné avec `n_jobs=-1` : il prédisait sur tous les cœurs. Pour un seul client, lancer et synchroniser 12 threads coûte **2,5 ms**, alors que le parcours des 300 arbres en prend **0,07**.

En dessous de 256 clients, la prédiction se fait maintenant sur un thread ; au-delà, sur tous les cœurs. Sur le Space et ses 2 vCPU partagés, cela évite aussi que des requêtes simultanées se disputent les cœurs.

Le résultat est identique : chaque client est calculé par un seul thread, quel que soit le réglage.

### 2.3 Connexion SQLite gardée ouverte (≈ 17 ms gagnés)

Le journal ouvrait et fermait une connexion à chaque prédiction. L'ouverture seule ne coûte que 0,2 ms, mais **en mode WAL, la fermeture de la dernière connexion déclenche un checkpoint** : SQLite recopie le journal WAL dans la base et supprime le fichier `-wal`. L'écriture suivante doit le recréer.

| Variante d'écriture | p50 |
|---|---|
| Une connexion par écriture (avant) | 17,8 ms |
| Une connexion par écriture, `synchronous=NORMAL` | 16,1 ms |
| Connexion persistante, `synchronous=FULL` | 3,2 ms |
| **Connexion persistante, `synchronous=NORMAL`** (après) | **0,5 ms** |

La connexion d'écriture est désormais unique, gardée ouverte et protégée par un verrou. Les lectures de l'analyse gardent leur propre connexion ; le mode WAL leur permet de lire sans bloquer les écritures.

`synchronous=NORMAL` est le réglage recommandé par SQLite en mode WAL :
- la base n'est **jamais corrompue** ;
- une **coupure de courant** ou un **plantage du système** (pas un plantage de l'application) peut faire perdre les toutes dernières écritures.

C'est acceptable pour un journal de surveillance.

## 3. Non-régression

### Précision : probabilités identiques au bit près

| Comparaison | Clients | Écart max. | Probabilités différentes | Décisions différentes |
|---|---|---|---|---|
| Holdout du notebook : nouveau chemin client par client, comme dans l'API, contre ancien chemin | 61 503 | 0 | 0 | 0 |
| Holdout : nouveau chemin en lot (multithread) contre ancien | 61 503 | 0 | 0 | 0 |
| Holdout : nouveau chemin contre pipeline appliqué au DataFrame, comme dans le notebook | 61 503 | 0 | 0 | 0 |
| Production simulée (`application_test`) contre probabilités enregistrées par l'ancien chemin | 48 744 | 0 | 0 | 0 |

L'égalité est exacte, sans tolérance : le booster reçoit la même matrice de nombres flottants et fait donc les mêmes calculs.

### Indicateurs du modèle (holdout, seuil 0,51)

| | Avant | Après |
|---|---|---|
| AUC | 0,788871 | 0,788871 |
| Taux de refus | 29,51 % | 29,51 % |
| Défauts détectés (rappel) | 69,65 % | 69,65 % |
| Faux négatifs / faux positifs | 1 507 / 14 689 | 1 507 / 14 689 |
| Coût métier par client (10 × FN + FP) | 0,4839 | 0,4839 |

### Biais : indicateurs par groupe inchangés

| Groupe | Clients | AUC | Taux de refus | Rappel | Avant = après |
|---|---|---|---|---|---|
| Femmes | 40 561 | 0,783 | 24,9 % | 64,6 % | oui |
| Hommes | 20 940 | 0,788 | 38,4 % | 76,3 % | oui |
| Moins de 30 ans | 8 905 | 0,765 | 48,7 % | 81,8 % | oui |
| 30-44 ans | 24 744 | 0,796 | 32,6 % | 73,5 % | oui |
| 45-59 ans | 20 663 | 0,783 | 22,9 % | 61,6 % | oui |
| 60 ans et plus | 7 191 | 0,744 | 14,2 % | 43,7 % | oui |

Les décisions étant identiques client par client, l'optimisation ne peut ni créer ni modifier un biais.

**Le modèle, lui, présente des écarts entre groupes**, antérieurs à cette optimisation :
- les hommes sont refusés 1,5 fois plus que les femmes (38 % contre 25 %) ;
- les moins de 30 ans sont refusés trois fois plus que les 60 ans et plus.

Ces écarts suivent en partie des taux de défaut réellement différents : le rappel varie dans le même sens. Ils mériteraient une analyse d'équité dédiée (taux de défaut réel par groupe, égalité des chances). C'est une question de modèle, hors du périmètre de l'optimisation.

### Tests ajoutés

Dans [tests/integration/test_inference.py](../tests/integration/test_inference.py), exécutés en CI :
- **égalité exacte des probabilités** entre chemin rapide et pipeline, sur **2 000 clients synthétiques** tirés selon les distributions d'entraînement : valeurs manquantes (`None` et `NaN`), valeurs exactement sur les seuils des déciles, toutes les modalités ; en lot et client par client ;
- matrice identique à la sortie du `ColumnTransformer` ;
- cas particuliers : modalité inconnue, valeur d'imputation fournie directement, entiers, NaN, client vide ;
- **repli sur le pipeline** si sa forme n'est pas prise en charge ou si un écart apparaît, avec avertissement dans les logs ;
- garde-fou de latence : médiane de `score()` sous 20 ms. La borne est volontairement large pour ne pas dépendre de la machine, mais elle détecte un retour au chemin lent (> 100 ms).

Dans [tests/unit/test_journal.py](../tests/unit/test_journal.py) : connexion d'écriture réutilisée, rouverte après une erreur ou après fermeture, écriture visible aussitôt par une autre connexion.

### Défaut révélé par l'accélération

Après optimisation, un test de l'analyse du journal échouait sous Windows : un rapport demandé juste après des prédictions ne les comptait pas.

- **Cause :** sous Windows, l'horloge n'avance que par pas de 1 à 15 ms.
  - Avant, une écriture prenait 17 ms, donc l'horloge avait toujours avancé entre l'écriture et l'analyse.
  - Maintenant, les appels et la fin de la fenêtre d'analyse peuvent porter le même horodatage, et la borne de fin, stricte, les excluait.
- **Correction :** un rapport « en direct » (`/monitoring`, analyse périodique) lit désormais tout ce qui est déjà enregistré ([app/monitoring.py](../app/monitoring.py)). Un test reproduit le cas en figeant l'horloge.
- **Portée :** sous Linux (CI, Space), la résolution de l'horloge est de l'ordre de la microseconde, et le cas restait théorique.

## 4. Où passe le temps maintenant, et pistes

| Poste (p50, après) | Temps |
|---|---|
| Socle HTTP : uvicorn, deux middlewares, routage (mesuré sur `GET /health`) | 1,7 ms |
| Spécifique à `/predict` : lecture du JSON (458 champs), validation, passage par le pool de threads, réponse, log | ~1,7 ms |
| Écriture dans le journal | ~0,7 ms |
| dont modèle (préparation + LightGBM) | 0,15 ms |

Le modèle ne représente plus que 4 % de la latence : les gains restants sont dans le service web.

**Pistes, par gain attendu :**

1. **Middlewares ASGI purs.**
   - Le traçage et la protection des pages utilisent `@app.middleware("http")` (`BaseHTTPMiddleware` de Starlette), dont le surcoût est connu.
   - Des middlewares ASGI écrits directement réduiraient le socle de 1,7 ms, sur toutes les routes.
2. **Journal hors du chemin de la réponse.**
   - Une file d'attente et un thread d'écriture, qui insère par lots, retireraient ~0,7 ms et surtout les pics (p99) liés au disque.
   - En contrepartie, les écritures en attente sont perdues si le processus est tué, et les tests doivent attendre le vidage de la file.
3. **Endpoint asynchrone.**
   - `predict` est une fonction synchrone, exécutée dans le pool de threads, ce qui coûte un aller-retour entre threads.
   - Avec 0,15 ms de calcul, l'exécuter directement dans la boucle d'événements serait plus rapide. Mais un calcul plus long (gros lot, modèle plus lourd) bloquerait toutes les requêtes : à mesurer sous charge avant de trancher.
4. **Charge concurrente et workers.**
   - Les mesures ci-dessus sont séquentielles.
   - Il reste à mesurer le débit sous charge (locust ou k6) sur le Space. Si nécessaire, passer à plusieurs workers uvicorn ; LightGBM à un thread s'y prête.
5. **Endpoint par lot.** Pour noter beaucoup de clients d'un coup : le chemin rapide traite les 61 503 clients du holdout en lot, sur tous les cœurs, sans coût par requête.
6. **Moins de variables.**
   - Les 458 variables pèsent sur la lecture du JSON et sur la validation (≈ 0,3 ms), et sur le volume de données à transmettre et à journaliser.
   - Garder les variables utiles imposerait de réentraîner et de valider à nouveau le modèle : c'est une décision de modélisation.

**Écartées, car le modèle ne coûte plus que 0,07 ms :**
- compilation des arbres (treelite, lleaves) ;
- export ONNX ;
- quantification ;
- réduction du nombre d'arbres, qui changerait en plus les prédictions.

## 5. Reproduire

```bash
python scripts/benchmark_inference.py                                           # profils cProfile, latences avant / après
python scripts/benchmark_inference.py --donnees <dossier des CSV Home Credit>   # + non-régression sur le holdout (≈ 5 min)
```

- **Résultats chiffrés :** [docs/optimisation/resultats.json](optimisation/resultats.json).
- **Profils cProfile :** `reports/profil_avant.prof`, `reports/profil_apres.prof`. Pour les explorer : `python -m pstats reports/profil_avant.prof`, ou `snakeviz`.
