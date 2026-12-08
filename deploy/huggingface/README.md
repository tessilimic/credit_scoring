---
title: Credit Scoring
emoji: ⚡
colorFrom: green
colorTo: indigo
sdk: docker
app_port: 8000
pinned: false
short_description: Probabilité de défaut d'un client (LightGBM)
---

# Credit Scoring API

API de credit scoring : pour un client, renvoie sa probabilité de défaut et la décision d'octroi
du crédit (modèle LightGBM, seuil de décision 0.51 optimisé sur un coût métier).

Ce Space est déployé automatiquement depuis le dépôt GitHub par la CI (ne pas le modifier ici :
les changements seraient écrasés au prochain déploiement).

| Endpoint      | Méthode | Description                                      |
|---------------|---------|--------------------------------------------------|
| `/ui`         | GET     | Interface web : saisir un client et voir son score |
| `/docs`       | GET     | Documentation interactive (Swagger)              |
| `/health`     | GET     | Vérifie que l'API répond                         |
| `/model-info` | GET     | Modèle, seuil, liste et type des variables       |
| `/predict`    | POST    | Probabilité de défaut et décision pour un client |
