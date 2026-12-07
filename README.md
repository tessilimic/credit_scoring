# credit_scoring

API de credit scoring : expose un modèle de prédiction du risque de défaut d'un client.

## Structure

```
app/          code de l'API (FastAPI)
models/       modèle entraîné (model.joblib)
notebooks/    exploration et entraînement
tests/        tests unitaires (pytest)
```

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows (source .venv/bin/activate sous Linux/macOS)
pip install -r requirements.txt
```

## Lancer l'API

```bash
uvicorn app.main:app --reload
```

Documentation interactive : http://127.0.0.1:8000/docs

| Endpoint   | Méthode | Description                        |
|------------|---------|------------------------------------|
| `/health`  | GET     | Vérifie que l'API répond           |
| `/predict` | POST    | Probabilité de défaut + décision   |

Variables d'environnement : `MODEL_PATH`, `DECISION_THRESHOLD` (défaut 0.5).

## Tests

```bash
pytest
```

## Docker

```bash
docker build -t credit-scoring .
docker run -p 8000:8000 credit-scoring
```
