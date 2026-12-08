FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8000 \
    GRADIO_ANALYTICS_ENABLED=False \
    REQUIRE_AUTH=true

# REQUIRE_AUTH=true : l'image refuse de démarrer sans API_KEY (clé des endpoints) ni UI_PASSWORD
# (mot de passe de l'interface et de Swagger), à fournir à l'exécution (secrets du Space, docker run -e).

# libgomp1 est requis par LightGBM
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY app/ app/
COPY models/ models/

# L'API ne tourne pas en root ; logs/ (journal SQLite des prédictions) lui appartient.
# Sur Hugging Face, le disque du conteneur est effacé à chaque redémarrage : pour conserver le
# journal, activer le stockage persistant du Space et définir LOG_DB_PATH=/data/predictions.db
RUN useradd --create-home --uid 1000 api && mkdir -p /app/logs && chown api:api /app/logs
USER api

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health', timeout=4)"

# PORT peut être imposé par l'hébergeur (Render, Heroku, Cloud Run...)
# --no-access-log : chaque requête est déjà loggée en JSON par l'API (app/main.py), avec sa durée
# et son identifiant ; le log d'accès texte d'uvicorn ferait doublon
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT} --no-access-log"]
