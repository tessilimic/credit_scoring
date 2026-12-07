"""API de credit scoring."""
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import RedirectResponse

from app.model import decide, get_threshold, load_metadata, load_model, predict_proba
from app.schemas import ClientFeatures, ModelInfo, Prediction


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Chargement au démarrage : erreur immédiate si le modèle est absent,
    # et pas de latence sur la première requête.
    load_model()
    yield


app = FastAPI(
    title="Credit Scoring API",
    description="Probabilité de défaut d'un client et décision d'octroi (modèle LightGBM).",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/", include_in_schema=False)
def racine() -> RedirectResponse:
    """La page d'accueil (ex. celle du Space Hugging Face) mène à la documentation interactive."""
    return RedirectResponse(url="/docs")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/model-info", response_model=ModelInfo)
def model_info() -> dict:
    meta = load_metadata()
    return {**meta, "decision_threshold": get_threshold()}


@app.post("/predict", response_model=Prediction)
def predict(client: ClientFeatures) -> Prediction:
    proba = float(predict_proba([client.model_dump(by_alias=True)])[0])
    threshold = get_threshold()
    return Prediction(probability=proba, decision=decide(proba, threshold), threshold=threshold)
