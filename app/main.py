"""API de credit scoring, et son interface web (Gradio) servie sur /ui."""
from contextlib import asynccontextmanager

import gradio as gr
from fastapi import FastAPI
from fastapi.responses import RedirectResponse

from app.model import get_threshold, load_metadata, load_model, score
from app.schemas import CHAMPS_OBLIGATOIRES, SCORES_EXTERNES, ClientFeatures, ModelInfo, Prediction
from app.ui import construire_interface

UI_PATH = "/ui"


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Chargement au démarrage : erreur immédiate si le modèle est absent,
    # et pas de latence sur la première requête.
    load_model()
    yield


app = FastAPI(
    title="Credit Scoring API",
    description=f"Probabilité de défaut d'un client et décision d'octroi (modèle LightGBM). "
                f"Interface web : [{UI_PATH}]({UI_PATH}).",
    version="1.1.0",
    lifespan=lifespan,
)


@app.get("/", include_in_schema=False)
def racine() -> RedirectResponse:
    """La page d'accueil (ex. celle du Space Hugging Face) mène à l'interface web."""
    return RedirectResponse(url=UI_PATH)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/model-info", response_model=ModelInfo)
def model_info() -> dict:
    meta = load_metadata()
    return {**meta, "decision_threshold": get_threshold(),
            "required_features": sorted(CHAMPS_OBLIGATOIRES) + [" ou ".join(SCORES_EXTERNES)]}


@app.post("/predict", response_model=Prediction)
def predict(client: ClientFeatures) -> Prediction:
    return Prediction(**score(client.model_dump(by_alias=True)))


# Interface web, servie par la même application (même conteneur, même port)
app = gr.mount_gradio_app(
    app, construire_interface(), path=UI_PATH,
    theme=gr.themes.Soft(), ssr_mode=False, footer_links=[],
)
