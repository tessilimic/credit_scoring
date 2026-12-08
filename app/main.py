"""API de credit scoring, et son interface web (Gradio) servie sur /ui."""
from contextlib import asynccontextmanager

import math

import gradio as gr
from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, RedirectResponse

from app.config import get_settings
from app.model import get_threshold, load_metadata, load_model, score
from app.schemas import CHAMPS_OBLIGATOIRES, SCORES_EXTERNES, ClientFeatures, ModelInfo, Prediction
from app.ui import construire_interface

UI_PATH = "/ui"


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Chargement et validation au démarrage : une configuration invalide, des métadonnées
    # incohérentes ou un modèle absent empêchent l'API de démarrer (au lieu d'erreurs 500
    # à chaque requête), et la première requête n'a pas de latence.
    get_settings()
    load_metadata()
    load_model()
    yield


app = FastAPI(
    title="Credit Scoring API",
    description=f"Probabilité de défaut d'un client et décision d'octroi (modèle LightGBM). "
                f"Interface web : [{UI_PATH}]({UI_PATH}).",
    version="1.1.0",
    lifespan=lifespan,
)


def _json_valide(valeur):
    """Remplace NaN / Infinity (invalides en JSON) par leur texte, pour pouvoir les renvoyer."""
    if isinstance(valeur, float) and not math.isfinite(valeur):
        return str(valeur)
    if isinstance(valeur, dict):
        return {k: _json_valide(v) for k, v in valeur.items()}
    if isinstance(valeur, (list, tuple)):
        return [_json_valide(v) for v in valeur]
    return valeur


@app.exception_handler(RequestValidationError)
async def erreur_de_validation(_: Request, exc: RequestValidationError) -> JSONResponse:
    """Réponse 422 standard de FastAPI, mais qui reste du JSON valide quand la requête contenait
    NaN ou Infinity (sinon la sérialisation de l'erreur échoue et l'API renvoie une erreur 500)."""
    return JSONResponse(status_code=422, content={"detail": _json_valide(jsonable_encoder(exc.errors()))})


@app.get("/", include_in_schema=False)
def racine() -> RedirectResponse:
    """La page d'accueil (ex. celle du Space Hugging Face) mène à l'interface web."""
    return RedirectResponse(url=UI_PATH)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/model-info", response_model=ModelInfo)
def model_info() -> dict:
    return {**load_metadata().model_dump(), "decision_threshold": get_threshold(),
            "required_features": sorted(CHAMPS_OBLIGATOIRES) + [" ou ".join(SCORES_EXTERNES)]}


@app.post("/predict", response_model=Prediction)
def predict(client: ClientFeatures) -> Prediction:
    return Prediction(**score(client.model_dump(by_alias=True)))


# Interface web, servie par la même application (même conteneur, même port)
app = gr.mount_gradio_app(
    app, construire_interface(), path=UI_PATH,
    theme=gr.themes.Soft(), ssr_mode=False, footer_links=[],
)
