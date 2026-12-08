"""API de credit scoring, et son interface web (Gradio) servie sur /ui."""
import asyncio
import time
from contextlib import asynccontextmanager, suppress
from uuid import uuid4

import gradio as gr
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, RedirectResponse

from app.config import get_settings
from app.journal import Appel, configurer_logs, get_journal, journaliser, json_valide, logger
from app.model import get_threshold, load_metadata, load_model, load_preparation_rapide, score
from app.monitoring import Rapport, load_reference_profile, rapport, seuils_configures, surveiller
from app.schemas import CHAMPS_OBLIGATOIRES, SCORES_EXTERNES, ClientFeatures, ModelInfo, Prediction
from app.securite import proteger_les_pages, verifier_cle_api
from app.ui import construire_interface

UI_PATH = "/ui"
PREDICT_PATH = "/predict"
# Pas de log INFO pour ces chemins : healthcheck toutes les 30 s, fichiers de l'interface web
CHEMINS_SILENCIEUX = ("/health", UI_PATH)


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Chargement et validation au démarrage : une configuration invalide, des métadonnées
    # incohérentes ou un modèle absent empêchent l'API de démarrer (au lieu d'erreurs 500
    # à chaque requête), et la première requête n'a pas de latence.
    settings = get_settings()
    configurer_logs()
    load_metadata()
    load_model()
    rapide = load_preparation_rapide() is not None   # vérifiée contre le pipeline (app/model.py)
    load_reference_profile()
    get_journal()   # crée le journal (et son dossier) : un chemin non inscriptible est vu au démarrage
    surveillance = (asyncio.create_task(surveiller(settings.monitoring_interval_s))
                    if settings.log_enabled and settings.monitoring_interval_s > 0 else None)
    logger.info("API démarrée", extra={"champs": {
        "event": "startup", "model_version": load_metadata().model_version,
        "journal": str(settings.log_db_path) if settings.log_enabled else None,
        "monitoring_interval_s": settings.monitoring_interval_s, "fast_path": rapide,
        "api_key": settings.api_key is not None, "ui_password": settings.ui_password is not None}})
    if settings.api_key is None:
        logger.warning("API_KEY non défini : /predict, /model-info et /monitoring sont accessibles sans clé",
                       extra={"champs": {"event": "security"}})
    if settings.ui_password is None:
        logger.warning("UI_PASSWORD non défini : l'interface web et Swagger sont accessibles sans mot de passe",
                       extra={"champs": {"event": "security"}})
    yield
    if surveillance:
        surveillance.cancel()
        with suppress(asyncio.CancelledError):
            await surveillance
    if (journal := get_journal()) is not None:
        journal.fermer()


app = FastAPI(
    title="Credit Scoring API",
    description=f"Probabilité de défaut d'un client et décision d'octroi (modèle LightGBM). "
                f"Interface web : [{UI_PATH}]({UI_PATH}).\n\n"
                f"Les endpoints exigent une clé d'API dans l'en-tête `X-API-Key` (bouton **Authorize**).",
    version="1.3.0",
    lifespan=lifespan,
)

# Identifiant et mot de passe pour l'interface web et la documentation. Déclaré avant le traçage :
# le middleware de traçage, ajouté ensuite, l'englobe et logge aussi les accès refusés (401).
app.middleware("http")(proteger_les_pages)


@app.middleware("http")
async def tracer_les_appels(request: Request, call_next):
    """Chaque requête : identifiant (en-tête X-Request-ID, repris du client s'il en envoie un),
    durée, une ligne de log JSON ; et, pour /predict, un enregistrement dans le journal SQLite."""
    debut = time.perf_counter()
    request.state.request_id = request.headers.get("x-request-id") or uuid4().hex
    try:
        response = await call_next(request)
    except Exception as exc:   # erreur non gérée : le client reçoit une réponse 500
        await _tracer(request, debut, 500, erreur=f"{type(exc).__name__}: {exc}")
        raise
    response.headers["X-Request-ID"] = request.state.request_id
    await _tracer(request, debut, response.status_code)
    return response


async def _tracer(request: Request, debut: float, code: int, erreur: str | None = None) -> None:
    duree_ms = (time.perf_counter() - debut) * 1000
    chemin, etat = request.url.path, request.state
    champs = {"event": "request", "request_id": etat.request_id, "method": request.method, "path": chemin,
              "status": code, "latency_ms": round(duree_ms, 2)}
    if erreur:
        logger.error("Erreur pendant le traitement de la requête", extra={"champs": {**champs, "error": erreur}})
    elif not chemin.startswith(CHEMINS_SILENCIEUX):
        logger.info(f"{request.method} {chemin} {code}", extra={"champs": champs})
    else:
        logger.debug(f"{request.method} {chemin} {code}", extra={"champs": champs})

    if chemin == PREDICT_PATH and request.method == "POST":
        sortie = getattr(etat, "sortie", None) or {}
        appel = Appel(
            source="api", endpoint=chemin, request_id=etat.request_id, http_status=code, latency_ms=duree_ms,
            status="ok" if code < 400 else "invalid" if code < 500 else "error",
            inputs=getattr(etat, "entrees", None), error=erreur or getattr(etat, "erreur", None),
            probability=sortie.get("probability"), decision=sortie.get("decision"),
            threshold=sortie.get("threshold"), model_version=_version_modele())
        await run_in_threadpool(journaliser, appel)


def _version_modele() -> str | None:
    try:
        return str(load_metadata().model_version)
    except Exception:
        return None


@app.exception_handler(RequestValidationError)
async def erreur_de_validation(request: Request, exc: RequestValidationError) -> JSONResponse:
    """Réponse 422 standard de FastAPI, mais qui reste du JSON valide quand la requête contenait
    NaN ou Infinity (sinon la sérialisation de l'erreur échoue et l'API renvoie une erreur 500).
    La requête refusée est conservée pour le journal, telle que reçue."""
    erreurs = json_valide(jsonable_encoder(exc.errors()))
    request.state.entrees = exc.body
    request.state.erreur = "; ".join(f"{'.'.join(map(str, e['loc']))} : {e['msg']}" for e in erreurs)
    return JSONResponse(status_code=422, content={"detail": erreurs})


@app.get("/", include_in_schema=False)
def racine() -> RedirectResponse:
    """La page d'accueil (ex. celle du Space Hugging Face) mène à l'interface web."""
    return RedirectResponse(url=UI_PATH)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/model-info", response_model=ModelInfo, dependencies=[Depends(verifier_cle_api)])
def model_info() -> dict:
    return {**load_metadata().model_dump(), "decision_threshold": get_threshold(),
            "required_features": sorted(CHAMPS_OBLIGATOIRES) + [" ou ".join(SCORES_EXTERNES)]}


@app.post(PREDICT_PATH, response_model=Prediction, dependencies=[Depends(verifier_cle_api)])
def predict(client: ClientFeatures, request: Request) -> Prediction:
    request.state.entrees = client.model_dump(by_alias=True, exclude_none=True)
    resultat = score(client.model_dump(by_alias=True))
    request.state.sortie = resultat
    return Prediction(**resultat)


@app.get("/monitoring", response_model=Rapport, dependencies=[Depends(verifier_cle_api)])
def monitoring(hours: float = Query(24, gt=0, le=24 * 90, description="Période analysée, en heures")) -> Rapport:
    """Analyse du journal des prédictions : dérive des données et des scores par rapport aux données
    d'entraînement, taux d'erreur, latence. Statistiques agrégées uniquement (aucune donnée client)."""
    journal = get_journal()
    if journal is None:
        raise HTTPException(status_code=503, detail="Journalisation désactivée (LOG_ENABLED=false)")
    return rapport(journal, hours, load_reference_profile(), seuils_configures())


# Interface web, servie par la même application (même conteneur, même port)
app = gr.mount_gradio_app(
    app, construire_interface(), path=UI_PATH,
    theme=gr.themes.Soft(), ssr_mode=False, footer_links=[],
)
