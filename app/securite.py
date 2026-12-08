"""Contrôle d'accès.

- Endpoints de l'API (/predict, /model-info, /monitoring) : clé d'API dans l'en-tête X-API-Key
  (variable API_KEY). Pensé pour les appels de machine à machine.
- Pages pour les humains (interface web /ui, Swagger /docs, ReDoc /redoc, schéma /openapi.json) :
  identifiant et mot de passe HTTP Basic (UI_USERNAME, UI_PASSWORD), demandés par le navigateur.
  Tout /ui est couvert, y compris l'API interne de Gradio : sans cela, elle permettrait d'obtenir
  un score sans clé.
- /health et la redirection de / restent publics (sondes de disponibilité de Docker et du Space).

Une protection non configurée est désactivée (pratique en développement), avec un avertissement dans
les logs au démarrage. L'image Docker impose les deux (REQUIRE_AUTH=true) : sans identifiants, elle
refuse de démarrer.

Les comparaisons se font en temps constant (secrets.compare_digest) ; les secrets ne sont jamais
loggés ni enregistrés dans le journal. HTTPS est assuré par l'hébergeur (Hugging Face).
"""
import base64
import binascii
import secrets

from fastapi import HTTPException, Request, Security
from fastapi.responses import Response
from fastapi.security import APIKeyHeader

from app.config import get_settings

EN_TETE_CLE = "X-API-Key"
PAGES_PROTEGEES = ("/ui", "/docs", "/redoc", "/openapi.json")

_schema_cle = APIKeyHeader(name=EN_TETE_CLE, auto_error=False,
                           description="Clé d'API (variable API_KEY du service)")


def _egal(fourni: str, attendu: str) -> bool:
    return secrets.compare_digest(fourni.encode("utf-8"), attendu.encode("utf-8"))


def verifier_cle_api(cle: str | None = Security(_schema_cle)) -> None:
    """Dépendance FastAPI : exige la clé d'API si API_KEY est configurée."""
    attendue = get_settings().api_key
    if attendue is None:
        return
    if not cle or not _egal(cle, attendue.get_secret_value()):
        raise HTTPException(status_code=401, detail=f"Clé d'API manquante ou invalide (en-tête {EN_TETE_CLE})",
                            headers={"WWW-Authenticate": "ApiKey"})


def page_protegee(chemin: str) -> bool:
    return any(chemin == p or chemin.startswith(p + "/") for p in PAGES_PROTEGEES)


def identifiants_valides(authorization: str | None) -> bool:
    """Vérifie un en-tête « Authorization: Basic ... » ; toujours vrai sans mot de passe configuré."""
    settings = get_settings()
    if settings.ui_password is None:
        return True
    methode, _, valeur = (authorization or "").partition(" ")
    if methode.lower() != "basic":
        return False
    try:
        utilisateur, separateur, mot_de_passe = base64.b64decode(valeur, validate=True).decode("utf-8").partition(":")
    except (binascii.Error, UnicodeDecodeError):
        return False
    # Les deux comparaisons sont toujours faites : pas d'indice sur l'identifiant par le temps de réponse
    bon_utilisateur = _egal(utilisateur, settings.ui_username)
    bon_mot_de_passe = _egal(mot_de_passe, settings.ui_password.get_secret_value())
    return bool(separateur) and bon_utilisateur and bon_mot_de_passe


async def proteger_les_pages(request: Request, call_next):
    """Middleware : identifiant et mot de passe exigés pour l'interface web et la documentation."""
    if page_protegee(request.url.path) and not identifiants_valides(request.headers.get("authorization")):
        return Response("Authentification requise", status_code=401, media_type="text/plain; charset=utf-8",
                        headers={"WWW-Authenticate": 'Basic realm="Credit Scoring", charset="UTF-8"'})
    return await call_next(request)
