"""Journalisation : appels de prédiction dans SQLite, logs applicatifs en JSON sur la sortie standard.

- Table `prediction_calls` : un enregistrement par demande de score (endpoint /predict et
  interface web), y compris les demandes refusées (422) et en erreur (500) : horodatage,
  identifiant de requête, entrées reçues, probabilité, décision, seuil, durée, erreur.
  C'est la matière de l'analyse automatique (app/monitoring.py) : dérive des données,
  taux d'erreur, latence.
- Logger `credit_scoring` : une ligne JSON par appel HTTP et par alerte, lisible dans les logs
  du conteneur (et du Space Hugging Face).

L'écriture dans le journal ne doit jamais faire échouer une prédiction : une erreur d'écriture
est signalée dans les logs, et la réponse est renvoyée normalement.
"""
import json
import logging
import math
import sqlite3
import sys
import threading
from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Literal

from app.config import get_settings

logger = logging.getLogger("credit_scoring")

TAILLE_MAX_TEXTE = 100_000   # corps de requête invalide ou message d'erreur : tronqués au-delà

SCHEMA = """
CREATE TABLE IF NOT EXISTS prediction_calls (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp     TEXT    NOT NULL,                -- ISO 8601, UTC
    request_id    TEXT,
    source        TEXT    NOT NULL,                -- api | ui
    endpoint      TEXT    NOT NULL,
    status        TEXT    NOT NULL CHECK (status IN ('ok', 'invalid', 'error')),
    http_status   INTEGER,
    latency_ms    REAL    NOT NULL,
    inputs        TEXT,                            -- JSON : variables reçues (telles que reçues si invalides)
    probability   REAL,
    decision      TEXT,
    threshold     REAL,
    model_version TEXT,
    error         TEXT
);
CREATE INDEX IF NOT EXISTS idx_prediction_calls_timestamp ON prediction_calls (timestamp);
"""
COLONNES = ("timestamp", "request_id", "source", "endpoint", "status", "http_status", "latency_ms",
            "inputs", "probability", "decision", "threshold", "model_version", "error")

Statut = Literal["ok", "invalid", "error"]


def maintenant() -> datetime:
    return datetime.now(timezone.utc)


def horodatage(instant: datetime) -> str:
    """Format unique (UTC, microsecondes) : l'ordre alphabétique est l'ordre chronologique."""
    return instant.astimezone(timezone.utc).isoformat(timespec="microseconds")


def json_valide(valeur):
    """Remplace NaN / Infinity (invalides en JSON) par leur texte, récursivement."""
    if isinstance(valeur, float) and not math.isfinite(valeur):
        return str(valeur)
    if isinstance(valeur, dict):
        return {str(k): json_valide(v) for k, v in valeur.items()}
    if isinstance(valeur, (list, tuple)):
        return [json_valide(v) for v in valeur]
    return valeur


def _tronquer(texte: str | None) -> str | None:
    return texte if texte is None or len(texte) <= TAILLE_MAX_TEXTE else texte[:TAILLE_MAX_TEXTE] + "…"


@dataclass
class Appel:
    """Une demande de score et son résultat."""
    source: Literal["api", "ui"]
    endpoint: str
    status: Statut
    latency_ms: float
    http_status: int | None = None
    inputs: object = None
    probability: float | None = None
    decision: str | None = None
    threshold: float | None = None
    error: str | None = None
    request_id: str | None = None
    model_version: str | None = None
    timestamp: datetime = field(default_factory=maintenant)

    def ligne(self) -> tuple:
        if isinstance(self.inputs, bytes):
            self.inputs = self.inputs.decode("utf-8", errors="replace")
        entrees = None if self.inputs is None else _tronquer(
            json.dumps(json_valide(self.inputs), ensure_ascii=False, allow_nan=False, default=str))
        valeurs = {**self.__dict__, "timestamp": horodatage(self.timestamp), "inputs": entrees,
                   "error": _tronquer(self.error),
                   "model_version": None if self.model_version is None else str(self.model_version)}
        return tuple(valeurs[c] for c in COLONNES)


INSERTION = f"INSERT INTO prediction_calls ({', '.join(COLONNES)}) VALUES ({', '.join('?' * len(COLONNES))})"


class Journal:
    """Journal SQLite des appels de prédiction, utilisable depuis plusieurs threads (requêtes
    servies en parallèle).

    - Écritures : une connexion gardée ouverte, protégée par un verrou (une écriture dure moins
      d'une milliseconde). Ouvrir une connexion par écriture coûtait environ 17 ms par prédiction :
      en mode WAL, la fermeture de la dernière connexion recopie le WAL dans la base et le supprime,
      et l'écriture suivante doit le recréer (voir docs/optimisation.md).
    - synchronous=NORMAL, réglage recommandé par SQLite en mode WAL : la base reste toujours
      cohérente ; seule une coupure de courant ou un plantage du système (pas de l'application)
      peut faire perdre les toutes dernières écritures. Avec FULL, chaque écriture attend le disque
      (environ 3 ms).
    - Lectures (analyse) : une connexion par opération ; le mode WAL permet de lire sans bloquer
      les écritures."""

    def __init__(self, chemin: Path):
        self.chemin = Path(chemin)
        self.chemin.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connexion()) as cnx:
            cnx.execute("PRAGMA journal_mode=WAL")
            cnx.executescript(SCHEMA)
        self._verrou = threading.Lock()
        self._ecriture: sqlite3.Connection | None = None

    def _connexion(self) -> sqlite3.Connection:
        cnx = sqlite3.connect(self.chemin, timeout=10)
        cnx.row_factory = sqlite3.Row
        return cnx

    def enregistrer(self, appel: Appel) -> None:
        ligne = appel.ligne()   # sérialisation des entrées en dehors du verrou
        with self._verrou:
            if self._ecriture is None:
                self._ecriture = sqlite3.connect(self.chemin, timeout=10, check_same_thread=False)
                self._ecriture.execute("PRAGMA synchronous=NORMAL")
            try:
                with self._ecriture:   # transaction : validée, ou annulée en cas d'erreur
                    self._ecriture.execute(INSERTION, ligne)
            except sqlite3.Error:
                # connexion peut-être inutilisable (fichier supprimé, disque plein...) : rouverte à
                # la prochaine écriture
                self._fermer_ecriture()
                raise

    def _fermer_ecriture(self) -> None:
        if self._ecriture is not None:
            self._ecriture.close()
            self._ecriture = None

    def fermer(self) -> None:
        """Ferme la connexion d'écriture (arrêt de l'API). Une écriture ultérieure la rouvre."""
        with self._verrou:
            self._fermer_ecriture()

    def lire(self, depuis: datetime | None = None, jusqu_a: datetime | None = None,
             source: str | None = None) -> list[dict]:
        """Appels de la période [depuis, jusqu_a[, du plus ancien au plus récent ; `inputs` décodé."""
        conditions, parametres = [], []
        if depuis is not None:
            conditions.append("timestamp >= ?")
            parametres.append(horodatage(depuis))
        if jusqu_a is not None:
            conditions.append("timestamp < ?")
            parametres.append(horodatage(jusqu_a))
        if source is not None:
            conditions.append("source = ?")
            parametres.append(source)
        where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        with closing(self._connexion()) as cnx:
            lignes = cnx.execute(f"SELECT * FROM prediction_calls {where} ORDER BY timestamp, id", parametres).fetchall()
        appels = []
        for ligne in lignes:
            appel = dict(ligne)
            if appel["inputs"] is not None:
                try:
                    appel["inputs"] = json.loads(appel["inputs"])
                except json.JSONDecodeError:   # corps tronqué
                    pass
            appels.append(appel)
        return appels

    def compter(self) -> int:
        with closing(self._connexion()) as cnx:
            return cnx.execute("SELECT COUNT(*) FROM prediction_calls").fetchone()[0]


@lru_cache(maxsize=8)
def _journal(chemin: Path) -> Journal:
    return Journal(chemin)


def get_journal() -> Journal | None:
    """Journal configuré (LOG_DB_PATH), ou None si la journalisation est désactivée (LOG_ENABLED=false)."""
    settings = get_settings()
    return _journal(settings.log_db_path) if settings.log_enabled else None


def journaliser(appel: Appel) -> None:
    """Enregistre un appel ; une erreur d'écriture est loggée mais jamais propagée."""
    try:
        journal = get_journal()
        if journal is not None:
            journal.enregistrer(appel)
    except Exception:
        logger.exception("Échec de l'écriture dans le journal des prédictions",
                         extra={"champs": {"event": "journal_error", "request_id": appel.request_id}})


# ---------- Logs applicatifs ----------

class FormatJSON(logging.Formatter):
    """Une ligne JSON par log : facile à filtrer (grep, jq) et à ingérer par un outil de logs.
    Les champs passés par `extra={"champs": {...}}` sont ajoutés à la ligne."""

    def format(self, record: logging.LogRecord) -> str:
        ligne = {
            "time": datetime.fromtimestamp(record.created, timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            **getattr(record, "champs", {}),
        }
        if record.exc_info:
            ligne["exception"] = self.formatException(record.exc_info)
        return json.dumps(json_valide(ligne), ensure_ascii=False, default=str)


def configurer_logs() -> None:
    """Logs JSON sur la sortie standard, au niveau LOG_LEVEL. Idempotent."""
    logger.setLevel(get_settings().log_level)
    if not any(isinstance(h.formatter, FormatJSON) for h in logger.handlers):
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(FormatJSON())
        logger.addHandler(handler)
