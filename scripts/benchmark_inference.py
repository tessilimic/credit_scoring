"""Latence de l'inférence avant / après optimisation, et vérification de l'absence de régression.

Mesures (résultats dans docs/optimisation/resultats.json, analyse dans docs/optimisation.md) :

1. Profil cProfile de score() sur les deux chemins de prédiction (app/model.py) : pipeline complet
   (référence, chemin d'avant l'optimisation) et préparation rapide. Temps par bibliothèque, fonctions
   les plus coûteuses ; profils complets dans reports/profil_*.prof (snakeviz, pstats).
2. Latence de chaque étape d'une demande de score : validation, préparation, modèle, journal.
3. Latence de bout en bout de POST /predict, sur un vrai serveur uvicorn (HTTP, middlewares, journal
   SQLite), dans trois configurations : avant optimisation, préparation rapide seule, après.
   « Avant » rejoue exactement l'ancien code : pipeline complet, une connexion SQLite par écriture.
4. Non-régression (--donnees) sur les 61 503 clients du holdout du notebook, dont on connaît la cible :
   écart de probabilités entre les chemins, décisions changées, AUC, coût métier, et taux de refus /
   AUC par sexe et par tranche d'âge (biais). Et sur la production simulée (data/production_simulee.csv.gz,
   probabilités calculées par l'ancien chemin), si elle existe.

    python scripts/benchmark_inference.py                                      # latence seulement
    python scripts/benchmark_inference.py --donnees <dossier des CSV Home Credit>
"""
import argparse
import cProfile
import http.client
import json
import os
import pstats
import socket
import sqlite3
import sys
import tempfile
import threading
import time
from contextlib import closing, contextmanager
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))
sys.path.insert(0, str(RACINE / "scripts"))

# Environnement de mesure : journal temporaire, pas d'analyse périodique, clé d'API
CLE = "benchmark-" + "x" * 16
os.environ.update({"LOG_DB_PATH": str(Path(tempfile.mkdtemp()) / "predictions.db"), "MONITORING_INTERVAL_S": "0",
                   "API_KEY": CLE, "LOG_LEVEL": "WARNING"})
os.environ.pop("UI_PASSWORD", None)

import numpy as np  # noqa: E402
import uvicorn  # noqa: E402

import app.model as modele  # noqa: E402
from app.journal import INSERTION, Appel, Journal  # noqa: E402
from app.schemas import ClientFeatures  # noqa: E402

SORTIE = RACINE / "docs" / "optimisation" / "resultats.json"
RAPPORTS = RACINE / "reports"
CLIENTS = json.loads((RACINE / "models" / "input_example.json").read_text(encoding="utf-8"))["clients"]


def stats(durees_ms: list[float]) -> dict:
    d = np.asarray(durees_ms)
    return {"n": len(d), "p50_ms": round(float(np.percentile(d, 50)), 3), "p95_ms": round(float(np.percentile(d, 95)), 3),
            "p99_ms": round(float(np.percentile(d, 99)), 3), "moyenne_ms": round(float(d.mean()), 3)}


def chronometrer(f, n: int, echauffement: int = 5) -> dict:
    for _ in range(echauffement):
        f()
    durees = []
    for _ in range(n):
        debut = time.perf_counter()
        f()
        durees.append((time.perf_counter() - debut) * 1000)
    return stats(durees)


# ---------- Configurations « avant » / « après » ----------

def enregistrer_avant(self, appel: Appel) -> None:
    """Ancienne écriture dans le journal : une connexion par écriture."""
    with closing(sqlite3.connect(self.chemin, timeout=10)) as cnx, cnx:
        cnx.execute(INSERTION, appel.ligne())


ENREGISTRER_APRES = Journal.enregistrer
CHEMIN_RAPIDE = modele.load_preparation_rapide


@contextmanager
def configuration(rapide: bool, journal_persistant: bool):
    modele.load_preparation_rapide = CHEMIN_RAPIDE if rapide else (lambda: None)
    Journal.enregistrer = ENREGISTRER_APRES if journal_persistant else enregistrer_avant
    try:
        yield
    finally:
        modele.load_preparation_rapide, Journal.enregistrer = CHEMIN_RAPIDE, ENREGISTRER_APRES


CONFIGURATIONS = {
    "avant": {"rapide": False, "journal_persistant": False,
              "libelle": "Avant : pipeline complet, une connexion SQLite par écriture"},
    "preparation_rapide": {"rapide": True, "journal_persistant": False,
                           "libelle": "Préparation rapide seule"},
    "apres": {"rapide": True, "journal_persistant": True,
              "libelle": "Après : préparation rapide et connexion SQLite persistante"},
}


# ---------- 1. cProfile ----------

def bibliotheque(fichier: str) -> str:
    chemin = fichier.replace("\\", "/")
    if "site-packages/" in chemin:
        return chemin.split("site-packages/")[1].split("/")[0]
    if "/app/" in chemin:
        return "app (notre code)"
    return "python (bibliothèque standard, fonctions natives)"


def profiler(f, n: int, nom: str) -> dict:
    f()
    profil = cProfile.Profile()
    profil.enable()
    for _ in range(n):
        f()
    profil.disable()
    RAPPORTS.mkdir(exist_ok=True)
    profil.dump_stats(RAPPORTS / f"profil_{nom}.prof")
    st = pstats.Stats(profil)
    par_bibliotheque: dict[str, float] = {}
    for (fichier, _, _), (_, _, tottime, _, _) in st.stats.items():
        cle = bibliotheque(fichier)
        par_bibliotheque[cle] = par_bibliotheque.get(cle, 0) + tottime
    top = sorted(st.stats.items(), key=lambda kv: kv[1][2], reverse=True)[:8]
    return {
        "appels_de_fonctions_par_prediction": round(st.total_calls / n),
        "temps_par_prediction_ms_sous_profilage": round(st.total_tt / n * 1000, 3),
        "temps_par_bibliotheque_pct": {k: round(100 * v / st.total_tt, 1)
                                       for k, v in sorted(par_bibliotheque.items(), key=lambda kv: -kv[1])},
        "fonctions_les_plus_couteuses": [
            {"fonction": f"{bibliotheque(fichier).split(' ')[0]}:{Path(fichier).name}:{ligne}({fonction})",
             "appels_par_prediction": round(ncalls / n, 1), "temps_propre_ms": round(tottime / n * 1000, 3)}
            for (fichier, ligne, fonction), (_, ncalls, tottime, _, _) in top],
    }


# ---------- 2 et 3. Latences ----------

def latence_par_etape(client: dict) -> dict:
    pipeline, rapide = modele.load_model(), modele.load_preparation_rapide()
    corps = json.dumps(client)
    df = modele.build_frame([client])
    X_df = pipeline[:-1].transform(df)
    X = rapide.matrice([client])
    objet = ClientFeatures.model_validate_json(corps)
    entrees = objet.model_dump(by_alias=True)
    appel = Appel(source="api", endpoint="/predict", status="ok", latency_ms=1.0, inputs=client, probability=0.3,
                  decision="accordé", threshold=0.5, model_version="1")
    journal = Journal(Path(tempfile.mkdtemp()) / "etapes.db")
    with configuration(rapide=False, journal_persistant=True):
        score_avant = chronometrer(lambda: modele.score(entrees), 200)
    return {
        "validation_pydantic": chronometrer(lambda: ClientFeatures.model_validate_json(corps), 1000),
        "model_dump": chronometrer(lambda: (objet.model_dump(by_alias=True),
                                            objet.model_dump(by_alias=True, exclude_none=True)), 1000),
        "avant": {
            "build_frame (DataFrame pandas)": chronometrer(lambda: modele.build_frame([client]), 200),
            "ColumnTransformer.transform": chronometrer(lambda: pipeline[:-1].transform(df), 300),
            "LGBMClassifier.predict_proba (tous les cœurs)": chronometrer(lambda: pipeline[-1].predict_proba(X_df), 300),
            "score() complet": score_avant,
            "écriture dans le journal": chronometrer(lambda: enregistrer_avant(journal, appel), 300),
        },
        "apres": {
            "matrice numpy": chronometrer(lambda: rapide.matrice([client]), 2000),
            "Booster.predict (1 thread)": chronometrer(lambda: rapide.booster.predict(X, num_threads=1), 2000),
            "score() complet": chronometrer(lambda: modele.score(entrees), 2000),
            "écriture dans le journal": chronometrer(lambda: ENREGISTRER_APRES(journal, appel), 2000),
        },
    }


def port_libre() -> int:
    with closing(socket.socket()) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def latence_de_bout_en_bout(client: dict, n_avant: int, n_apres: int) -> dict:
    from app.main import app
    port = port_libre()
    serveur = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", access_log=False))
    fil = threading.Thread(target=serveur.run, daemon=True)
    fil.start()
    while not serveur.started:
        time.sleep(0.05)
    corps = json.dumps(client).encode()
    en_tetes = {"Content-Type": "application/json", "X-API-Key": CLE}
    cnx = http.client.HTTPConnection("127.0.0.1", port)   # connexion HTTP gardée ouverte (keep-alive)

    def appel():
        cnx.request("POST", "/predict", body=corps, headers=en_tetes)
        reponse = cnx.getresponse()
        reponse.read()
        assert reponse.status == 200, reponse.status

    resultats = {}
    try:
        for nom, conf in CONFIGURATIONS.items():
            with configuration(conf["rapide"], conf["journal_persistant"]):
                mesure = chronometrer(appel, n_avant if nom == "avant" else n_apres, echauffement=20)
                resultats[nom] = {"configuration": conf["libelle"], **mesure,
                                  "requetes_par_seconde": round(1000 / mesure["moyenne_ms"], 1)}
    finally:
        cnx.close()
        serveur.should_exit = True
        fil.join(timeout=10)
    return resultats


# ---------- 4. Non-régression ----------

def metriques(y, probas, seuil, cout_fn, cout_fp) -> dict:
    from sklearn.metrics import roc_auc_score
    refus = probas >= seuil
    fn, fp = int(np.sum(~refus & (y == 1))), int(np.sum(refus & (y == 0)))
    return {"clients": int(len(y)), "auc": round(float(roc_auc_score(y, probas)), 6),
            "taux_de_refus": round(float(refus.mean()), 6), "faux_negatifs": fn, "faux_positifs": fp,
            "cout_metier_par_client": round((cout_fn * fn + cout_fp * fp) / len(y), 6),
            "rappel_defauts": round(float(refus[y == 1].mean()), 6)}


def non_regression(dossier: Path) -> dict:
    import pandas as pd
    from build_reference_profile import preparer
    meta = modele.load_metadata()
    seuil = modele.get_threshold()
    print("Préparation du holdout du notebook (agrégation des tables, quelques minutes)...")
    _, X, _, y = preparer(dossier, meta.feature_names)
    y = y.to_numpy()
    clients = X.to_dict("records")

    print(f"Prédictions sur {len(clients)} clients : pipeline sur le DataFrame (notebook), ancien chemin de l'API, "
          "nouveau chemin (en lot, puis client par client comme dans l'API)...")
    p_notebook = modele.load_model().predict_proba(X)[:, 1]
    p_avant = modele.predict_proba_pipeline(clients)
    p_lot = modele.predict_proba(clients)
    debut = time.perf_counter()
    p_unitaire = np.array([modele.predict_proba([c])[0] for c in clients])
    duree_unitaire = time.perf_counter() - debut

    def comparaison(a, b):
        return {"ecart_max": float(np.max(np.abs(a - b))), "probabilites_differentes": int(np.sum(a != b)),
                "decisions_differentes": int(np.sum((a >= seuil) != (b >= seuil)))}

    age = -X["DAYS_BIRTH"].to_numpy() / 365.25
    groupes = {
        "sexe": {str(m): (X["CODE_GENDER"] == m).to_numpy() for m in ("F", "M")},
        "age": {"moins de 30 ans": age < 30, "30-44 ans": (age >= 30) & (age < 45),
                "45-59 ans": (age >= 45) & (age < 60), "60 ans et plus": age >= 60},
    }
    par_groupe = {
        critere: {nom: {"avant": metriques(y[masque], p_avant[masque], seuil, meta.cost_fn, meta.cost_fp),
                        "apres": metriques(y[masque], p_unitaire[masque], seuil, meta.cost_fn, meta.cost_fp)}
                  for nom, masque in masques.items()}
        for critere, masques in groupes.items()}
    resultat = {
        "holdout": {
            "clients": len(clients), "seuil": seuil,
            "nouveau_unitaire_contre_ancien": comparaison(p_unitaire, p_avant),
            "nouveau_en_lot_contre_ancien": comparaison(p_lot, p_avant),
            "nouveau_contre_pipeline_du_notebook": comparaison(p_unitaire, p_notebook),
            "avant": metriques(y, p_avant, seuil, meta.cost_fn, meta.cost_fp),
            "apres": metriques(y, p_unitaire, seuil, meta.cost_fn, meta.cost_fp),
            "par_groupe": par_groupe,
            "duree_client_par_client_s": round(duree_unitaire, 1),
        }
    }
    production = RACINE / "data" / "production_simulee.csv.gz"
    if production.exists():
        print("Production simulée (application_test)...")
        df = pd.read_csv(production, float_precision="round_trip", low_memory=False)
        stockees = df.pop("probability").to_numpy()
        clients_prod = df[meta.feature_names].to_dict("records")
        nouvelles = np.array([modele.predict_proba([c])[0] for c in clients_prod])
        resultat["production_simulee"] = {"clients": len(clients_prod), **comparaison(nouvelles, stockees)}
    return resultat


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--donnees", type=Path, help="dossier des CSV Home Credit : vérification de non-régression")
    parser.add_argument("--requetes", type=int, default=2000, help="requêtes mesurées par configuration (défaut : 2000)")
    args = parser.parse_args()

    client = CLIENTS[0]
    if modele.load_preparation_rapide() is None:
        sys.exit("Préparation rapide indisponible pour ce modèle : rien à comparer")
    resultats = {"machine": {"cpu": os.cpu_count(), "python": sys.version.split()[0],
                             "versions": modele.load_metadata().versions}}

    print("1. Profil cProfile de score()...")
    entrees = ClientFeatures.model_validate(client).model_dump(by_alias=True)
    with configuration(rapide=False, journal_persistant=True):
        resultats["profil_avant"] = profiler(lambda: modele.score(entrees), 100, "avant")
    resultats["profil_apres"] = profiler(lambda: modele.score(entrees), 2000, "apres")

    print("2. Latence par étape...")
    resultats["etapes"] = latence_par_etape(entrees)

    print("3. Latence de bout en bout de POST /predict (serveur uvicorn)...")
    resultats["predict"] = latence_de_bout_en_bout(client, n_avant=max(200, args.requetes // 10), n_apres=args.requetes)

    if args.donnees:
        print("4. Non-régression...")
        resultats["non_regression"] = non_regression(args.donnees)

    SORTIE.parent.mkdir(parents=True, exist_ok=True)
    if SORTIE.exists() and not args.donnees:   # garde la non-régression d'une exécution précédente
        precedent = json.loads(SORTIE.read_text(encoding="utf-8"))
        if "non_regression" in precedent:
            resultats["non_regression"] = precedent["non_regression"]
    SORTIE.write_text(json.dumps(resultats, indent=1, ensure_ascii=False), encoding="utf-8")

    print()
    for nom, r in resultats["predict"].items():
        print(f"POST /predict, {r['configuration']} : p50 {r['p50_ms']} ms, p95 {r['p95_ms']} ms, p99 {r['p99_ms']} ms")
    for nom in ("profil_avant", "profil_apres"):
        p = resultats[nom]
        print(f"{nom} : {p['appels_de_fonctions_par_prediction']} appels de fonctions par prédiction ; "
              f"{p['temps_par_bibliotheque_pct']}")
    if "non_regression" in resultats:
        h = resultats["non_regression"]["holdout"]
        print(f"Holdout : {h['nouveau_unitaire_contre_ancien']} ; AUC {h['avant']['auc']} -> {h['apres']['auc']}")
    print(f"Résultats -> {SORTIE.relative_to(RACINE)} ; profils cProfile -> reports/profil_*.prof")


if __name__ == "__main__":
    main()
