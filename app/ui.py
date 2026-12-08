"""Interface web (Gradio) : saisir un client et voir sa probabilité de défaut.

Servie par la même application que l'API (montée sur /ui dans app/main.py). Elle passe par
la même validation (schéma ClientFeatures) et la même fonction de score que l'endpoint
/predict : résultat identique, sans appel réseau.
"""
import json
import time
from dataclasses import dataclass

import gradio as gr
from pydantic import ValidationError

from app.features import (CHAMPS_DIRECTS, CHAMPS_EN_ANNEES, CHAMPS_FORMULAIRE, features_vers_formulaire,
                          formulaire_vers_features, jours_vers_annees)
from app.journal import Appel, journaliser
from app.model import MODELS_DIR, categories, load_metadata, score
from app.schemas import BORNES, CHAMPS_OBLIGATOIRES, SCORES_EXTERNES, ClientFeatures

NOUVEAU = "Nouveau client (sans historique de crédit)"
JOURNAL_ENDPOINT = "ui/evaluer"   # nom des demandes de l'interface dans le journal des prédictions


@dataclass(frozen=True)
class Regle:
    """Libellé et contraintes d'un champ du formulaire, en unités lisibles."""
    libelle: str
    obligatoire: bool = False
    minimum: float | None = None
    strictement_positif: bool = False
    maximum: float | None = None
    info: str | None = None


# Libellés (et aide) des champs. Les contraintes, elles, sont déduites des règles de l'API.
LIBELLES = {
    "ext_source_1": ("Score externe 1", None),
    "ext_source_2": ("Score externe 2", None),
    "ext_source_3": ("Score externe 3", None),
    "credit": ("Montant du crédit", None),
    "annuite": ("Annuité", None),
    "prix_bien": ("Prix du bien financé", None),
    "type_contrat": ("Type de contrat", None),
    "age": ("Âge (années)", None),
    "anciennete": ("Ancienneté dans l'emploi (années)", "Vide = sans emploi"),
    "revenu": ("Revenu annuel", None),
    "type_revenu": ("Type de revenu", None),
    "etudes": ("Niveau d'études", None),
    "genre": ("Genre", None),
    "situation_familiale": ("Situation familiale", None),
    "membres_foyer": ("Membres du foyer", None),
    "enfants": ("Enfants", None),
    "logement": ("Logement", None),
    "proprietaire": ("Propriétaire (Y/N)", None),
    "vehicule": ("Véhicule (Y/N)", None),
    "age_vehicule": ("Âge du véhicule (années)", "Vide = pas de véhicule"),
}


def regle(champ: str) -> Regle:
    """Contraintes d'un champ, déduites des règles de l'API (BORNES, CHAMPS_OBLIGATOIRES de
    app/schemas.py) : une seule source de vérité, convertie dans les unités du formulaire."""
    libelle, info = LIBELLES[champ]
    if champ == "credit":
        # Pas une variable du modèle, mais les ratios qui en dépendent (CREDIT_TERM...) doivent être > 0
        return Regle(libelle, minimum=0, strictement_positif=True, info=info)
    if champ in CHAMPS_EN_ANNEES:
        variable = CHAMPS_EN_ANNEES[champ]
        bornes = BORNES.get(variable, {})
        # Jours négatifs -> années positives : la borne haute en jours devient la borne basse en années
        return Regle(
            libelle, obligatoire=variable in CHAMPS_OBLIGATOIRES, info=info,
            minimum=jours_vers_annees(bornes["le"]) if "le" in bornes else None,
            maximum=jours_vers_annees(bornes["ge"]) if "ge" in bornes else None,
        )
    variable = CHAMPS_DIRECTS[champ]
    bornes = BORNES.get(variable, {})
    return Regle(
        libelle, obligatoire=variable in CHAMPS_OBLIGATOIRES, info=info,
        minimum=bornes.get("ge", bornes.get("gt")), strictement_positif="gt" in bornes,
        maximum=bornes.get("le"),
    )


REGLES = {champ: regle(champ) for champ in CHAMPS_FORMULAIRE}
CHAMPS_SCORES_EXTERNES = tuple(c for c, v in CHAMPS_DIRECTS.items() if v in SCORES_EXTERNES)

# Valeurs proposées pour un nouveau client (montants dans la devise du jeu de données)
VALEURS_NOUVEAU = {
    "ext_source_1": 0.5, "ext_source_2": 0.5, "ext_source_3": 0.5,
    "credit": 500_000, "annuite": 25_000, "prix_bien": 450_000, "type_contrat": "Cash loans",
    "age": 40, "anciennete": 5, "revenu": 150_000, "type_revenu": "Working",
    "etudes": "Secondary / secondary special", "genre": "F", "situation_familiale": "Married",
    "membres_foyer": 2, "enfants": 0, "logement": "House / apartment",
    "proprietaire": "Y", "vehicule": "N", "age_vehicule": None,
}
ARRONDIS = {"age": 2, "anciennete": 2, "credit": 2}  # affichage plus lisible du préremplissage


def profils() -> dict[str, dict]:
    """Profils de départ : nouveau client, ou clients d'exemple (avec leur historique de crédit)."""
    chemin = MODELS_DIR / "input_example.json"
    exemples = json.loads(chemin.read_text(encoding="utf-8"))["clients"] if chemin.exists() else []
    return {NOUVEAU: {}, **{f"Client exemple n°{i}": c for i, c in enumerate(exemples, 1)}}


def valeurs_formulaire(depart: str) -> list:
    """Valeurs du formulaire pour un profil de départ, dans l'ordre de CHAMPS_FORMULAIRE."""
    if depart == NOUVEAU:
        saisie = VALEURS_NOUVEAU
    else:
        saisie = features_vers_formulaire(profils()[depart])
        saisie = {k: round(v, ARRONDIS[k]) if k in ARRONDIS and v is not None else v
                  for k, v in saisie.items()}
    return [saisie.get(champ) for champ in CHAMPS_FORMULAIRE]


def verifier_formulaire(saisie: dict) -> list[str]:
    """Erreurs de saisie, formulées avec les libellés du formulaire (liste vide si tout est correct)."""
    erreurs = []
    for champ, regle in REGLES.items():
        valeur = saisie.get(champ)
        if valeur is None or valeur == "":
            if regle.obligatoire:
                erreurs.append(f"« {regle.libelle} » est obligatoire.")
            continue
        if isinstance(valeur, str):
            continue
        if regle.strictement_positif and valeur <= 0:
            erreurs.append(f"« {regle.libelle} » doit être strictement positif (saisi : {valeur:g}).")
        elif regle.minimum is not None and valeur < regle.minimum:
            erreurs.append(f"« {regle.libelle} » doit être au moins {regle.minimum:g} (saisi : {valeur:g}).")
        if regle.maximum is not None and valeur > regle.maximum:
            erreurs.append(f"« {regle.libelle} » doit être au plus {regle.maximum:g} (saisi : {valeur:g}).")
    if all(saisie.get(c) is None for c in CHAMPS_SCORES_EXTERNES):
        erreurs.append("Au moins un score externe est obligatoire.")
    return erreurs


def carte_resultat(resultat: dict) -> str:
    p, seuil, decision = resultat["probability"], resultat["threshold"], resultat["decision"]
    couleur = "#1b7f3b" if decision == "accordé" else "#b3261e"
    return f"""
<div style="padding:1rem 1.2rem;border-radius:12px;border:2px solid {couleur}">
  <div style="font-size:1.6rem;font-weight:700;color:{couleur}">Crédit {decision}</div>
  <div style="margin-top:.4rem;font-size:1.05rem">
    Probabilité de défaut : <b>{p:.1%}</b> &nbsp;·&nbsp; seuil de refus : {seuil:.0%}
  </div>
  <div style="position:relative;height:14px;margin:1rem 0 .3rem;border-radius:7px;
              background:linear-gradient(90deg,#1b7f3b,#f2b705 {seuil * 100:.0f}%,#b3261e)">
    <div title="Seuil" style="position:absolute;left:{seuil * 100:.1f}%;top:-5px;height:24px;
                border-left:2px dashed #222"></div>
    <div title="Client" style="position:absolute;left:calc({p * 100:.1f}% - 7px);top:-4px;width:14px;
                height:22px;background:#fff;border:2px solid #222;border-radius:4px"></div>
  </div>
  <div style="display:flex;justify-content:space-between;font-size:.8rem;opacity:.7">
    <span>0 %</span><span>100 %</span>
  </div>
</div>"""


def evaluer(depart: str, *valeurs) -> tuple[str, dict, dict]:
    """Callback du bouton : saisie -> variables du modèle -> validation -> score, comme /predict.

    Une saisie invalide affiche un message d'erreur (gr.Error) au lieu d'un score.
    """
    debut = time.perf_counter()
    saisie = dict(zip(CHAMPS_FORMULAIRE, valeurs))
    # Journal : comme pour /predict, chaque demande est enregistrée, réussie ou non
    appel = {"status": "error", "inputs": saisie, "error": None}
    try:
        if erreurs := verifier_formulaire(saisie):
            appel.update(status="invalid", error="; ".join(erreurs))
            raise gr.Error("\n".join(erreurs), title="Saisie invalide")

        variables = set(load_metadata().feature_names)
        features = formulaire_vers_features(saisie, base=profils()[depart], variables=variables)
        appel["inputs"] = features
        try:
            # Mêmes règles que l'API (dernier filet de sécurité, ex. variable dérivée incohérente)
            client = ClientFeatures.model_validate(features)
        except ValidationError as e:
            details = "\n".join(f"{'.'.join(map(str, err['loc'])) or 'client'} : {err['msg']}" for err in e.errors())
            appel.update(status="invalid", error=details.replace("\n", "; "))
            raise gr.Error(details, title="Client refusé par l'API") from e

        appel["inputs"] = client.model_dump(by_alias=True, exclude_none=True)
        resultat = score(client.model_dump(by_alias=True))
        appel.update(status="ok", **resultat)
    except Exception as e:
        if appel["status"] == "error":
            appel["error"] = f"{type(e).__name__}: {e}"
        raise
    finally:
        journaliser(Appel(source="ui", endpoint=JOURNAL_ENDPOINT, latency_ms=(time.perf_counter() - debut) * 1000,
                          model_version=str(load_metadata().model_version), **appel))

    # Variables du modèle couvertes par le formulaire (saisies ou recalculées)
    couvertes = set(formulaire_vers_features({}, variables=variables))
    calculees = {k: features[k] for k in sorted(couvertes)}
    return carte_resultat(resultat), resultat, calculees


def construire_interface() -> gr.Blocks:
    initiales = dict(zip(CHAMPS_FORMULAIRE, valeurs_formulaire(NOUVEAU)))

    def libelle(champ):
        regle = REGLES[champ]
        return f"{regle.libelle} *" if regle.obligatoire else regle.libelle

    def nombre(champ, **kwargs):
        regle = REGLES[champ]
        return gr.Number(value=initiales[champ], label=libelle(champ), info=regle.info,
                         minimum=regle.minimum, maximum=regle.maximum, **kwargs)

    def liste(champ, variable):
        return gr.Dropdown(choices=categories(variable), value=initiales[champ], label=libelle(champ))

    with gr.Blocks(title="Credit Scoring", analytics_enabled=False) as interface:
        gr.Markdown(
            "# Credit Scoring\n"
            "Saisissez les informations d'un client pour obtenir sa **probabilité de défaut** et la "
            "**décision d'octroi** du crédit (modèle LightGBM). Partir d'un client d'exemple reprend "
            "aussi son historique de crédit (autres organismes, demandes précédentes), qui ne se saisit pas ici.\n\n"
            "Les champs marqués * sont obligatoires, ainsi qu'au moins un score externe."
        )
        with gr.Row():
            with gr.Column(scale=3):
                depart = gr.Dropdown(choices=list(profils()), value=NOUVEAU, label="Profil de départ")

                with gr.Group():
                    gr.Markdown("### Scores externes\nNotes d'organismes externes, entre 0 et 1 (vide = inconnu)")
                    with gr.Row():
                        ext1 = nombre("ext_source_1", step=0.01)
                        ext2 = nombre("ext_source_2", step=0.01)
                        ext3 = nombre("ext_source_3", step=0.01)

                with gr.Group():
                    gr.Markdown("### Crédit demandé")
                    with gr.Row():
                        credit = nombre("credit")
                        annuite = nombre("annuite")
                        prix_bien = nombre("prix_bien")
                    type_contrat = liste("type_contrat", "NAME_CONTRACT_TYPE")

                with gr.Group():
                    gr.Markdown("### Client")
                    with gr.Row():
                        age = nombre("age")
                        anciennete = nombre("anciennete")
                        revenu = nombre("revenu")
                    with gr.Row():
                        type_revenu = liste("type_revenu", "NAME_INCOME_TYPE")
                        etudes = liste("etudes", "NAME_EDUCATION_TYPE")
                        genre = liste("genre", "CODE_GENDER")
                    with gr.Row():
                        situation = liste("situation_familiale", "NAME_FAMILY_STATUS")
                        membres = nombre("membres_foyer", precision=0)
                        enfants = nombre("enfants", precision=0)
                    with gr.Row():
                        logement = liste("logement", "NAME_HOUSING_TYPE")
                        proprietaire = liste("proprietaire", "FLAG_OWN_REALTY")
                        vehicule = liste("vehicule", "FLAG_OWN_CAR")
                        age_vehicule = nombre("age_vehicule")

                bouton = gr.Button("Évaluer le client", variant="primary")

            with gr.Column(scale=2):
                carte = gr.HTML("<i>Remplissez le formulaire puis cliquez sur « Évaluer le client ».</i>")
                with gr.Accordion("Réponse de l'API (/predict)", open=False):
                    reponse = gr.JSON()
                with gr.Accordion("Variables envoyées au modèle (saisies et calculées)", open=False):
                    variables_calculees = gr.JSON()

        par_champ = {
            "credit": credit, "revenu": revenu, "annuite": annuite, "prix_bien": prix_bien,
            "ext_source_1": ext1, "ext_source_2": ext2, "ext_source_3": ext3,
            "membres_foyer": membres, "enfants": enfants, "age_vehicule": age_vehicule,
            "genre": genre, "type_contrat": type_contrat, "type_revenu": type_revenu, "etudes": etudes,
            "situation_familiale": situation, "logement": logement, "vehicule": vehicule,
            "proprietaire": proprietaire, "age": age, "anciennete": anciennete,
        }
        champs = [par_champ[c] for c in CHAMPS_FORMULAIRE]

        depart.change(valeurs_formulaire, inputs=depart, outputs=champs)
        bouton.click(evaluer, inputs=[depart, *champs], outputs=[carte, reponse, variables_calculees])

    return interface
