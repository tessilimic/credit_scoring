"""Interface web (Gradio) : saisir un client et voir sa probabilité de défaut.

Servie par la même application que l'API (montée sur /ui dans app/main.py). Elle passe par
la même fonction de score que l'endpoint /predict : résultat identique, sans appel réseau.
"""
import json

import gradio as gr

from app.features import CHAMPS_FORMULAIRE, features_vers_formulaire, formulaire_vers_features
from app.model import MODELS_DIR, categories, load_metadata, score

NOUVEAU = "Nouveau client (sans historique de crédit)"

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
    """Callback du bouton : variables du modèle -> score, comme un appel à /predict."""
    variables = {f["name"] for f in load_metadata()["features"]}
    saisie = dict(zip(CHAMPS_FORMULAIRE, valeurs))
    features = formulaire_vers_features(saisie, base=profils()[depart], variables=variables)
    resultat = score(features)
    # Variables du modèle couvertes par le formulaire (saisies ou recalculées)
    couvertes = set(formulaire_vers_features({}, variables=variables))
    calculees = {k: features[k] for k in sorted(couvertes)}
    return carte_resultat(resultat), resultat, calculees


def construire_interface() -> gr.Blocks:
    initiales = dict(zip(CHAMPS_FORMULAIRE, valeurs_formulaire(NOUVEAU)))

    def nombre(champ, label, info=None, **kwargs):
        return gr.Number(value=initiales[champ], label=label, info=info, **kwargs)

    def liste(champ, label, variable):
        return gr.Dropdown(choices=categories(variable), value=initiales[champ], label=label)

    with gr.Blocks(title="Credit Scoring", analytics_enabled=False) as interface:
        gr.Markdown(
            "# Credit Scoring\n"
            "Saisissez les informations d'un client pour obtenir sa **probabilité de défaut** et la "
            "**décision d'octroi** du crédit (modèle LightGBM). Partir d'un client d'exemple reprend "
            "aussi son historique de crédit (autres organismes, demandes précédentes), qui ne se saisit pas ici."
        )
        with gr.Row():
            with gr.Column(scale=3):
                depart = gr.Dropdown(choices=list(profils()), value=NOUVEAU, label="Profil de départ")

                with gr.Group():
                    gr.Markdown("### Scores externes\nNotes d'organismes externes, entre 0 et 1 (vide = inconnu)")
                    with gr.Row():
                        ext1 = nombre("ext_source_1", "Score externe 1", minimum=0, maximum=1, step=0.01)
                        ext2 = nombre("ext_source_2", "Score externe 2", minimum=0, maximum=1, step=0.01)
                        ext3 = nombre("ext_source_3", "Score externe 3", minimum=0, maximum=1, step=0.01)

                with gr.Group():
                    gr.Markdown("### Crédit demandé")
                    with gr.Row():
                        credit = nombre("credit", "Montant du crédit", minimum=0)
                        annuite = nombre("annuite", "Annuité", minimum=0)
                        prix_bien = nombre("prix_bien", "Prix du bien financé", minimum=0)
                    type_contrat = liste("type_contrat", "Type de contrat", "NAME_CONTRACT_TYPE")

                with gr.Group():
                    gr.Markdown("### Client")
                    with gr.Row():
                        age = nombre("age", "Âge (années)", minimum=18, maximum=100)
                        anciennete = nombre("anciennete", "Ancienneté dans l'emploi (années)",
                                            "Vide = sans emploi", minimum=0)
                        revenu = nombre("revenu", "Revenu annuel", minimum=0)
                    with gr.Row():
                        type_revenu = liste("type_revenu", "Type de revenu", "NAME_INCOME_TYPE")
                        etudes = liste("etudes", "Niveau d'études", "NAME_EDUCATION_TYPE")
                        genre = liste("genre", "Genre", "CODE_GENDER")
                    with gr.Row():
                        situation = liste("situation_familiale", "Situation familiale", "NAME_FAMILY_STATUS")
                        membres = nombre("membres_foyer", "Membres du foyer", minimum=1, precision=0)
                        enfants = nombre("enfants", "Enfants", minimum=0, precision=0)
                    with gr.Row():
                        logement = liste("logement", "Logement", "NAME_HOUSING_TYPE")
                        proprietaire = liste("proprietaire", "Propriétaire (Y/N)", "FLAG_OWN_REALTY")
                        vehicule = liste("vehicule", "Véhicule (Y/N)", "FLAG_OWN_CAR")
                        age_vehicule = nombre("age_vehicule", "Âge du véhicule (années)",
                                              "Vide = pas de véhicule", minimum=0)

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
