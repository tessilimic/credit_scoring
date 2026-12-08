"""Passage entre le formulaire de l'interface web (unités lisibles) et les variables du modèle.

Le modèle attend 458 variables, dont beaucoup sont calculées (ratios, moyennes...). Le formulaire
ne demande que des données compréhensibles (âge en années, montants...) et les variables dérivées
sont recalculées avec les mêmes formules que le feature engineering du notebook
(fonction `fe_post_agregation`).
"""
import math

JOURS_PAR_AN = 365.25

# Champs du formulaire -> variable du modèle, pour les valeurs reprises telles quelles
CHAMPS_DIRECTS = {
    "revenu": "AMT_INCOME_TOTAL",
    "annuite": "AMT_ANNUITY",
    "prix_bien": "AMT_GOODS_PRICE",
    "ext_source_1": "EXT_SOURCE_1",
    "ext_source_2": "EXT_SOURCE_2",
    "ext_source_3": "EXT_SOURCE_3",
    "membres_foyer": "CNT_FAM_MEMBERS",
    "enfants": "CNT_CHILDREN",
    "age_vehicule": "OWN_CAR_AGE",
    "genre": "CODE_GENDER",
    "type_contrat": "NAME_CONTRACT_TYPE",
    "type_revenu": "NAME_INCOME_TYPE",
    "etudes": "NAME_EDUCATION_TYPE",
    "situation_familiale": "NAME_FAMILY_STATUS",
    "logement": "NAME_HOUSING_TYPE",
    "vehicule": "FLAG_OWN_CAR",
    "proprietaire": "FLAG_OWN_REALTY",
}
# Champs du formulaire en années -> variable du modèle en jours négatifs (comptés avant la demande)
CHAMPS_EN_ANNEES = {"age": "DAYS_BIRTH", "anciennete": "DAYS_EMPLOYED"}
CHAMPS_FORMULAIRE = ["credit", *CHAMPS_DIRECTS, *CHAMPS_EN_ANNEES]


def annees_vers_jours(annees: float) -> float:
    return -annees * JOURS_PAR_AN


def jours_vers_annees(jours: float) -> float:
    return -jours / JOURS_PAR_AN + 0.0  # + 0.0 : évite d'afficher -0


def _valeur(v):
    """None pour une saisie vide (ou NaN), sinon la valeur."""
    if v is None or v == "" or (isinstance(v, float) and math.isnan(v)):
        return None
    return v


def _diviser(a, b):
    """Division qui renvoie None (manquant) au lieu de planter ou de renvoyer l'infini."""
    if a is None or b is None or b == 0:
        return None
    return a / b


def _produit(a, b):
    return None if a is None or b is None else a * b


def formulaire_vers_features(saisie: dict, base: dict | None = None,
                             variables: set[str] | None = None) -> dict:
    """Construit les variables du modèle à partir du formulaire.

    - `saisie` : valeurs du formulaire (clés de CHAMPS_FORMULAIRE), vide = manquant ;
    - `base` : variables d'un client de départ (ex. client d'exemple), dont on garde tout ce que
      le formulaire ne couvre pas (historique bureau, demandes précédentes...) ;
    - `variables` : si fourni, ne garde que ces variables (celles du modèle).
    """
    s = {cle: _valeur(saisie.get(cle)) for cle in CHAMPS_FORMULAIRE}
    f = dict(base or {})

    for champ, variable in CHAMPS_DIRECTS.items():
        f[variable] = s[champ]

    # Durées : le jeu de données les compte en jours négatifs (avant la demande).
    # Ancienneté vide = sans emploi (dans le notebook, le code 365243 est remplacé par NaN)
    for champ, variable in CHAMPS_EN_ANNEES.items():
        f[variable] = annees_vers_jours(s[champ]) if s[champ] is not None else None

    revenu, credit, annuite = s["revenu"], s["credit"], s["annuite"]
    f["CREDIT_INCOME_RATIO"] = _diviser(credit, revenu)
    f["ANNUITY_INCOME_RATIO"] = _diviser(annuite, revenu)
    f["CREDIT_TERM"] = _diviser(annuite, credit)
    f["GOODS_CREDIT_RATIO"] = _diviser(s["prix_bien"], credit)
    f["INCOME_PER_PERSON"] = _diviser(revenu, s["membres_foyer"])
    f["EMPLOYED_AGE_RATIO"] = _diviser(f["DAYS_EMPLOYED"], f["DAYS_BIRTH"])

    scores = [s["ext_source_1"], s["ext_source_2"], s["ext_source_3"]]
    connus = [x for x in scores if x is not None]
    f["EXT_SOURCE_MEAN"] = sum(connus) / len(connus) if connus else None
    f["EXT_SOURCE_MIN"] = min(connus) if connus else None
    f["EXT_SOURCE_MAX"] = max(connus) if connus else None
    f["EXT_SOURCE_NB_NAN"] = 3 - len(connus)

    # Variables qui croisent la demande et l'historique du client de départ
    dette_bureau = _produit(f.get("BUREAU_AMT_CREDIT_SUM_DEBT_MEAN"), f.get("BUREAU_COUNT"))
    f["BUREAU_DEBT_INCOME_RATIO"] = _diviser(dette_bureau, revenu)
    # PREV_AMT_CREDIT_MEAN a été supprimée (redondante) : on la retrouve à partir du client de
    # départ, via son propre montant de crédit et son CREDIT_VS_PREV_RATIO
    prev_credit_moyen = f.get("PREV_AMT_CREDIT_MEAN")
    if prev_credit_moyen is None and base:
        credit_base = _diviser(_valeur(base.get("AMT_ANNUITY")), _valeur(base.get("CREDIT_TERM")))
        prev_credit_moyen = _diviser(credit_base, _valeur(base.get("CREDIT_VS_PREV_RATIO")))
    f["CREDIT_VS_PREV_RATIO"] = _diviser(credit, prev_credit_moyen)

    if variables is not None:
        f = {k: v for k, v in f.items() if k in variables}
    return f


def features_vers_formulaire(features: dict) -> dict:
    """Valeurs du formulaire correspondant aux variables d'un client (pour préremplir)."""
    v = {k: _valeur(x) for k, x in features.items()}
    saisie = {champ: v.get(variable) for champ, variable in CHAMPS_DIRECTS.items()}

    # Le montant du crédit n'est pas une variable du modèle : on le retrouve par annuité / CREDIT_TERM
    saisie["credit"] = _diviser(v.get("AMT_ANNUITY"), v.get("CREDIT_TERM"))
    for champ, variable in CHAMPS_EN_ANNEES.items():
        saisie[champ] = jours_vers_annees(v[variable]) if v.get(variable) is not None else None
    return saisie
