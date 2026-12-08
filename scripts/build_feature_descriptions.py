"""Génère models/feature_descriptions.json : une description pour chacune des variables du modèle.

Les descriptions viennent du fichier officiel du jeu de données (HomeCredit_columns_description.csv),
complétées pour les variables construites par le notebook :
- agrégats des tables secondaires : <PREFIXE>_<COLONNE>_<MEAN|MIN|MAX> ;
- proportions de modalités : <PREFIXE>_<COLONNE>_<MODALITE>_MEAN ;
- nombre de lignes : <PREFIXE>_COUNT ;
- variables du feature engineering (ratios, indicateurs...) : décrites à la main ci-dessous.

    python scripts/build_feature_descriptions.py <chemin>/HomeCredit_columns_description.csv
"""
import argparse
import csv
import json
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
METADATA = RACINE / "models" / "model_metadata.json"
SORTIE = RACINE / "models" / "feature_descriptions.json"

TABLES = {
    "BUREAU": ("bureau.csv", "crédits du client auprès d'autres organismes (Credit Bureau)"),
    "PREV": ("previous_application.csv", "demandes de crédit précédentes chez Prêt à dépenser"),
    "POS": ("POS_CASH_balance.csv", "relevés mensuels des crédits POS / cash précédents"),
    "CC": ("credit_card_balance.csv", "relevés mensuels des cartes de crédit précédentes"),
    "INST": ("installments_payments.csv", "échéances de remboursement des crédits précédents"),
}
STATS = {"MEAN": "Moyenne", "MIN": "Minimum", "MAX": "Maximum"}

# Variables construites dans le notebook (fonction fe_post_agregation)
CONSTRUITES = {
    "DAYS_EMPLOYED_ANOM": "Indicateur : ancienneté codée 365243 dans les données (client sans emploi, souvent retraité).",
    "CREDIT_INCOME_RATIO": "Montant du crédit / revenu annuel.",
    "ANNUITY_INCOME_RATIO": "Annuité / revenu annuel (taux d'effort).",
    "CREDIT_TERM": "Annuité / montant du crédit (environ 1 / durée du crédit en années).",
    "GOODS_CREDIT_RATIO": "Prix du bien / montant du crédit (< 1 : le client emprunte plus que le prix du bien).",
    "INCOME_PER_PERSON": "Revenu annuel / nombre de membres du foyer.",
    "EMPLOYED_AGE_RATIO": "Ancienneté dans l'emploi / âge (part de la vie passée dans l'emploi actuel).",
    "EXT_SOURCE_MEAN": "Moyenne des scores externes EXT_SOURCE_1, 2 et 3 connus.",
    "EXT_SOURCE_MIN": "Minimum des scores externes connus.",
    "EXT_SOURCE_MAX": "Maximum des scores externes connus.",
    "EXT_SOURCE_NB_NAN": "Nombre de scores externes inconnus (0 à 3).",
    "NB_DOCUMENTS": "Nombre de documents fournis (somme des FLAG_DOCUMENT_*).",
    "BUREAU_DEBT_TOTAL": "Dette totale estimée auprès d'autres organismes (dette moyenne x nombre de crédits).",
    "BUREAU_DEBT_INCOME_RATIO": "Dette totale auprès d'autres organismes / revenu annuel (endettement externe).",
    "BUREAU_DEBT_CREDIT_RATIO": "Part restant due des crédits auprès d'autres organismes (dette moyenne / montant moyen).",
    "BUREAU_NB_ACTIFS": "Nombre de crédits en cours auprès d'autres organismes.",
    "BUREAU_OVERDUE_FLAG": "Indicateur : au moins un montant en retard sur un crédit auprès d'un autre organisme.",
    "BUREAU_BB_PART_RETARD": "Part des mois en retard (statuts 1 à 5) dans l'historique des crédits Credit Bureau.",
    "PREV_NB_REFUS": "Nombre de demandes précédentes refusées.",
    "PREV_APP_CREDIT_RATIO": "Montant demandé / montant accordé, en moyenne sur les demandes précédentes.",
    "CREDIT_VS_PREV_RATIO": "Montant du crédit demandé / montant moyen des crédits précédents.",
    "INST_RETARD_MOYEN_JOURS": "Retard moyen de paiement des échéances, en jours (> 0 : paie en retard).",
    "INST_IMPAYE_MOYEN": "Écart moyen entre montant dû et montant payé par échéance (> 0 : paie moins que dû).",
    "INST_PAYMENT_RATIO": "Montant payé / montant dû, en moyenne sur les échéances.",
    "POS_DPD_FLAG": "Indicateur : au moins un jour de retard sur un crédit POS / cash précédent.",
    "CC_UTILISATION_MEAN": "Solde / plafond moyen des cartes de crédit (taux d'utilisation).",
    "CC_DPD_FLAG": "Indicateur : au moins un jour de retard sur une carte de crédit.",
}


def lire_descriptions(chemin: Path) -> dict[str, dict[str, str]]:
    """{fichier de la table: {colonne en majuscules: description}}."""
    par_table: dict[str, dict[str, str]] = {}
    with open(chemin, encoding="latin-1", newline="") as f:
        for ligne in csv.DictReader(f):
            table = ligne["Table"].strip()
            table = "application.csv" if table.startswith("application") else table
            par_table.setdefault(table, {})[ligne["Row"].strip().upper()] = ligne["Description"].strip()
    return par_table


def decrire_agregat(reste: str, colonnes: dict[str, str]) -> tuple[str, str] | None:
    """Décode <COLONNE>_<STAT> ou <COLONNE>_<MODALITE>_MEAN : (texte, description d'origine)."""
    for colonne in sorted(colonnes, key=len, reverse=True):   # préfixe le plus long d'abord
        if reste.startswith(colonne + "_"):
            suite = reste[len(colonne) + 1:]
            if suite in STATS:
                return f"{STATS[suite]} de {colonne}", colonnes[colonne]
            if suite.endswith("_MEAN"):
                modalite = suite[: -len("_MEAN")]
                return f"Part des lignes où {colonne} = {modalite}", colonnes[colonne]
    return None


def decrire(nom: str, par_table: dict[str, dict[str, str]]) -> str | None:
    if nom in CONSTRUITES:
        return CONSTRUITES[nom]
    application = par_table["application.csv"]
    if nom in application:
        return application[nom]

    for prefixe, (fichier, libelle) in TABLES.items():
        if not nom.startswith(prefixe + "_"):
            continue
        reste = nom[len(prefixe) + 1:]
        if reste == "COUNT":
            return f"Nombre de lignes dans les {libelle}."

        # Historique mensuel des crédits Credit Bureau : agrégé par crédit, puis par client
        if prefixe == "BUREAU" and reste.startswith("BB_"):
            interne, _, externe = reste[3:].rpartition("_")
            if externe in STATS:
                if interne.startswith("COUNT_") or interne == "COUNT":
                    return (f"{STATS[externe]}, sur les {libelle}, du nombre de mois d'historique mensuel.")
                decode = decrire_agregat(interne, par_table["bureau_balance.csv"])
                if decode:
                    texte, origine = decode
                    return (f"{STATS[externe]}, sur les {libelle}, de : {texte.lower()} sur l'historique "
                            f"mensuel ({origine})")

        decode = decrire_agregat(reste, par_table[fichier])
        if decode:
            texte, origine = decode
            return f"{texte}, sur les {libelle} ({origine})"
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("descriptions_csv", type=Path, help="HomeCredit_columns_description.csv")
    args = parser.parse_args()

    par_table = lire_descriptions(args.descriptions_csv)
    variables = [f["name"] for f in json.loads(METADATA.read_text(encoding="utf-8"))["features"]]
    descriptions = {v: d for v in variables if (d := decrire(v, par_table))}
    manquantes = [v for v in variables if v not in descriptions]

    SORTIE.write_text(json.dumps(descriptions, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{len(descriptions)}/{len(variables)} variables décrites -> {SORTIE.relative_to(RACINE)}")
    if manquantes:
        print("Sans description :", manquantes)
        sys.exit(1)


if __name__ == "__main__":
    main()
