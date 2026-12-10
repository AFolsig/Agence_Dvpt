import pandas as pd


TARGET = "Engagements (K EUR)"

COLUMN_MAPPING = {
    "Engagements_(K_EUR)": TARGET,
    "Nature_de_l'activite": "Nature de l'activité",
    "Pays_beneficiaire": "Pays bénéficiaire",
    "Type_de_financement": "Type de financement",
    "Canal_de_transfert": "Canal de transfert",
    "Nature de l'activite": "Nature de l'activité",
    "Pays beneficiaire": "Pays bénéficiaire",
}

CATEGORICAL_FEATURES = [
    "Agence",
    "Nature de l'activité",
    "Pays bénéficiaire",
    "Secteur",
    "Type de financement",
    "Canal de transfert",
    "Genre",
]

NUMERIC_FEATURES = [
    "nb_ODD",
]

FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def harmonize_columns(df):
    """Harmonise les noms de colonnes."""
    return df.rename(columns=COLUMN_MAPPING).copy()


def prepare_features(df):
    """Prépare les variables explicatives du modèle."""

    df = harmonize_columns(df)

    missing_columns = [
        col for col in FEATURES
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Colonnes manquantes : {missing_columns}"
        )

    for col in CATEGORICAL_FEATURES:
        df[col] = (
            df[col]
            .astype("object")
            .fillna("Non renseigné")
            .astype(str)
        )

    for col in NUMERIC_FEATURES:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    return df[FEATURES].copy()
