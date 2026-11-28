import os
import json
import hashlib

from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine
from sklearn.model_selection import GroupShuffleSplit

from models.data_split import build_groups


ROOT_DIR = Path(__file__).resolve().parents[1]

REFERENCE_DIR = ROOT_DIR / "data" / "reference"

TEST_PATH = REFERENCE_DIR / "test_reference.csv"
GROUPS_PATH = REFERENCE_DIR / "test_group_keys.csv"
METADATA_PATH = REFERENCE_DIR / "metadata.json"

TARGET = "Engagements_(K_EUR)"

TEST_SIZE = 0.2
RANDOM_STATE = 42


def load_source_data():
    load_dotenv(ROOT_DIR / ".env")

    database_url = os.getenv("DATABASE_URL")

    if not database_url:
        raise RuntimeError(
            "DATABASE_URL est absente du fichier .env"
        )

    engine = create_engine(database_url)

    query = """
    SELECT *
    FROM "apd_data"
    ORDER BY
        "Num_identification_SNPC",
        "Annee_de_declaration",
        "Code_agence",
        "Code_objet"
    """

    try:
        df = pd.read_sql(query, engine)
    finally:
        engine.dispose()

    if df.empty:
        raise ValueError("La table apd_data est vide")

    print("Observations chargées :", len(df))

    return df


def build_reference_split(df):
    df = df.copy().reset_index(drop=True)

    sort_cols = [
        "Num_identification_SNPC",
        "Annee_de_declaration",
        "Code_agence",
        "Code_objet"
    ]

    if df[sort_cols].isna().any().any():
        raise ValueError("Clés de tri manquantes")

    if df.duplicated(subset=sort_cols).any():
        raise ValueError("Clés de tri non uniques")

    groups = build_groups(df)

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE
    )

    train_idx, test_idx = next(
        splitter.split(df, groups=groups)
    )

    train_groups = set(groups.iloc[train_idx])
    test_groups = set(groups.iloc[test_idx])

    if train_groups.intersection(test_groups):
        raise RuntimeError(
            "Chevauchement entre les groupes train et test"
        )

    if len(train_idx) + len(test_idx) != len(df):
        raise RuntimeError("Perte d'observations")

    train_df = df.iloc[train_idx].copy()
    test_df = df.iloc[test_idx].copy()

    print("\n=== Séparation par groupes ===")
    print("Groupes totaux :", groups.nunique())
    print("Groupes train :", len(train_groups))
    print("Groupes test :", len(test_groups))
    print("Observations train :", len(train_df))
    print("Observations test :", len(test_df))
    print("Chevauchement :", 0)

    return train_df, test_df


def prepare_test_reference(test_df):
    test_df = test_df.copy()

    key_cols = [
        "Num_identification_SNPC",
        "Code_agence",
        "Numero_de_projet"
    ]

    group_keys = (
        test_df[key_cols]
        .drop_duplicates()
        .reset_index(drop=True)
    )

    test_df[TARGET] = pd.to_numeric(
        test_df[TARGET],
        errors="coerce"
    )

    reference_df = test_df.loc[
        test_df[TARGET] > 0
    ].copy().reset_index(drop=True)

    if reference_df.empty:
        raise ValueError(
            "Le référentiel de test est vide"
        )

    print("\n=== Préparation du référentiel ===")
    print("Observations test initiales :", len(test_df))
    print("Observations positives :", len(reference_df))
    print("Observations exclues :",
          len(test_df) - len(reference_df))
    print("Clés métier réservées :", len(group_keys))

    return reference_df, group_keys


def compute_sha256(path):
    sha256 = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(65536), b""
        ):
            sha256.update(chunk)

    return sha256.hexdigest()


def save_reference(reference_df, group_keys):
    REFERENCE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    for path in [
        TEST_PATH,
        GROUPS_PATH,
        METADATA_PATH
    ]:
        if path.exists():
            raise FileExistsError(
                f"Fichier déjà existant : {path}"
            )

    reference_df.to_csv(
        TEST_PATH,
        index=False,
        encoding="utf-8",
        mode="x"
    )

    group_keys.to_csv(
        GROUPS_PATH,
        index=False,
        encoding="utf-8",
        mode="x"
    )

    metadata = {
        "reference_version": "v1",
        "source_table": "apd_data",
        "target": TARGET,
        "target_filter": "positive_only",
        "split_strategy": "GroupShuffleSplit",
        "grouping_strategy": "SNPC_agency_project",
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "reference_rows": len(reference_df),
        "reference_columns": len(reference_df.columns),
        "reserved_keys": len(group_keys),
        "test_sha256": compute_sha256(TEST_PATH),
        "group_keys_sha256": compute_sha256(GROUPS_PATH)
    }

    with METADATA_PATH.open(
        "x", encoding="utf-8"
    ) as f:
        json.dump(
            metadata,
            f,
            indent=4,
            ensure_ascii=False
        )

    print("\n=== Référentiel sauvegardé ===")
    print("Test :", TEST_PATH)
    print("Clés :", GROUPS_PATH)
    print("Métadonnées :", METADATA_PATH)
    print("SHA-256 test :", metadata["test_sha256"])
    print("SHA-256 clés :", metadata["group_keys_sha256"])


def main():
    df = load_source_data()

    train_df, test_df = build_reference_split(df)

    reference_df, group_keys = prepare_test_reference(
        test_df
    )

    save_reference(reference_df, group_keys)


if __name__ == "__main__":
    main()
