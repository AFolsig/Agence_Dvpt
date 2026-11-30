import json
import hashlib

from pathlib import Path

import pandas as pd
from models.data_split import exclude_reserved_groups


ROOT_DIR = Path(__file__).resolve().parents[1]

REFERENCE_DIR = ROOT_DIR / "data" / "reference"

TEST_PATH = REFERENCE_DIR / "test_reference.csv"

GROUPS_PATH = REFERENCE_DIR / "test_group_keys.csv"

METADATA_PATH = REFERENCE_DIR / "metadata.json"

EXPECTED_REFERENCE_VERSION = "v1"

TARGET = "Engagements_(K_EUR)"

KEY_COLS = [
    "Num_identification_SNPC",
    "Code_agence",
    "Numero_de_projet"
]


def compute_sha256(path):
    sha256 = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(65536), b""
        ):
            sha256.update(chunk)

    return sha256.hexdigest()


def verify_sha256(path, expected_hash):
    actual_hash = compute_sha256(path)

    if actual_hash != expected_hash:
        raise RuntimeError(
            f"Empreinte SHA256 invalide : {path.name}"
        )

    return actual_hash


def load_metadata():
    for path in (
        TEST_PATH,
        GROUPS_PATH,
        METADATA_PATH
    ):
        if not path.is_file():
            raise FileNotFoundError(
                f"Fichier manquant : {path}"
            )

    with METADATA_PATH.open(
        "r", encoding="utf-8"
    ) as f:
        metadata = json.load(f)

    expected_values = {
        "reference_version": EXPECTED_REFERENCE_VERSION,
        "source_table": "apd_data",
        "target": TARGET,
        "target_filter": "positive_only",
        "split_strategy": "GroupShuffleSplit",
        "grouping_strategy": "SNPC_agency_project",
        "test_size": 0.2,
        "random_state": 42
    }

    for key, expected in expected_values.items():
        if metadata.get(key) != expected:
            raise RuntimeError(
                f"Métadonnée invalide : {key}"
            )

    verify_sha256(
        TEST_PATH,
        metadata["test_sha256"]
    )

    verify_sha256(
        GROUPS_PATH,
        metadata["group_keys_sha256"]
    )

    return metadata


def load_reference_data():
    metadata = load_metadata()

    key_dtypes = {
        col: "string" for col in KEY_COLS
    }

    reference_df = pd.read_csv(
        TEST_PATH,
        dtype=key_dtypes,
        low_memory=False
    )

    reserved_keys = pd.read_csv(
        GROUPS_PATH,
        dtype=key_dtypes
    )

    if reference_df.shape != (
        metadata["reference_rows"],
        metadata["reference_columns"]
    ):
        raise RuntimeError(
            "Dimensions du référentiel invalides"
        )

    if len(reserved_keys) != metadata["reserved_keys"]:
        raise RuntimeError(
            "Nombre de clés réservées invalide"
        )

    for col in KEY_COLS:
        if col not in reference_df.columns:
            raise RuntimeError(
                f"Clé absente du référentiel : {col}"
            )

        if col not in reserved_keys.columns:
            raise RuntimeError(
                f"Clé réservée absente : {col}"
            )

    if TARGET not in reference_df.columns:
        raise RuntimeError(
            "Variable cible absente"
        )

    reference_df[TARGET] = pd.to_numeric(
        reference_df[TARGET],
        errors="coerce"
    )

    if not reference_df[TARGET].gt(0).all() or (
        reference_df[TARGET].isin(
            [float("inf"), float("-inf")]
        ).any()
    ):
        raise RuntimeError(
            "Valeurs cibles invalides"
        )

    if reserved_keys.empty:
        raise RuntimeError(
            "Les clés réservées sont vides"
        )

    allowed, excluded = exclude_reserved_groups(
        reference_df,
        reserved_keys
    )

    if not allowed.empty or (
        len(excluded) != len(reference_df)
    ):
        raise RuntimeError(
            "Couverture du référentiel insuffisante"
        )

    print("Couverture intégrale du référentiel validée")

    print("Référentiel fixe validé :", EXPECTED_REFERENCE_VERSION)
    print("Dimensions test :", reference_df.shape)
    print("Clés réservées :", len(reserved_keys))

    return reference_df, reserved_keys, metadata
