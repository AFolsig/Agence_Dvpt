import hashlib

import pandas as pd
import pytest
import json

from models import reference_data as rd


def test_compute_sha256(tmp_path):
    path = tmp_path / "test.csv"
    content = b"test_reference"

    path.write_bytes(content)

    expected = hashlib.sha256(
        content
    ).hexdigest()

    assert rd.compute_sha256(path) == expected


def test_verify_sha256_valid(tmp_path):
    path = tmp_path / "test.csv"
    path.write_bytes(b"reference_data")

    expected = rd.compute_sha256(path)

    assert rd.verify_sha256(
        path, expected
    ) == expected


def test_verify_sha256_invalid(tmp_path):
    path = tmp_path / "test.csv"
    path.write_bytes(b"original_data")

    expected = rd.compute_sha256(path)

    path.write_bytes(b"modified_data")

    with pytest.raises(
        RuntimeError,
        match="Empreinte SHA256 invalide"
    ):
        rd.verify_sha256(path, expected)


@pytest.fixture
def reference_files(tmp_path, monkeypatch):
    test_path = tmp_path / "test_reference.csv"
    groups_path = tmp_path / "test_group_keys.csv"
    metadata_path = tmp_path / "metadata.json"

    test_path.write_text(
        "test_content\n",
        encoding="utf-8"
    )

    groups_path.write_text(
        "group_content\n",
        encoding="utf-8"
    )

    metadata = {
        "reference_version": "v1",
        "source_table": "apd_data",
        "target": rd.TARGET,
        "target_filter": "positive_only",
        "split_strategy": "GroupShuffleSplit",
        "grouping_strategy": "SNPC_agency_project",
        "test_size": 0.2,
        "random_state": 42,
        "reference_rows": 1,
        "reference_columns": 1,
        "reserved_keys": 1,
        "test_sha256": rd.compute_sha256(test_path),
        "group_keys_sha256": rd.compute_sha256(groups_path)
    }

    metadata_path.write_text(
        json.dumps(metadata),
        encoding="utf-8"
    )

    monkeypatch.setattr(rd, "TEST_PATH", test_path)
    monkeypatch.setattr(rd, "GROUPS_PATH", groups_path)
    monkeypatch.setattr(rd, "METADATA_PATH", metadata_path)

    return metadata, metadata_path


def test_load_metadata_valid(reference_files):
    metadata, _ = reference_files

    assert rd.load_metadata() == metadata


def test_load_metadata_missing_file(reference_files):
    _, metadata_path = reference_files

    metadata_path.unlink()

    with pytest.raises(
        FileNotFoundError,
        match="Fichier manquant"
    ):
        rd.load_metadata()


@pytest.mark.parametrize(
    "key, invalid_value",
    [
        ("reference_version", "v2"),
        ("source_table", "donnees"),
        ("target", "invalid_target"),
        ("target_filter", "all"),
        ("split_strategy", "random"),
        ("grouping_strategy", "invalid"),
        ("test_size", 0.3),
        ("random_state", 99)
    ]
)
def test_load_metadata_invalid(
    reference_files, key, invalid_value
):
    metadata, metadata_path = reference_files

    metadata[key] = invalid_value

    metadata_path.write_text(
        json.dumps(metadata),
        encoding="utf-8"
    )

    with pytest.raises(
        RuntimeError,
        match=f"Métadonnée invalide : {key}"
    ):
        rd.load_metadata()


def test_load_metadata_missing_key(reference_files):
    metadata, metadata_path = reference_files

    del metadata["reference_version"]

    metadata_path.write_text(
        json.dumps(metadata),
        encoding="utf-8"
    )

    with pytest.raises(
        RuntimeError,
        match="Métadonnée invalide"
    ):
        rd.load_metadata()


@pytest.fixture
def valid_reference_data(reference_files):
    metadata, metadata_path = reference_files

    reference_df = pd.DataFrame({
        "Num_identification_SNPC": ["001", "002"],
        "Code_agence": ["A1", "A2"],
        "Numero_de_projet": ["P1", "P2"],
        rd.TARGET: [100.0, 200.0]
    })

    reserved_keys = reference_df[
        rd.KEY_COLS
    ].copy()

    reference_df.to_csv(
        rd.TEST_PATH,
        index=False
    )

    reserved_keys.to_csv(
        rd.GROUPS_PATH,
        index=False
    )

    metadata.update({
        "reference_rows": len(reference_df),
        "reference_columns": len(reference_df.columns),
        "reserved_keys": len(reserved_keys),
        "test_sha256": rd.compute_sha256(rd.TEST_PATH),
        "group_keys_sha256": rd.compute_sha256(rd.GROUPS_PATH)
    })

    metadata_path.write_text(
        json.dumps(metadata),
        encoding="utf-8"
    )

    return metadata, metadata_path


def test_load_reference_data_valid(valid_reference_data):
    reference_df, reserved_keys, metadata = (
        rd.load_reference_data()
    )

    assert reference_df.shape == (2, 4)
    assert len(reserved_keys) == 2
    assert metadata["reference_version"] == "v1"
    assert reference_df[rd.TARGET].gt(0).all()
    assert reference_df["Num_identification_SNPC"].iloc[0] == "001"


@pytest.mark.parametrize(
    "key, invalid_value",
    [
        ("reference_rows", 99),
        ("reference_columns", 99)
    ]
)
def test_load_reference_data_invalid_dimensions(
    valid_reference_data, key, invalid_value
):
    metadata, metadata_path = valid_reference_data

    metadata[key] = invalid_value

    metadata_path.write_text(
        json.dumps(metadata),
        encoding="utf-8"
    )

    with pytest.raises(
        RuntimeError,
        match="Dimensions du référentiel invalides"
    ):
        rd.load_reference_data()


def test_load_reference_data_invalid_reserved_count(
    valid_reference_data
):
    metadata, metadata_path = valid_reference_data

    metadata["reserved_keys"] = 99

    metadata_path.write_text(
        json.dumps(metadata),
        encoding="utf-8"
    )

    with pytest.raises(
        RuntimeError,
        match="Nombre de clés réservées invalide"
    ):
        rd.load_reference_data()


def update_reference_file(
    reference_df, metadata, metadata_path
):
    reference_df.to_csv(
        rd.TEST_PATH,
        index=False
    )

    metadata["reference_rows"] = len(reference_df)
    metadata["reference_columns"] = len(
        reference_df.columns
    )

    metadata["test_sha256"] = rd.compute_sha256(
        rd.TEST_PATH
    )

    metadata_path.write_text(
        json.dumps(metadata),
        encoding="utf-8"
    )


@pytest.mark.parametrize("column", rd.KEY_COLS)
def test_load_reference_data_missing_key_column(
    valid_reference_data, column
):
    metadata, metadata_path = valid_reference_data

    df = pd.read_csv(
        rd.TEST_PATH,
        dtype="string"
    )

    df = df.drop(columns=[column])

    update_reference_file(
        df, metadata, metadata_path
    )

    with pytest.raises(
        RuntimeError,
        match="Clé absente du référentiel"
    ):
        rd.load_reference_data()


def test_load_reference_data_missing_target(
    valid_reference_data
):
    metadata, metadata_path = valid_reference_data

    df = pd.read_csv(
        rd.TEST_PATH,
        dtype="string"
    )

    df = df.drop(columns=[rd.TARGET])

    update_reference_file(
        df, metadata, metadata_path
    )

    with pytest.raises(
        RuntimeError,
        match="Variable cible absente"
    ):
        rd.load_reference_data()


@pytest.mark.parametrize(
    "invalid_value",
    [
        "0",
        "-100",
        None,
        "invalide",
        "inf",
        "-inf"
    ]
)
def test_load_reference_data_invalid_target(
    valid_reference_data, invalid_value
):
    metadata, metadata_path = valid_reference_data

    df = pd.read_csv(
        rd.TEST_PATH,
        dtype="string"
    )

    df.loc[0, rd.TARGET] = invalid_value

    update_reference_file(
        df, metadata, metadata_path
    )

    with pytest.raises(
        RuntimeError,
        match="Valeurs cibles invalides"
    ):
        rd.load_reference_data()


def update_reserved_keys_file(
    reserved_keys, metadata, metadata_path
):
    reserved_keys.to_csv(
        rd.GROUPS_PATH,
        index=False
    )

    metadata["reserved_keys"] = len(
        reserved_keys
    )

    metadata["group_keys_sha256"] = (
        rd.compute_sha256(rd.GROUPS_PATH)
    )

    metadata_path.write_text(
        json.dumps(metadata),
        encoding="utf-8"
    )


@pytest.mark.parametrize("column", rd.KEY_COLS)
def test_load_reference_data_missing_reserved_key(
    valid_reference_data, column
):
    metadata, metadata_path = valid_reference_data

    keys = pd.read_csv(
        rd.GROUPS_PATH,
        dtype="string"
    )

    keys = keys.drop(columns=[column])

    update_reserved_keys_file(
        keys, metadata, metadata_path
    )

    with pytest.raises(
        RuntimeError,
        match="Clé réservée absente"
    ):
        rd.load_reference_data()


def test_load_reference_data_empty_reserved_keys(
    valid_reference_data
):
    metadata, metadata_path = valid_reference_data

    keys = pd.read_csv(
        rd.GROUPS_PATH,
        dtype="string"
    )

    keys = keys.iloc[0:0].copy()

    update_reserved_keys_file(
        keys, metadata, metadata_path
    )

    with pytest.raises(
        RuntimeError,
        match="Les clés réservées sont vides"
    ):
        rd.load_reference_data()


@pytest.mark.parametrize(
    "coverage",
    ["partial", "none"]
)
def test_load_reference_data_insufficient_coverage(
    valid_reference_data, coverage
):
    metadata, metadata_path = valid_reference_data

    keys = pd.read_csv(
        rd.GROUPS_PATH,
        dtype="string"
    )

    if coverage == "partial":
        keys = keys.iloc[[0]].copy()

    else:
        keys = pd.DataFrame({
            "Num_identification_SNPC": ["999"],
            "Code_agence": ["A999"],
            "Numero_de_projet": ["P999"]
        })

    update_reserved_keys_file(
        keys, metadata, metadata_path
    )

    with pytest.raises(
        RuntimeError,
        match="Couverture du référentiel insuffisante"
    ):
        rd.load_reference_data()
