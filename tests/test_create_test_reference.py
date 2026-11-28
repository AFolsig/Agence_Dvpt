import hashlib

import pandas as pd
import pytest

from scripts.create_test_reference import (
    TARGET,
    compute_sha256,
    prepare_test_reference
 )


def test_compute_sha256(tmp_path):
    path = tmp_path / "sample.txt"
    content = b"APD reference v1"

    path.write_bytes(content)

    expected = hashlib.sha256(
        content
    ).hexdigest()

    assert compute_sha256(path) == expected


def test_sha256_detects_modification(tmp_path):
    path = tmp_path / "sample.txt"

    path.write_text("version initiale")
    initial_hash = compute_sha256(path)

    path.write_text("version modifiee")
    modified_hash = compute_sha256(path)

    assert initial_hash != modified_hash


def test_prepare_test_reference():
    df = pd.DataFrame({
        "Num_identification_SNPC": [
            "A", "B", "C", "D", "E"
        ],
        "Code_agence": [1, 1, 2, 2, 3],
        "Numero_de_projet": [
            "P1", "P2", "P3", "P4", None
        ],
        TARGET: [100, 0, -50, None, 200]
    })

    reference_df, group_keys = (
        prepare_test_reference(df)
    )

    assert len(reference_df) == 2
    assert len(group_keys) == 5
    assert (reference_df[TARGET] > 0).all()

    assert set(
        reference_df["Num_identification_SNPC"]
    ) == {"A", "E"}

    assert set(
        group_keys["Num_identification_SNPC"]
    ) == {"A", "B", "C", "D", "E"}


def test_empty_positive_reference():
    df = pd.DataFrame({
        "Num_identification_SNPC": ["A", "B"],
        "Code_agence": [1, 2],
        "Numero_de_projet": ["P1", "P2"],
        TARGET: [0, -100]
    })

    with pytest.raises(
        ValueError,
        match="Le référentiel de test est vide"
    ):
        prepare_test_reference(df)


def test_save_reference(tmp_path, monkeypatch):
    import json
    import pandas as pd
    import hashlib
    import scripts.create_test_reference as ref

    reference_dir = tmp_path / "reference"
    test_path = reference_dir / "test_reference.csv"
    groups_path = reference_dir / "test_group_keys.csv"
    metadata_path = reference_dir / "metadata.json"

    monkeypatch.setattr(ref, "REFERENCE_DIR", reference_dir)
    monkeypatch.setattr(ref, "TEST_PATH", test_path)
    monkeypatch.setattr(ref, "GROUPS_PATH", groups_path)
    monkeypatch.setattr(ref, "METADATA_PATH", metadata_path)

    reference_df = pd.DataFrame({
        "Num_identification_SNPC": ["A001", "A002"],
        "Code_agence": [6, 3],
        "Numero_de_projet": ["P001", "P002"],
        ref.TARGET: [100.0, 250.0]
    })

    group_keys = reference_df[[
        "Num_identification_SNPC",
        "Code_agence",
        "Numero_de_projet"
    ]].copy()

    ref.save_reference(reference_df, group_keys)

    assert test_path.is_file()
    assert groups_path.is_file()
    assert metadata_path.is_file()

    pd.testing.assert_frame_equal(
        pd.read_csv(test_path),
        reference_df
    )

    pd.testing.assert_frame_equal(
        pd.read_csv(groups_path),
        group_keys
    )

    metadata = json.loads(
        metadata_path.read_text(encoding="utf-8")
    )

    assert metadata["reference_version"] == "v1"
    assert metadata["source_table"] == "apd_data"
    assert metadata["target"] == ref.TARGET
    assert metadata["target_filter"] == "positive_only"
    assert metadata["reference_rows"] == 2
    assert metadata["reference_columns"] == 4
    assert metadata["reserved_keys"] == 2

    assert metadata["test_sha256"] == hashlib.sha256(
        test_path.read_bytes()
    ).hexdigest()

    assert metadata["group_keys_sha256"] == hashlib.sha256(
        groups_path.read_bytes()
    ).hexdigest()


def test_save_reference_prevents_overwrite(
    tmp_path, monkeypatch
):
    import pandas as pd
    import pytest
    import scripts.create_test_reference as ref

    reference_dir = tmp_path / "reference"
    test_path = reference_dir / "test_reference.csv"
    groups_path = reference_dir / "test_group_keys.csv"
    metadata_path = reference_dir / "metadata.json"

    monkeypatch.setattr(ref, "REFERENCE_DIR", reference_dir)
    monkeypatch.setattr(ref, "TEST_PATH", test_path)
    monkeypatch.setattr(ref, "GROUPS_PATH", groups_path)
    monkeypatch.setattr(ref, "METADATA_PATH", metadata_path)

    reference_df = pd.DataFrame({
        "Num_identification_SNPC": ["A001"],
        "Code_agence": [6],
        "Numero_de_projet": ["P001"],
        ref.TARGET: [100.0]
    })

    group_keys = reference_df[[
        "Num_identification_SNPC",
        "Code_agence",
        "Numero_de_projet"
    ]].copy()

    ref.save_reference(reference_df, group_keys)

    paths = [test_path, groups_path, metadata_path]

    original_contents = {
        path: path.read_bytes()
        for path in paths
    }

    modified_df = reference_df.copy()
    modified_df[ref.TARGET] = 999.0

    with pytest.raises(FileExistsError):
        ref.save_reference(modified_df, group_keys)

    for path in paths:
        assert path.read_bytes() == original_contents[path]
