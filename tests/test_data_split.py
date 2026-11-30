import pandas as pd
import numpy as np
import pytest

from models.data_split import (
    build_groups,
    grouped_train_test_split,
    exclude_reserved_groups
)


def make_dataset():
   return pd.DataFrame({
       "Num_identification_SNPC": [
           "S1", "S1", "S2", "S3",
           "S4", "S5", "S6", "S7"
       ],
       "Code_agence": [
           1, 1, 1, 2, 1, 1, 2, 2
       ],
       "Numero_de_projet": [
           None, "P1", "P1", "P1",
           None, None, "P2", "P2"
       ]
   }, index=range(10, 18))


def test_same_snpc():
   df = make_dataset()
   groups = build_groups(df)

   assert groups.iloc[0] == groups.iloc[1]


def test_same_agency_project():
   df = make_dataset()
   groups = build_groups(df)

   assert groups.iloc[1] == groups.iloc[2]


def test_transitive_grouping():
   df = make_dataset()
   groups = build_groups(df)

   assert groups.iloc[0] == groups.iloc[2]


def test_different_agencies():
   df = make_dataset()
   groups = build_groups(df)

   assert groups.iloc[2] != groups.iloc[3]


def test_missing_project():
   df = make_dataset()
   groups = build_groups(df)

   assert groups.iloc[4] != groups.iloc[5]


def test_no_group_overlap():
   df = make_dataset()
   groups = build_groups(df)

   train_idx, test_idx = grouped_train_test_split(
       df, test_size=0.2, random_state=42
   )

   train_groups = set(groups.iloc[train_idx])
   test_groups = set(groups.iloc[test_idx])

   assert not train_groups & test_groups


def test_no_observation_loss():
   df = make_dataset()

   train_idx, test_idx = grouped_train_test_split(df)

   assert len(train_idx) + len(test_idx) == len(df)
   assert not set(train_idx) & set(test_idx)
   assert set(train_idx) | set(test_idx) == set(range(len(df)))


def test_reproducibility():
   df = make_dataset()

   train1, test1 = grouped_train_test_split(df)
   train2, test2 = grouped_train_test_split(df)

   assert np.array_equal(train1, train2)
   assert np.array_equal(test1, test2)


def test_exclude_reserved_snpc():
    df = make_dataset()
    reserved = df.iloc[[0]].copy()

    allowed, excluded = exclude_reserved_groups(
        df, reserved
    )

    assert "S1" not in allowed[
        "Num_identification_SNPC"
    ].values

    assert {10, 11}.issubset(excluded.index)


def test_exclude_reserved_agency_project():
    df = make_dataset()
    reserved = df.iloc[[6]].copy()

    reserved["Num_identification_SNPC"] = "NEW"

    allowed, excluded = exclude_reserved_groups(
        df, reserved
    )

    assert set(excluded.index) == {16, 17}
    assert 16 not in allowed.index
    assert 17 not in allowed.index


def test_exclude_reserved_transitive():
    df = make_dataset()
    reserved = df.iloc[[0]].copy()

    allowed, excluded = exclude_reserved_groups(
        df, reserved
    )

    assert set(excluded.index) == {10, 11, 12}
    assert 13 in allowed.index


def test_exclude_reserved_normalization():
    df = make_dataset()

    reserved = pd.DataFrame({
        "Num_identification_SNPC": [" S1 "],
        "Code_agence": [" 1 "],
        "Numero_de_projet": [""]
    })

    allowed, excluded = exclude_reserved_groups(
        df, reserved
    )

    assert set(excluded.index) == {10, 11, 12}


def test_exclude_reserved_no_observation_loss():
    df = make_dataset()
    reserved = df.iloc[[0]].copy()

    allowed, excluded = exclude_reserved_groups(
        df, reserved
    )

    assert len(allowed) + len(excluded) == len(df)
    assert not set(allowed.index) & set(excluded.index)

    assert set(allowed.index) == {
        13, 14, 15, 16, 17
    }

    reconstructed = pd.concat(
        [allowed, excluded]
    ).sort_index()

    pd.testing.assert_frame_equal(
        reconstructed, df.sort_index()
    )


def test_exclude_reserved_empty_keys():
    df = make_dataset()
    reserved = df.iloc[0:0].copy()

    with pytest.raises(ValueError):
        exclude_reserved_groups(df, reserved)


def test_build_groups_normalizes_snpc():
    df = pd.DataFrame({
        "Num_identification_SNPC": [
            12345, "12345", " 12345 "
        ],
        "Code_agence": [1, 2, 3],
        "Numero_de_projet": [None, None, None]
    })

    groups = build_groups(df)

    assert groups.nunique() == 1


def test_build_groups_normalizes_agency_project():
    df = pd.DataFrame({
        "Num_identification_SNPC": ["S1", "S2", "S3"],
        "Code_agence": [1, "1", " 1 "],
        "Numero_de_projet": ["P1", " P1", "P1 "]
    })

    groups = build_groups(df)

    assert groups.nunique() == 1


def test_build_groups_ignores_empty_snpc():
    df = pd.DataFrame({
        "Num_identification_SNPC": [
            "", "", "   ", None
        ],
        "Code_agence": [1, 1, 1, 1],
        "Numero_de_projet": [None, None, None, None]
    })

    groups = build_groups(df)

    assert groups.nunique() == 4


def test_build_groups_ignores_empty_project():
    df = pd.DataFrame({
        "Num_identification_SNPC": [
            "S1", "S2", "S3", "S4"
        ],
        "Code_agence": [1, 1, 1, 1],
        "Numero_de_projet": ["", "", "   ", None]
    })

    groups = build_groups(df)

    assert groups.nunique() == 4
