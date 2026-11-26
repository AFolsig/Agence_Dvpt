import pandas as pd
import numpy as np

from models.data_split import (
   build_groups,
   grouped_train_test_split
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
