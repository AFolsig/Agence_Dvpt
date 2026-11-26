import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


def build_groups(df):

   parent = list(range(len(df)))

   def find(x):
       while parent[x] != x:
           parent[x] = parent[parent[x]]
           x = parent[x]
       return x

   def union(a, b):
       parent[find(a)] = find(b)

   seen = {}

   for i, (_, row) in enumerate(df.iterrows()):

       keys = []

       snpc = row["Num_identification_SNPC"]
       agence = row["Code_agence"]
       projet = row["Numero_de_projet"]

       if pd.notna(snpc):
           keys.append(("SNPC", snpc))

       if pd.notna(agence) and pd.notna(projet):
           keys.append(("PROJET", agence, projet))

       for key in keys:
           if key in seen:
               union(i, seen[key])
           else:
               seen[key] = i

   return pd.Series(
       [find(i) for i in range(len(df))],
       index=df.index,
       name="group_id"
   )


def grouped_train_test_split(
   df,
   test_size=0.2,
   random_state=42
):

   groups = build_groups(df)

   splitter = GroupShuffleSplit(
       n_splits=1,
       test_size=test_size,
       random_state=random_state
   )

   train_idx, test_idx = next(
       splitter.split(df, groups=groups)
   )

   return train_idx, test_idx
