import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


def build_groups(df):

   key_cols = [
       "Num_identification_SNPC",
       "Code_agence",
       "Numero_de_projet"
   ]

   df = df.copy()

   for col in key_cols:
       df[col] = df[col].astype("string")
       df[col] = df[col].str.strip()
       df[col] = df[col].replace("", pd.NA)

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


def exclude_reserved_groups(df, reserved_keys):

    key_cols = [
        "Num_identification_SNPC",
        "Code_agence",
        "Numero_de_projet"
    ]

    if reserved_keys.empty:
        raise ValueError(
            "Les cles reservees sont vides"
        )

    current_keys = df[key_cols].copy()
    reference_keys = reserved_keys[key_cols].copy()

    for keys in (current_keys, reference_keys):
        for col in key_cols:
            keys[col] = keys[col].astype("string")
            keys[col] = keys[col].str.strip()
            keys[col] = keys[col].replace("", pd.NA)

    combined_keys = pd.concat(
        [current_keys, reference_keys],
        ignore_index=True
    )

    groups = build_groups(combined_keys)

    n_current = len(df)

    reserved_groups = set(
        groups.iloc[n_current:]
    )

    excluded_mask = (
        groups.iloc[:n_current]
        .isin(reserved_groups)
        .to_numpy()
    )

    allowed_df = df.iloc[
        ~excluded_mask
    ].copy()

    excluded_df = df.iloc[
        excluded_mask
    ].copy()

    print("\n=== Exclusion des groupes reserves ===")
    print("Observations initiales :", len(df))
    print("Observations autorisees :", len(allowed_df))
    print("Observations exclues :", len(excluded_df))

    return allowed_df, excluded_df
