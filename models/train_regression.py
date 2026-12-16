import pandas as pd
from models.model_promotion import can_promote_model
from sqlalchemy import create_engine
from dotenv import load_dotenv
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
import os
import argparse

from models.reference_data import load_reference_data
from models.preprocessing import (
    TARGET,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    FEATURES,
    harmonize_columns,
    prepare_features
)
from models.data_split import (
    exclude_reserved_groups,
    build_groups
)
from sklearn.model_selection import (
    GroupKFold,
    cross_validate
)
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score, mean_absolute_error
from datetime import datetime
import numpy as np
from sklearn.compose import TransformedTargetRegressor

DATA_PATH = "data/processed/apd_ml_ready.csv"


load_dotenv()

MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://127.0.0.1:5001"
)

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

def signed_log1p(y):
    return np.sign(y) * np.log1p(np.abs(y))


def signed_expm1(y):
    return np.sign(y) * np.expm1(np.abs(y))

def train_model(experimental_mode: bool = False):
   print(">>> train_model() est exécutée <<<")
   load_dotenv()
   DATABASE_URL = os.getenv("DATABASE_URL")

   engine = create_engine(DATABASE_URL)
   query = '''
   SELECT *
   FROM "apd_data"
   ORDER BY
       "Num_identification_SNPC",
       "Annee_de_declaration",
       "Code_agence",
       "Code_objet"
   '''

   df = pd.read_sql(query, engine)

   df = harmonize_columns(df)

   target = TARGET

   df[target] = pd.to_numeric(df[target], errors="coerce")
   df = df.dropna(subset=[target])

   # Conserver uniquement les engagements positifs
   df = df[df[target] > 0].copy()

   print("Observations après filtrage :", len(df))

   # Chargement du référentiel fixe
   reference_df, reserved_keys, reference_metadata = (
       load_reference_data()
   )

   # Harmonisation des colonnes du référentiel
   reference_df = harmonize_columns(reference_df)

   # Exclusion des groupes réservés
   df, excluded_df = exclude_reserved_groups(
       df,
       reserved_keys
   )

   print("Observations exclues :", len(excluded_df))
   print("Observations autorisées :", len(df))

   if df.empty:
       raise RuntimeError(
           "Aucune observation disponible pour l'entraînement"
       )

   y = df[target]

   categorical_features = CATEGORICAL_FEATURES
   numeric_features = NUMERIC_FEATURES
   features = FEATURES

   # Prétraitement des données d'entraînement
   X = prepare_features(df)

   cat_cols = categorical_features
   num_cols = numeric_features

   preprocessing = ColumnTransformer([
       ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
       ("num", SimpleImputer(strategy="median"), num_cols)
   ])

   base_model = Pipeline([
       ("preprocessing", preprocessing),
       ("model", RandomForestRegressor(
           n_estimators=100,
           random_state=42,
           n_jobs=-1
       ))
   ])

   model = TransformedTargetRegressor(
       regressor=base_model,
       func=signed_log1p,
       inverse_func=signed_expm1,
       check_inverse=True
   )

   # Entraînement sur les données autorisées
   X_train = X.copy()
   y_train = y.copy()


   # Groupes pour la validation interne
   train_groups = build_groups(df)

   if not train_groups.index.equals(X_train.index):
       raise RuntimeError(
           "Index des groupes non alignés avec X_train"
       )

   if train_groups.nunique() < 5:
       raise RuntimeError(
           "Nombre de groupes insuffisant pour GroupKFold"
       )

   print("\n=== GROUPES DE VALIDATION INTERNE ===")
   print("Observations :", len(train_groups))
   print("Groupes uniques :", train_groups.nunique())
   print("Taille maximale :", train_groups.value_counts().max())

   cv = GroupKFold(n_splits=5)

   # Évaluation sur le référentiel fixe
   if not experimental_mode:
       X_test = prepare_features(reference_df)
       y_test = reference_df[target].copy()

   print("\n=== Distribution de la cible ===")

   print("\n--- TRAIN ---")
   print(y_train.describe(
       percentiles=[0.25, 0.5, 0.75, 0.90, 0.95, 0.99]
   ))

   print("\n=== Engagements totaux ===")
   print("Total train :", y_train.sum())
   print("Observations train :", len(X_train))

   if not experimental_mode:
       print("\n--- TEST ---")
       print(y_test.describe(
           percentiles=[0.25, 0.5, 0.75, 0.90, 0.95, 0.99]
       ))
       print("Total test :", y_test.sum())
       print("Observations test :", len(X_test))

   if experimental_mode:
       mlflow.set_experiment("APD_regression_experimental")
   else:
       mlflow.set_experiment("APD_regression")
   with mlflow.start_run():
       import subprocess

       try:
           git_commit = subprocess.check_output(
               ["git", "rev-parse", "--short", "HEAD"]
           ).decode("utf-8").strip()
           git_message = subprocess.check_output(
               ["git", "log", "-1", "--pretty=%s"]
           ).decode("utf-8").strip()

           mlflow.set_tag("git_commit", git_commit)
           mlflow.set_tag("git_message", git_message)
           import hashlib

           dataset_version = hashlib.sha256(
               pd.util.hash_pandas_object(
                   pd.concat([X_train, y_train], axis=1),
                   index=False
               ).values.tobytes()
           ).hexdigest()

           mlflow.set_tag("dataset_version", dataset_version)
           if not experimental_mode:
               test_dataset_version = hashlib.sha256(
                   pd.util.hash_pandas_object(
                       pd.concat([X_test, y_test], axis=1),
                       index=False
                   ).values.tobytes()
               ).hexdigest()

               mlflow.set_tag(
                   "test_dataset_version",
                   test_dataset_version
               )
           mlflow.set_tag("dataset_source", "postgresql")
           mlflow.set_tag("dataset_table", "apd_data")
           mlflow.log_param("dataset_rows", len(df))
           mlflow.log_param("train_rows", len(X_train))
           if experimental_mode:
               mlflow.log_param(
                   "split_strategy", "groupkfold_oof"
               )
           else:
               mlflow.log_param("test_rows", len(X_test))
               mlflow.log_param(
                   "split_strategy", "fixed_reference"
               )
           mlflow.log_param(
               "grouping_strategy",
               reference_metadata["grouping_strategy"]
           )
           mlflow.log_param(
               "reference_split_strategy",
               reference_metadata["split_strategy"]
           )
           mlflow.log_param(
               "reference_test_size",
               reference_metadata["test_size"]
           )
           mlflow.log_param(
               "reference_random_state",
               reference_metadata["random_state"]
           )
           mlflow.log_param(
               "reference_rows",
               reference_metadata["reference_rows"]
           )
           mlflow.log_param(
               "reference_columns",
               reference_metadata["reference_columns"]
           )
           mlflow.log_param(
               "reserved_keys",
               reference_metadata["reserved_keys"]
           )
           mlflow.log_param(
               "excluded_rows", len(excluded_df)
           )
           mlflow.set_tag(
               "reference_version",
               reference_metadata["reference_version"]
           )
           mlflow.set_tag(
               "reference_test_sha256",
               reference_metadata["test_sha256"]
           )
           mlflow.set_tag(
               "reference_group_keys_sha256",
               reference_metadata["group_keys_sha256"]
           )
           mlflow.log_param(
               "target_filter",
               reference_metadata["target_filter"]
           )
           mlflow.log_param("genre_encoding", "categorical")
           mlflow.log_param("genre_missing_strategy", "Non renseigné")
           mlflow.log_param("experimental_mode", experimental_mode)

       except Exception as e:
           raise RuntimeError(
               f"Erreur de traçabilité MLflow : {e}"
           ) from e


       if not experimental_mode:
           print("\n=== BENCHMARK NAIF ===")

           for strategy in ["mean", "median"]:
               dummy = DummyRegressor(
                   strategy=strategy
               )

               dummy.fit(X_train, y_train)
               dummy_pred = dummy.predict(X_test)

               dummy_mae = mean_absolute_error(
                   y_test, dummy_pred
               )

               dummy_r2 = r2_score(
                   y_test, dummy_pred
               )

               print(f"\nDummy {strategy}")
               print(f"MAE : {dummy_mae:.3f}")
               print(f"R2 : {dummy_r2:.3f}")

               mlflow.log_metric(
                   f"dummy_{strategy}_mae",
                   dummy_mae
               )

               mlflow.log_metric(
                   f"dummy_{strategy}_r2",
                   dummy_r2
               )


       # Validation croisée interne par groupes
       if experimental_mode:
           print("\n=== VALIDATION CROISEE GROUPKFOLD ===")

           cv_results = cross_validate(
               model,
               X_train,
               y_train,
               groups=train_groups,
               cv=cv,
               scoring={
                   "mae": "neg_mean_absolute_error",
                   "r2": "r2"
               },
               n_jobs=1,
               return_train_score=False,
               return_estimator=True,
               return_indices=True,
               error_score="raise"
           )

           cv_mae = -cv_results["test_mae"]
           cv_r2 = cv_results["test_r2"]


           # Construction des predictions OOF
           oof_pred = np.full(len(y_train), np.nan)
           oof_counts = np.zeros(len(y_train), dtype=int)

           for estimator, val_idx in zip(
               cv_results["estimator"],
               cv_results["indices"]["test"]
           ):
               oof_pred[val_idx] = estimator.predict(
                   X_train.iloc[val_idx]
               )
               oof_counts[val_idx] += 1

           if not np.all(oof_counts == 1):
               raise ValueError(
                   "Couverture OOF incorrecte"
               )

           if not np.isfinite(oof_pred).all():
               raise ValueError(
                   "Predictions OOF non valides"
               )

           oof_mae = mean_absolute_error(
               y_train, oof_pred
           )

           oof_r2 = r2_score(y_train, oof_pred)

           print("\n=== PREDICTIONS OOF ===")
           print(f"Observations OOF : {len(oof_pred)}")
           print(f"MAE OOF : {oof_mae:.3f}")
           print(f"R2 OOF : {oof_r2:.3f}")

           mlflow.log_metrics({
               "oof_mae": float(oof_mae),
               "oof_r2": float(oof_r2)
           })


           # Benchmark naif OOF
           print("\n=== BENCHMARK NAIF OOF ===")

           for strategy in ["mean", "median"]:
               dummy_oof = np.full(len(y_train), np.nan)

               for train_idx, val_idx in zip(
                   cv_results["indices"]["train"],
                   cv_results["indices"]["test"]
               ):
                   dummy = DummyRegressor(
                       strategy=strategy
                   )

                   dummy.fit(
                       X_train.iloc[train_idx],
                       y_train.iloc[train_idx]
                   )

                   dummy_oof[val_idx] = dummy.predict(
                       X_train.iloc[val_idx]
                   )

               if not np.isfinite(dummy_oof).all():
                   raise ValueError(
                       "Predictions Dummy OOF non valides"
                   )

               dummy_oof_mae = mean_absolute_error(
                   y_train, dummy_oof
               )

               dummy_oof_r2 = r2_score(
                   y_train, dummy_oof
               )

               print(f"\nDummy OOF {strategy}")
               print(f"MAE : {dummy_oof_mae:.3f}")
               print(f"R2 : {dummy_oof_r2:.3f}")

               mlflow.log_metrics({
                   f"dummy_{strategy}_oof_mae": float(dummy_oof_mae),
                   f"dummy_{strategy}_oof_r2": float(dummy_oof_r2)
               })


           # Diagnostic des erreurs OOF
           oof_errors = pd.DataFrame({
               "actual": np.asarray(y_train),
               "predicted": oof_pred
           })


           # Enrichissement des diagnostics OOF
           for col in features:
               oof_errors[col] = X_train[col].to_numpy()

           diagnostic_columns = [
               "Annee_de_declaration",
               "Num_identification_SNPC",
               "Code_agence"
           ]

           for col in diagnostic_columns:
               if col in df.columns:
                   oof_errors[col] = df.loc[
                       X_train.index, col
                   ].to_numpy()

           oof_errors["validation_group"] = (
               train_groups.to_numpy()
           )

           oof_errors["absolute_error"] = (
               oof_errors["actual"]
               - oof_errors["predicted"]
           ).abs()

           oof_errors["squared_error"] = (
               oof_errors["absolute_error"] ** 2
           )

           oof_errors = oof_errors.sort_values(
               "squared_error",
               ascending=False
           )

           oof_total_sse = (
               oof_errors["squared_error"].sum()
           )

           print("\n=== DIAGNOSTIC ERREURS OOF ===")
           print(oof_errors.head(20).to_string(index=False))

           for k in [1, 5, 10, 20, 100]:
               pct = (
                   100
                   * oof_errors["squared_error"].head(k).sum()
                   / oof_total_sse
                   if oof_total_sse > 0 else 0.0
               )

               print(
                   f"OOF Top {k} : {pct:.2f}% "
                   "de l'erreur quadratique totale"
               )

               mlflow.log_metric(
                   f"oof_top_{k}_sse_pct",
                   float(pct)
               )

           mlflow.log_text(
               oof_errors.head(100).to_csv(index=False),
               "diagnostics/oof_top_100_errors.csv"
           )


           mlflow.log_text(
               oof_errors.to_csv(index=False),
               "diagnostics/oof_predictions.csv"
           )

           for i in range(len(cv_mae)):
               print(
                   f"Fold {i + 1} : "
                   f"MAE = {cv_mae[i]:.3f}, "
                   f"R2 = {cv_r2[i]:.3f}"
               )

           print(f"MAE moyenne : {cv_mae.mean():.3f}")
           print(f"MAE ecart-type : {cv_mae.std():.3f}")
           print(f"R2 moyen : {cv_r2.mean():.3f}")
           print(f"R2 ecart-type : {cv_r2.std():.3f}")

           mlflow.log_param("cv_strategy", "GroupKFold")
           mlflow.log_param("cv_n_splits", 5)
           mlflow.log_param(
               "cv_n_groups", train_groups.nunique()
           )

           mlflow.log_metrics({
               "cv_mae_mean": float(cv_mae.mean()),
               "cv_mae_std": float(cv_mae.std()),
               "cv_r2_mean": float(cv_r2.mean()),
               "cv_r2_std": float(cv_r2.std())
           })

       
       # Fin du mode expérimental : évaluation OOF uniquement
       if experimental_mode:
           mlflow.set_tag("promotion", "not_promoted")
           mlflow.set_tag("evaluation_mode", "groupkfold_oof")

           print("\n=== FIN DU MODE EXPERIMENTAL ===")
           print("Evaluation OOF uniquement")
           print("Aucune promotion autorisee")

           return {
               "r2": round(float(oof_r2), 3),
               "mae": round(float(oof_mae), 3),
               "version": None,
               "promoted": False,
               "best_mae_before": None,
               "evaluation_mode": "groupkfold_oof"
           }

       # Entraînement final hors mode expérimental
       model.fit(X_train, y_train)

       y_pred = model.predict(X_test)

       r2 = r2_score(y_test, y_pred)
       mae = mean_absolute_error(y_test, y_pred)

       metrics = {
           "r2": round(r2, 3),
           "mae": round(mae, 3)
       }

       mlflow.log_param("n_estimators", 100)
       mlflow.log_metric("r2", r2)
       mlflow.log_metric("mae", mae)

       model_name = "apd_regression_model"

       model_info = mlflow.sklearn.log_model(
           sk_model=model,
           name="model",
           serialization_format="cloudpickle"
       )

       registered_model = mlflow.register_model(
           model_uri=model_info.model_uri,
           name=model_name
       )

       client = MlflowClient()

       latest_version = registered_model.version
       
       best_r2 = None
       best_mae = None
       try:
           champion = client.get_model_version_by_alias(
               "apd_regression_model",
               "champion"
           )
           champion_run = client.get_run(champion.run_id)
           best_mae = champion_run.data.metrics.get("mae")
           best_r2 = champion_run.data.metrics.get("r2")
       except Exception as e:
           raise RuntimeError(
               "Impossible de récupérer la MAE du champion MLflow"
           ) from e
       # Comparabilite sur le referentiel fixe
       champion_tags = champion_run.data.tags
       champion_params = champion_run.data.params

       comparable_datasets = (
           champion_params.get("split_strategy")
           == "fixed_reference"
           and champion_tags.get("reference_version")
           == reference_metadata["reference_version"]
           and champion_tags.get("reference_test_sha256")
           == reference_metadata["test_sha256"]
           and champion_tags.get("reference_group_keys_sha256")
           == reference_metadata["group_keys_sha256"]
           and champion_params.get("grouping_strategy")
           == reference_metadata["grouping_strategy"]
           and champion_params.get("target_filter")
           == reference_metadata["target_filter"]
           and champion_params.get("test_rows")
           == str(len(X_test))
       )

       promotion_allowed = can_promote_model(
           mae=mae,
           best_mae=best_mae,
           r2=r2,
           best_r2=best_r2,
           comparable_datasets=comparable_datasets,
           experimental_mode=experimental_mode
       )

       mlflow.set_tag(
           "comparable_datasets", str(comparable_datasets)
       )

       print("DEBUG - MAE candidat :", mae)
       print("DEBUG - MAE champion :", best_mae)
       print("DEBUG - Champion version :", champion.version)
       print("DEBUG - Jeux comparables :", comparable_datasets)
       print("DEBUG - Promotion autorisée :", promotion_allowed)

       if promotion_allowed:
           client.set_registered_model_alias(
               name=model_name,
               alias="champion",
               version=latest_version
           )
           mlflow.set_tag("promotion", "champion")
           promoted = True
       else:
           mlflow.set_tag("promotion", "not_promoted")
           promoted = False


       metrics["version"] = latest_version
       metrics["promoted"] = promoted
       metrics["best_mae_before"] = best_mae

       return metrics

       
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Entraînement du modèle APD"
    )

    parser.add_argument(
        "--experimental",
        action="store_true",
        help="Évaluation expérimentale GroupKFold OOF"
    )

    args = parser.parse_args()

    metrics = train_model(
        experimental_mode=args.experimental
    )

    print("Entraînement terminé.")
    print(f"Métriques : {metrics}")
       
