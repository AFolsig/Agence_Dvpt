import pandas as pd
from models.model_promotion import can_promote_model
from sqlalchemy import create_engine
from dotenv import load_dotenv
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
import os
import joblib
import pandas as pd
from models.data_split import grouped_train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score, mean_absolute_error
from datetime import datetime
import numpy as np
from sklearn.compose import TransformedTargetRegressor

DATA_PATH = "data/processed/apd_ml_ready.csv"
MODEL_PATH = "models/modele_regression_rf.pkl"

EXPERIMENTAL_MODE = True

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

def train_model():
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

   df = df.rename(columns={
       "Engagements_(K_EUR)": "Engagements (K EUR)",
       "Nature_de_l'activite": "Nature de l'activité",
       "Pays_beneficiaire": "Pays bénéficiaire",
       "Type_de_financement": "Type de financement",
       "Canal_de_transfert": "Canal de transfert"
   })

   target = "Engagements (K EUR)"

   df[target] = pd.to_numeric(df[target], errors="coerce")
   df = df.dropna(subset=[target])

   # Conserver uniquement les engagements positifs
   df = df[df[target] > 0].copy()

   print("Observations après filtrage :", len(df))

   y = df[target]

   categorical_features = [
       "Agence",
       "Nature de l'activité",
       "Pays bénéficiaire",
       "Secteur",
       "Type de financement",
       "Canal de transfert",
       "Genre"
   ]

   numeric_features = [
       "nb_ODD"
   ]
   features = categorical_features + numeric_features

   for col in categorical_features:
       df[col] = df[col].astype("object").fillna(
           "Non renseigné"
       ).astype(str)

   for col in numeric_features:
       df[col] = pd.to_numeric(df[col], errors="coerce")
  

   X = df[features]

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

   train_idx, test_idx = grouped_train_test_split(
       df,
       test_size=0.2,
       random_state=42
   )

   X_train = X.iloc[train_idx]
   X_test = X.iloc[test_idx]
   y_train = y.iloc[train_idx]
   y_test = y.iloc[test_idx]

   print("\n=== Distribution de la cible ===")

   print("\n--- TRAIN ---")
   print(y_train.describe(
       percentiles=[0.25, 0.5, 0.75, 0.90, 0.95, 0.99]
   ))

   print("\n--- TEST ---")
   print(y_test.describe(
       percentiles=[0.25, 0.5, 0.75, 0.90, 0.95, 0.99]
   ))

   print("\n=== Engagements totaux ===")
   print("Total train :", y_train.sum())
   print("Total test :", y_test.sum())

   print("Observations train :", len(X_train))
   print("Observations test :", len(X_test))

   if EXPERIMENTAL_MODE:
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
           test_dataset_version = hashlib.sha256(
               pd.util.hash_pandas_object(
                   pd.concat([X_test, y_test], axis=1),
                   index=False
               ).values.tobytes()
           ).hexdigest()

           mlflow.set_tag("test_dataset_version", test_dataset_version)
           mlflow.set_tag("dataset_source", "postgresql")
           mlflow.set_tag("dataset_table", "apd_data")
           mlflow.log_param("dataset_rows", len(df))
           mlflow.log_param("train_rows", len(X_train))
           mlflow.log_param("test_rows", len(X_test))
           mlflow.log_param("split_strategy", "GroupShuffleSplit")
           mlflow.log_param("grouping_strategy", "SNPC_agency_project")
           mlflow.log_param("test_size", 0.2)
           mlflow.log_param("random_state", 42)
           mlflow.log_param("genre_encoding", "categorical")
           mlflow.log_param("genre_missing_strategy", "Non renseigné")
           mlflow.log_param("experimental_mode", EXPERIMENTAL_MODE)

       except Exception as e:
           raise RuntimeError(
               f"Erreur de traçabilité MLflow : {e}"
           ) from e

       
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

       if EXPERIMENTAL_MODE:
           model_name = "apd_regression_experimental_model"
       else:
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
       champion_test_version = champion_run.data.tags.get(
           "test_dataset_version"
       )

       comparable_datasets = (
           bool(champion_test_version)
           and champion_test_version == test_dataset_version
           and champion_run.data.params.get("split_strategy")
           == "GroupShuffleSplit"
           and champion_run.data.params.get("grouping_strategy")
           == "SNPC_agency_project"
           and champion_run.data.params.get("test_rows")
           == str(len(X_test))
       )

       promotion_allowed = can_promote_model(
           mae=mae,
           best_mae=best_mae,
           r2=r2,
           best_r2=best_r2,
           comparable_datasets=comparable_datasets,
           experimental_mode=EXPERIMENTAL_MODE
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

       if not EXPERIMENTAL_MODE and promoted:
           os.makedirs("models", exist_ok=True)
           joblib.dump(model, MODEL_PATH)

           mlflow.log_artifact(MODEL_PATH)

       metrics["version"] = latest_version
       metrics["promoted"] = promoted
       metrics["best_mae_before"] = best_mae

       return metrics

       
if __name__ == "__main__":
    metrics = train_model()
    print("Entraînement terminé.")
    print(f"Métriques : {metrics}")
       
