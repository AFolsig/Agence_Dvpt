import os
import sys
import argparse

from pathlib import Path

import pandas as pd
import numpy as np

from dotenv import load_dotenv
from sqlalchemy import create_engine

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from models.preprocessing import prepare_features

REPORTS_DIR = ROOT_DIR / "reports"

REFERENCE_START = 2018
REFERENCE_END = 2023
CURRENT_YEAR = 2024


def load_data():
   """Charge les données APD depuis PostgreSQL."""

   load_dotenv(dotenv_path=ROOT_DIR / ".env")

   database_url = os.getenv("DATABASE_URL")

   if not database_url:
       raise ValueError("DATABASE_URL introuvable")

   engine = create_engine(database_url)

   try:
       df = pd.read_sql(
           'SELECT * FROM "apd_data"',
           engine
       )
   finally:
       engine.dispose()

   print("Données PostgreSQL :", df.shape)

   return df


def build_datasets(df):
   """Construit les datasets de monitoring."""

   years = pd.to_numeric(
       df["Annee_de_declaration"],
       errors="coerce"
   )

   reference = df.loc[
       years.between(
           REFERENCE_START,
           REFERENCE_END
       )
   ].copy()

   current = df.loc[
       years == CURRENT_YEAR
   ].copy()

   reference = prepare_features(reference)
   current = prepare_features(current)

   if reference.empty or current.empty:
       raise ValueError("Dataset de monitoring vide")

   if not reference.columns.equals(current.columns):
       raise ValueError("Colonnes incompatibles")

   return reference, current


def simulate_drift(reference, sample_size):
   """Simule une dérive reproductible."""

   current = reference.sample(
       n=sample_size,
       replace=sample_size > len(reference),
       random_state=42
   ).reset_index(drop=True)

   rng = np.random.default_rng(42)

   mask = rng.random(len(current)) < 0.5

   current.loc[mask, "nb_ODD"] = (
       current.loc[mask, "nb_ODD"] + 1
   ).clip(upper=17)

   print("Dérive artificielle appliquée.")

   return current


def generate_drift_data(mode="reel"):
   """Génère les données de monitoring."""

   print("Mode de monitoring :", mode)

   df = load_data()

   reference, current = build_datasets(df)

   if mode == "simulation":
       current = simulate_drift(
           reference,
           len(current)
       )
   else:
       print("Aucune dérive artificielle appliquée.")

   output_dir = REPORTS_DIR / mode

   output_dir.mkdir(
       parents=True,
       exist_ok=True
   )

   reference_path = output_dir / "reference_data.csv"
   current_path = output_dir / "current_data.csv"

   reference.to_csv(reference_path, index=False)
   current.to_csv(current_path, index=False)

   print("Reference :", reference.shape)
   print("Current :", current.shape)

   print("Colonnes identiques :",
         reference.columns.equals(current.columns))

   print("NaN reference :",
         reference.isna().sum().sum())

   print("NaN current :",
         current.isna().sum().sum())

   print("Reference enregistrée :", reference_path)
   print("Current enregistré :", current_path)

   print("Drift dataset generated successfully.")


if __name__ == "__main__":

   parser = argparse.ArgumentParser(
       description="Génération des données de drift"
   )

   parser.add_argument(
       "--mode",
       choices=["reel", "simulation"],
       default="reel"
   )

   args = parser.parse_args()

   generate_drift_data(args.mode)
