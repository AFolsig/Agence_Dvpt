import argparse
from pathlib import Path

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset


BASE_DIR = Path(__file__).resolve().parents[1]
REPORTS_DIR = BASE_DIR / "reports"


def generate_drift_report(mode="reel") -> None:
   """Compare les données avec Evidently."""

   if mode not in ("reel", "simulation"):
       raise ValueError(f"Mode invalide : {mode}")

   output_dir = REPORTS_DIR / mode

   reference_path = output_dir / "reference_data.csv"
   current_path = output_dir / "current_data.csv"

   html_report_path = output_dir / "data_drift_report.html"
   json_report_path = output_dir / "data_drift_report.json"

   print(f"Mode de monitoring : {mode}")

   if not reference_path.exists():
       raise FileNotFoundError(
           f"Référence introuvable : {reference_path}"
       )

   if not current_path.exists():
       raise FileNotFoundError(
           f"Données courantes introuvables : {current_path}"
       )

   reference_data = pd.read_csv(reference_path)
   current_data = pd.read_csv(current_path)

   print(f"Reference : {reference_data.shape}")
   print(f"Current : {current_data.shape}")

   if reference_data.empty or current_data.empty:
       raise ValueError("Un jeu de données est vide.")

   if not reference_data.columns.equals(current_data.columns):
       raise ValueError("Les colonnes sont différentes.")

   if reference_data.isna().any().any():
       raise ValueError("NaN dans les données de référence.")

   if current_data.isna().any().any():
       raise ValueError("NaN dans les données courantes.")

   print("Colonnes identiques : True")
   print("NaN reference : 0")
   print("NaN current : 0")

   report = Report(
       [
           DataDriftPreset()
       ]
   )

   snapshot = report.run(
       reference_data=reference_data,
       current_data=current_data,
   )

   snapshot.save_html(str(html_report_path))
   snapshot.save_json(str(json_report_path))

   print("HTML existe :", html_report_path.exists())
   print("JSON existe :", json_report_path.exists())

   print("Rapport Evidently généré avec succès.")
   print(f"Rapport HTML : {html_report_path}")
   print(f"Rapport JSON : {json_report_path}")


if __name__ == "__main__":

   parser = argparse.ArgumentParser(
       description="Détection du drift avec Evidently"
   )

   parser.add_argument(
       "--mode",
       choices=["reel", "simulation"],
       default="reel"
   )

   args = parser.parse_args()

   generate_drift_report(args.mode)
