from datetime import datetime

from airflow import DAG
from airflow.operators.python import PythonOperator, BranchPythonOperator

import os
import requests

API_URL = "http://host.docker.internal:8000"


def verifier_api():
    response = requests.get(
        f"{API_URL}/health",
        timeout=10
    )
    response.raise_for_status()
    print("FastAPI accessible :", response.status_code)

def verifier_pipeline():
    print("Pipeline MLOps APD : Airflow fonctionne !")

def collecter_donnees():
    api_key = os.environ["API_KEY"]

    response = requests.post(
        f"{API_URL}/collect",
        headers={"X-API-Key": api_key},
        timeout=120
    )

    response.raise_for_status()
    print("Collecte APD terminée :", response.json())

def entrainer_modele():
    api_key = os.environ["API_KEY"]

    response = requests.post(
        f"{API_URL}/train",
        headers={"X-API-Key": api_key},
        timeout=1800
    )

    response.raise_for_status()
    print("Entraînement APD terminé :", response.json())

def generer_rapport_drift():
    api_key = os.environ["API_KEY"]

    response = requests.post(
        f"{API_URL}/drift-report",
        headers={"X-API-Key": api_key},
        timeout=300
    )

    response.raise_for_status()
    print("Rapport Evidently généré :", response.json())

def verifier_drift():
    api_key = os.environ["API_KEY"]

    response = requests.get(
        f"{API_URL}/drift-status",
        headers={"X-API-Key": api_key},
        timeout=30
    )

    response.raise_for_status()
    resultat = response.json()

    if resultat["drift_detected"]:
        print("Drift détecté : réentraînement nécessaire.")
        return "entrainer_modele"

    print("Aucun drift nécessitant un réentraînement.")
    return "aucun_reentrainement"


with DAG(
    dag_id="apd_mlops_pipeline",
    start_date=datetime(2026, 11, 1),
    schedule_interval=None,
    catchup=False,
    tags=["APD", "MLOps"],
) as dag:

    test_pipeline = PythonOperator(
        task_id="verifier_pipeline",
        python_callable=verifier_pipeline,
    )
    test_api = PythonOperator(
        task_id="verifier_api",
        python_callable=verifier_api,
    )
    collecte = PythonOperator(
        task_id="collecter_donnees",
        python_callable=collecter_donnees,
    )
    entrainement = PythonOperator(
        task_id="entrainer_modele",
        python_callable=entrainer_modele,
    )
    rapport_drift = PythonOperator(
        task_id="generer_rapport_drift",
        python_callable=generer_rapport_drift,
    )
    decision_drift = BranchPythonOperator(
        task_id="verifier_drift",
        python_callable=verifier_drift,
    )
    aucun_reentrainement = PythonOperator(
        task_id="aucun_reentrainement",
        python_callable=lambda: print(
            "Aucun drift détecté : modèle conservé."
        ),
    )

    test_pipeline >> test_api >> collecte >> rapport_drift >> decision_drift

    decision_drift >> [entrainement, aucun_reentrainement]
