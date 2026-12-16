from datetime import datetime

from airflow import DAG
from airflow.operators.python import PythonOperator, BranchPythonOperator

import os
import requests

from airflow.exceptions import AirflowSkipException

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
        f"{API_URL}/remediate",
        params={"execute": True},
        headers={"X-API-Key": api_key},
        timeout=1800
    )

    if response.status_code == 409:
        raise AirflowSkipException(
            "Un entraînement ou une remédiation "
            "est déjà en cours."
        )

    response.raise_for_status()
    resultat = response.json()

    print("Résultat de la remédiation APD :", resultat)

    if resultat["status"] in (
        "already_processed",
        "no_drift",
        "warning",
    ):
        raise AirflowSkipException(
            "Aucun réentraînement nécessaire."
        )

    if resultat["status"] != "success":
        raise RuntimeError(
            f"Statut inattendu : {resultat['status']}"
        )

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

    print("Statut du drift :", resultat)

    if resultat["already_processed"]:
        print("Drift déjà traité.")
        return "aucun_reentrainement"

    if resultat["drift_detected"]:
        print("Drift détecté : remédiation nécessaire.")
        return "entrainer_modele"

    print("Aucun drift nécessitant un réentraînement.")
    return "aucun_reentrainement"


with DAG(
    dag_id="apd_mlops_pipeline",
    start_date=datetime(2026, 11, 1),
    schedule_interval=None,
    catchup=False,
    max_active_runs=1,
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
        retries=0,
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
            "Aucun réentraînement nécessaire : modèle conservé."
        ),
    )

    test_pipeline >> test_api >> collecte >> rapport_drift >> decision_drift

    decision_drift >> [entrainement, aucun_reentrainement]
