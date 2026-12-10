import fcntl
from contextlib import contextmanager
import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]

REPORT_PATH = PROJECT_ROOT / "reports" / "data_drift_report.json"
TRAIN_SCRIPT = PROJECT_ROOT / "models" / "train_regression.py"
LOG_PATH = PROJECT_ROOT / "reports" / "drift_remediation_log.json"
LOCK_PATH = PROJECT_ROOT / "reports" / "remediation.lock"

# Le rapport affiche environ 5,71 % de colonnes en drift.
# Un seuil de 5 % permet donc de déclencher la remédiation.
DRIFT_THRESHOLD = 0.05
@contextmanager
def remediation_lock():
    """Empêche les remédiations simultanées."""
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)

    with LOCK_PATH.open("a+") as lock_file:
        try:
            fcntl.flock(
                lock_file.fileno(),
                fcntl.LOCK_EX | fcntl.LOCK_NB
            )
        except BlockingIOError:
            yield False
            return

        try:
            yield True
        finally:
            fcntl.flock(
                lock_file.fileno(),
                fcntl.LOCK_UN
            )

def get_report_hash() -> str:
    """Calcule une empreinte SHA-256 du rapport Evidently."""
    return hashlib.sha256(REPORT_PATH.read_bytes()).hexdigest()


def search_values(data: Any, searched_keys: set[str]) -> list[Any]:
    """Recherche récursivement certaines clés dans un dictionnaire JSON."""
    values = []

    if isinstance(data, dict):
        for key, value in data.items():
            normalized_key = key.lower()

            if normalized_key in searched_keys:
                values.append(value)

            values.extend(search_values(value, searched_keys))

    elif isinstance(data, list):
        for item in data:
            values.extend(search_values(item, searched_keys))

    return values


def load_drift_report() -> dict:
    """Charge le rapport JSON généré par Evidently."""
    if not REPORT_PATH.exists():
        raise FileNotFoundError(
            f"Rapport Evidently introuvable : {REPORT_PATH}\n"
            "Exécutez d'abord : python monitoring/drift_report.py"
        )

    with REPORT_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def extract_drift_information(report: dict) -> dict:
    """Extrait les informations principales du rapport Evidently."""

    drift_share = 0.0
    drifted_columns = 0
    evidently_threshold = 0.5

    metrics = report.get("metrics", [])

    for metric in metrics:
        metric_name = str(metric.get("metric_name", ""))

        if metric_name.startswith("DriftedColumnsCount"):
            value = metric.get("value", {})
            config = metric.get("config", {})

            if isinstance(value, dict):
                drifted_columns = int(value.get("count", 0) or 0)
                drift_share = float(value.get("share", 0.0) or 0.0)

            if isinstance(config, dict):
                evidently_threshold = float(
                    config.get("drift_share", 0.5) or 0.5
                )

            break

    # Décision globale d'Evidently :
    # drift si la part de colonnes affectées dépasse son seuil.
    dataset_drift = drift_share >= evidently_threshold

    # Règle personnalisée du projet :
    # remédiation dès que la part des colonnes en drift atteint 5 %.
    custom_drift_detected = drift_share >= DRIFT_THRESHOLD

    drift_detected = dataset_drift or custom_drift_detected

    return {
        "dataset_drift_evidently": dataset_drift,
        "drift_share": drift_share,
        "drifted_columns": drifted_columns,
        "threshold": DRIFT_THRESHOLD,
        "drift_detected": drift_detected,
    }


def save_remediation_log(
    drift_information: dict,
    action: str,
    status: str,
) -> None:
    """Enregistre l’historique de la détection et de la remédiation."""

    log_entry = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "report": str(REPORT_PATH),
        "report_hash": get_report_hash(),
        "drift_information": drift_information,
        "action": action,
        "status": status,
    }

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    history = []

    if LOG_PATH.exists():
        try:
            with LOG_PATH.open("r", encoding="utf-8") as file:
                existing_content = json.load(file)

            if isinstance(existing_content, list):
                history = existing_content
        except (json.JSONDecodeError, OSError):
            history = []

    history.append(log_entry)

    with LOG_PATH.open("w", encoding="utf-8") as file:
        json.dump(history, file, ensure_ascii=False, indent=2)
def report_already_processed() -> bool:
    """Vérifie si ce rapport a déjà déclenché un entraînement réussi."""

    if not LOG_PATH.exists():
        return False

    with LOG_PATH.open("r", encoding="utf-8") as file:
        history = json.load(file)

    if not isinstance(history, list):
        raise ValueError("Historique des remédiations invalide.")

    current_hash = get_report_hash()

    return any(
        entry.get("report_hash") == current_hash
        and entry.get("action") == "Réentraînement exécuté"
        and entry.get("status") == "Succès"
        for entry in history
        if isinstance(entry, dict)
    )

def launch_retraining() -> None:
    """Lance le script existant d’entraînement du modèle."""

    if not TRAIN_SCRIPT.exists():
        raise FileNotFoundError(
            f"Script d'entraînement introuvable : {TRAIN_SCRIPT}"
        )

    print("\n🔄 Lancement du réentraînement du modèle...")

    subprocess.run(
        [sys.executable, "-m", "models.train_regression"],
        cwd=PROJECT_ROOT,
        check=True,
    )

    print("✅ Réentraînement terminé avec succès.")


def _run_remediation_unlocked(execute: bool = False) -> dict:
    report = load_drift_report()
    drift_information = extract_drift_information(report)

    result = {
        **drift_information,
        "execute": execute,
        "already_processed": report_already_processed(),
        "retrained": False,
    }

    if not drift_information["drift_detected"]:
        save_remediation_log(
            drift_information,
            action="Aucune action",
            status="Drift non détecté",
        )
        result["status"] = "no_drift"
        return result

    if result["already_processed"]:
        result["status"] = "already_processed"
        return result

    if not execute:
        save_remediation_log(
            drift_information,
            action="Réentraînement simulé",
            status="Drift détecté",
        )
        result["status"] = "simulation"
        return result

    try:
        launch_retraining()

        save_remediation_log(
            drift_information,
            action="Réentraînement exécuté",
            status="Succès",
        )

        result["retrained"] = True
        result["status"] = "success"
        return result

    except (FileNotFoundError, subprocess.CalledProcessError) as error:
        save_remediation_log(
            drift_information,
            action="Réentraînement exécuté",
            status=f"Échec : {error}",
        )
        raise

def run_remediation(execute: bool = False) -> dict:
    with remediation_lock() as acquired:
        if not acquired:
            return {
                "execute": execute,
                "retrained": False,
                "status": "locked",
                "message": "Une remédiation est déjà en cours.",
            }

        return _run_remediation_unlocked(execute=execute)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Détection du drift et remédiation du modèle APD."
    )

    parser.add_argument(
        "--execute",
        action="store_true",
        help="Lance réellement le réentraînement si un drift est détecté.",
    )

    args = parser.parse_args()

    result = run_remediation(execute=args.execute)

    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
