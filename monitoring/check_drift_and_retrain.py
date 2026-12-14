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

REPORTS_DIR = PROJECT_ROOT / "reports"

REPORT_PATH = REPORTS_DIR / "reel" / "data_drift_report.json"

TRAIN_SCRIPT = PROJECT_ROOT / "models" / "train_regression.py"

LOG_PATH = REPORTS_DIR / "reel" / "drift_remediation_log.json"

LOCK_PATH = REPORTS_DIR / "remediation.lock"

# Seuil d'alerte : au moins une variable en drift.
ALERT_THRESHOLD = 0.125

# Seuil de réentraînement : 50 % des variables.
DRIFT_THRESHOLD = 0.50


def configure_mode(mode: str = "reel") -> None:
    """Configure les chemins selon le mode de monitoring."""
    global REPORT_PATH, LOG_PATH

    if mode not in ("reel", "simulation"):
        raise ValueError(f"Mode invalide : {mode}")

    REPORT_PATH = (
        REPORTS_DIR / mode / "data_drift_report.json"
    )

    LOG_PATH = (
        REPORTS_DIR / mode / "drift_remediation_log.json"
    )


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

    # Décision globale d'Evidently
    dataset_drift = drift_share >= evidently_threshold

    # Politique de monitoring du projet APD
    alert_detected = drift_share >= ALERT_THRESHOLD
    retraining_required = drift_share >= DRIFT_THRESHOLD

    if retraining_required:
        severity = "critical"
    elif alert_detected:
        severity = "warning"
    else:
        severity = "normal"

    return {
        "dataset_drift_evidently": dataset_drift,
        "drift_share": drift_share,
        "drifted_columns": drifted_columns,
        "alert_threshold": ALERT_THRESHOLD,
        "threshold": DRIFT_THRESHOLD,
        "alert_detected": alert_detected,
        "drift_detected": retraining_required,
        "retraining_required": retraining_required,
        "severity": severity,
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
       with LOG_PATH.open("r", encoding="utf-8") as file:
           existing_content = json.load(file)

       if not isinstance(existing_content, list):
           raise ValueError(
               "Historique des remediations invalide."
           )

       history = existing_content

    history.append(log_entry)

    temp_path = LOG_PATH.with_suffix(".json.tmp")

    try:
       with temp_path.open("w", encoding="utf-8") as file:
           json.dump(history, file, ensure_ascii=False, indent=2)

       temp_path.replace(LOG_PATH)

    finally:
       if temp_path.exists():
           temp_path.unlink()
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

    if not drift_information["alert_detected"]:
       save_remediation_log(
           drift_information,
           action="Aucune action",
           status="Drift non détecté",
       )
       result["status"] = "no_drift"
       return result

    if not drift_information["retraining_required"]:
       save_remediation_log(
           drift_information,
           action="Alerte monitoring",
           status="Warning",
       )
       result["status"] = "warning"
       return result

    if REPORT_PATH.parent.name != "reel":
       save_remediation_log(
           drift_information,
           action="Réentraînement interdit",
           status="Mode simulation",
       )
       result["status"] = "simulation_blocked"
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
       description="Detection du drift et remediation APD."
   )

   parser.add_argument(
       "--execute",
       action="store_true",
       help="Lance reellement le reentrainement."
   )

   parser.add_argument(
       "--mode",
       choices=["reel", "simulation"],
       default="reel",
       help="Mode de monitoring."
   )

   args = parser.parse_args()
   configure_mode(args.mode)

   result = run_remediation(execute=args.execute)

   print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
   main()
