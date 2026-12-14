import hashlib
import json
from datetime import datetime

import pytest

from monitoring import check_drift_and_retrain as remediation


@pytest.fixture(autouse=True)
def temporary_files(monkeypatch, tmp_path):
    report_path = tmp_path / "data_drift_report.json"
    log_path = tmp_path / "drift_remediation_log.json"

    report_path.write_text(
        '{"drift_share": 0.75}',
        encoding="utf-8",
    )

    monkeypatch.setattr(
        remediation, "REPORT_PATH", report_path
    )
    monkeypatch.setattr(
        remediation, "LOG_PATH", log_path
    )


@pytest.fixture
def info():
    return {
        "dataset_drift_evidently": True,
        "drift_share": 0.75,
        "drifted_columns": 6,
        "alert_threshold": 0.125,
        "threshold": 0.50,
        "alert_detected": True,
        "drift_detected": True,
        "retraining_required": True,
        "severity": "critical",
    }


def read_history():
    return json.loads(
        remediation.LOG_PATH.read_text(
            encoding="utf-8"
        )
    )


def test_log_creation(info):
    remediation.save_remediation_log(
        info, "Test", "OK"
    )

    assert remediation.LOG_PATH.exists()

    history = read_history()

    assert len(history) == 1
    assert history[0]["action"] == "Test"
    assert history[0]["status"] == "OK"
    assert history[0]["drift_information"] == info
    assert history[0]["report"] == str(
        remediation.REPORT_PATH
    )

    datetime.fromisoformat(history[0]["timestamp"])


def test_report_hash():
    expected = hashlib.sha256(
        remediation.REPORT_PATH.read_bytes()
    ).hexdigest()

    assert remediation.get_report_hash() == expected


def test_history_preserved(info):
    remediation.save_remediation_log(
        info, "Test 1", "OK"
    )

    first_entry = read_history()[0]

    remediation.save_remediation_log(
        info, "Test 2", "OK"
    )

    history = read_history()

    assert len(history) == 2
    assert history[0] == first_entry
    assert history[1]["action"] == "Test 2"


def test_atomic_write(info, monkeypatch):
    remediation.save_remediation_log(
        info, "Test 1", "OK"
    )

    original = remediation.LOG_PATH.read_bytes()

    def failed_dump(data, file, **kwargs):
        file.write('{"incomplet":')
        raise OSError("Erreur simulee")

    monkeypatch.setattr(
        remediation.json, "dump", failed_dump
    )

    with pytest.raises(OSError):
        remediation.save_remediation_log(
            info, "Test 2", "OK"
        )

    assert remediation.LOG_PATH.read_bytes() == original

    temp_path = remediation.LOG_PATH.with_suffix(
        ".json.tmp"
    )

    assert not temp_path.exists()


def test_corrupted_json_protected(info):
    remediation.LOG_PATH.write_text(
        '{"incomplet":',
        encoding="utf-8",
    )

    original = remediation.LOG_PATH.read_bytes()

    with pytest.raises(json.JSONDecodeError):
        remediation.save_remediation_log(
            info, "Test", "OK"
        )

    assert remediation.LOG_PATH.read_bytes() == original


def test_invalid_structure_protected(info):
    remediation.LOG_PATH.write_text(
        '{"historique": []}',
        encoding="utf-8",
    )

    original = remediation.LOG_PATH.read_bytes()

    with pytest.raises(ValueError):
        remediation.save_remediation_log(
            info, "Test", "OK"
        )

    assert remediation.LOG_PATH.read_bytes() == original


def test_missing_log():
    assert remediation.report_already_processed() is False


def test_simulation_not_processed(info):
    remediation.save_remediation_log(
        info,
        "Réentraînement simulé",
        "Drift détecté",
    )

    assert remediation.report_already_processed() is False


def test_failed_retraining_not_processed(info):
    remediation.save_remediation_log(
        info,
        "Réentraînement exécuté",
        "Échec : erreur simulée",
    )

    assert remediation.report_already_processed() is False


def test_successful_retraining_processed(info):
    remediation.save_remediation_log(
        info,
        "Réentraînement exécuté",
        "Succès",
    )

    assert remediation.report_already_processed() is True


def test_different_report_not_processed(info):
    remediation.save_remediation_log(
        info,
        "Réentraînement exécuté",
        "Succès",
    )

    remediation.REPORT_PATH.write_text(
        '{"drift_share": 0.90}',
        encoding="utf-8",
    )

    assert remediation.report_already_processed() is False


def test_invalid_history_detection():
    remediation.LOG_PATH.write_text(
        '{"historique": []}',
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        remediation.report_already_processed()


def test_corrupted_history_detection():
    remediation.LOG_PATH.write_text(
        '{"incomplet":',
        encoding="utf-8",
    )

    with pytest.raises(json.JSONDecodeError):
        remediation.report_already_processed()
