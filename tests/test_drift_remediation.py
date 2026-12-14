import subprocess
from unittest.mock import Mock

import pytest

from monitoring import check_drift_and_retrain as m


@pytest.fixture
def setup_remediation(monkeypatch, tmp_path):

    monkeypatch.setattr(m, "REPORTS_DIR", tmp_path)

    monkeypatch.setattr(
        m, "LOCK_PATH", tmp_path / "remediation.lock"
    )

    monkeypatch.setattr(
        m, "REPORT_PATH",
        tmp_path / "reel" / "data_drift_report.json"
    )

    monkeypatch.setattr(
        m, "LOG_PATH",
        tmp_path / "reel" / "drift_remediation_log.json"
    )

    info = {
        "dataset_drift_evidently": True,
        "drift_share": 0.75,
        "drifted_columns": 6,
        "alert_threshold": 0.125,
        "threshold": 0.5,
        "alert_detected": True,
        "drift_detected": True,
        "retraining_required": True,
        "severity": "critical",
    }

    monkeypatch.setattr(
        m, "load_drift_report", Mock(return_value={})
    )

    monkeypatch.setattr(
        m,
        "extract_drift_information",
        Mock(return_value=info),
    )

    monkeypatch.setattr(
        m,
        "report_already_processed",
        Mock(return_value=False),
    )

    monkeypatch.setattr(
        m, "save_remediation_log", Mock()
    )

    monkeypatch.setattr(
        m, "launch_retraining", Mock()
    )

    return info


def test_no_drift(setup_remediation):

    setup_remediation.update({
        "drift_share": 0.0,
        "drifted_columns": 0,
        "dataset_drift_evidently": False,
        "alert_detected": False,
        "drift_detected": False,
        "retraining_required": False,
        "severity": "normal",
    })

    result = m.run_remediation(execute=True)

    assert result["status"] == "no_drift"
    assert result["retrained"] is False
    m.launch_retraining.assert_not_called()


def test_warning(setup_remediation):

    setup_remediation.update({
        "drift_share": 0.125,
        "drifted_columns": 1,
        "dataset_drift_evidently": False,
        "alert_detected": True,
        "drift_detected": False,
        "retraining_required": False,
        "severity": "warning",
    })

    result = m.run_remediation(execute=True)

    assert result["status"] == "warning"
    assert result["retrained"] is False
    m.launch_retraining.assert_not_called()


def test_simulation_blocked(setup_remediation):

    m.configure_mode("simulation")

    result = m.run_remediation(execute=True)

    assert result["status"] == "simulation_blocked"
    assert result["retrained"] is False
    m.launch_retraining.assert_not_called()


def test_already_processed(setup_remediation):

    m.report_already_processed.return_value = True

    result = m.run_remediation(execute=True)

    assert result["status"] == "already_processed"
    assert result["already_processed"] is True
    assert result["retrained"] is False
    m.launch_retraining.assert_not_called()


def test_dry_run(setup_remediation):

    result = m.run_remediation(execute=False)

    assert result["status"] == "simulation"
    assert result["retrained"] is False
    m.launch_retraining.assert_not_called()


def test_retraining_success(setup_remediation):

    result = m.run_remediation(execute=True)

    assert result["status"] == "success"
    assert result["retrained"] is True

    m.launch_retraining.assert_called_once()

    m.save_remediation_log.assert_called_once_with(
        setup_remediation,
        action="Réentraînement exécuté",
        status="Succès",
    )


def test_retraining_failure(setup_remediation):

    m.launch_retraining.side_effect = (
        subprocess.CalledProcessError(
            1, "train_regression"
        )
    )

    with pytest.raises(subprocess.CalledProcessError):
        m.run_remediation(execute=True)

    m.launch_retraining.assert_called_once()

    log = m.save_remediation_log.call_args

    assert log.kwargs["action"] == "Réentraînement exécuté"
    assert log.kwargs["status"].startswith("Échec")
