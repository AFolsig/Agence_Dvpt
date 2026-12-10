import pytest

from monitoring import check_drift_and_retrain as remediation


@pytest.fixture(autouse=True)
def temporary_lock(monkeypatch, tmp_path):
    monkeypatch.setattr(
        remediation,
        "LOCK_PATH",
        tmp_path / "remediation.lock",
    )


def test_lock_acquisition():
    with remediation.remediation_lock() as acquired:
        assert acquired is True


def test_simultaneous_lock():
    with remediation.remediation_lock() as first:
        assert first is True

        with remediation.remediation_lock() as second:
            assert second is False


def test_lock_release():
    with remediation.remediation_lock() as acquired:
        assert acquired is True

    with remediation.remediation_lock() as acquired:
        assert acquired is True


def test_lock_release_after_exception():
    with pytest.raises(RuntimeError):
        with remediation.remediation_lock() as acquired:
            assert acquired is True
            raise RuntimeError("Erreur simulée")

    with remediation.remediation_lock() as acquired:
        assert acquired is True
