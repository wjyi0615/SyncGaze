import release_check
from conftest import make_version


def test_good_candidate_passes_and_promotion_updates_current(models):
    assert release_check.main(["v2", "--models-dir", str(models), "--promote"]) == 0
    assert (models / "CURRENT").read_text().strip() == "v2"


def test_failed_check_does_not_promote(models, tmp_path):
    make_version(models, "v3", 5.0, val_mae=9.0)  # v1(5.0)보다 80% 나쁨, 같은 데이터
    assert release_check.main(["v3", "--models-dir", str(models), "--promote"]) == 1
    assert (models / "CURRENT").read_text().strip() == "v1"


def test_regression_is_not_compared_across_different_data(models):
    make_version(models, "v3", 5.0, val_mae=9.0, data_sha="other")
    assert release_check.check("v3", models, 0.10, False) == []


def test_must_beat_mean_baseline(models):
    make_version(models, "v3", 5.0, val_mae=16.0, baseline_mae=15.0, data_sha="other")
    assert any(f.startswith("baseline") for f in release_check.check("v3", models, 0.10, False))


def test_training_warnings_block_unless_explicitly_allowed(models):
    make_version(models, "v3", 5.0, warnings=["feature 'targetsHit' is identical to target"])
    assert release_check.check("v3", models, 0.10, False)
    assert release_check.check("v3", models, 0.10, True) == []


def test_integrity_failure_is_reported(models):
    (models / "v2" / "model.pkl").write_bytes(b"tampered")
    assert release_check.check("v2", models, 0.10, False)[0].startswith("integrity")
