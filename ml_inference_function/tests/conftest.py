import json
import sys
from pathlib import Path

import joblib
import pytest
from sklearn.dummy import DummyRegressor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import registry  # noqa: E402

FEATURES = [
    "accuracy", "mouseAccuracy", "gazeAccuracy", "avgReactionTime_ms",
    "targetsHit", "totalTargets", "timePerTarget_s",
]

VALID = {
    "accuracy": 80.0, "mouseAccuracy": 40.0, "gazeAccuracy": 20.0,
    "avgReactionTime_ms": 900.0, "targetsHit": 30, "totalTargets": 40, "timePerTarget_s": 1.2,
}


def make_version(base: Path, version: str, constant: float, *, val_mae=5.0, baseline_mae=15.0,
                 data_sha="same", warnings=None, features=None, split=None) -> Path:
    """상수를 예측하는 작은 모델로 버전 폴더를 만든다."""
    features = features or FEATURES
    model = DummyRegressor(strategy="constant", constant=constant).fit([[0.0] * len(features)], [constant])
    out = base / version
    out.mkdir(parents=True)
    joblib.dump(model, out / "model.pkl")
    meta = {
        "version": version, "features": features, "created_at": "2026-12-14T00:00:00+00:00",
        "git_commit": "test", "sklearn_version": "test",
        "data": {"sha256": data_sha}, "warnings": warnings or [], "split": split or {"method": "holdout"},
        "metrics": {"val_mae": val_mae, "baseline_mae": baseline_mae},
        "model_sha256": registry.sha256_file(out / "model.pkl"),
    }
    (out / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    return out


@pytest.fixture
def models(tmp_path):
    base = tmp_path / "models"
    make_version(base, "v1", 10.0)
    make_version(base, "v2", 20.0)
    (base / "CURRENT").write_text("v1\n", encoding="utf-8")
    return base
