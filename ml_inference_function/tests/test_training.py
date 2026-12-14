import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import registry
from validation import load_rules

REPO_ROOT = Path(__file__).resolve().parents[2]
# analysis/main.py는 서빙 함수의 main.py와 이름이 같아서 별도 이름으로 불러온다.
_spec = importlib.util.spec_from_file_location("training_main", REPO_ROOT / "analysis" / "main.py")
training = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(training)

FEATURES = ["accuracy", "mouseAccuracy", "avgReactionTime_ms", "totalTargets"]


@pytest.fixture
def csv(tmp_path):
    rng = np.random.default_rng(0)
    n = 40
    df = pd.DataFrame({
        "accuracy": rng.uniform(30, 99, n), "mouseAccuracy": rng.uniform(20, 60, n),
        "avgReactionTime_ms": rng.uniform(700, 1400, n), "totalTargets": rng.integers(36, 71, n),
    })
    df["score"] = (df["accuracy"] * 0.5 + rng.normal(0, 2, n)).round()
    df["targetsHit"] = df["score"]  # 누수 피처
    df["participantLabel"] = [f"p{i % 8}" for i in range(n)]
    path = tmp_path / "features.csv"
    df.to_csv(path, index=False)
    return path


def test_training_registers_loadable_version_with_metadata(csv, tmp_path):
    out = training.train("v1", csv, FEATURES, tmp_path / "models")
    meta = json.loads((out / "metadata.json").read_text())
    assert meta["features"] == FEATURES
    assert meta["data"]["sha256"] == registry.sha256_file(csv)
    assert meta["warnings"] == []
    assert registry.load("v1", tmp_path / "models", load_rules()).version == "v1"


def test_versions_are_immutable(csv, tmp_path):
    training.train("v1", csv, FEATURES, tmp_path / "models")
    with pytest.raises(SystemExit, match="immutable"):
        training.train("v1", csv, FEATURES, tmp_path / "models")


def test_identical_feature_and_target_is_flagged(csv, tmp_path):
    out = training.train("v1", csv, [*FEATURES, "targetsHit"], tmp_path / "models")
    assert "target leakage" in json.loads((out / "metadata.json").read_text())["warnings"][0]


def test_feature_without_rule_is_refused(csv, tmp_path):
    with pytest.raises(SystemExit, match="no validation rule"):
        training.train("v1", csv, ["accuracy", "score"], tmp_path / "models")


def test_grouped_cv_is_used_when_participants_exist(csv, tmp_path):
    out = training.train("v1", csv, FEATURES, tmp_path / "models")
    split = json.loads((out / "metadata.json").read_text())["split"]
    assert split == {"method": "GroupKFold", "n_splits": 4, "group_column": "participantLabel", "groups": 8}


def test_plain_kfold_without_group_column(csv, tmp_path):
    df = pd.read_csv(csv).drop(columns=["participantLabel"])
    df.to_csv(csv, index=False)
    out = training.train("v1", csv, FEATURES, tmp_path / "models")
    assert json.loads((out / "metadata.json").read_text())["split"]["method"] == "KFold"


def test_default_features_exclude_score_derived_columns():
    assert not {"targetsHit", "accuracy", "totalTargets", "timePerTarget_s"} & set(training.DEFAULT_FEATURES)
