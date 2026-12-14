import pytest

import registry
from conftest import make_version
from validation import load_rules

RULES = load_rules()


def test_env_overrides_current(models):
    assert registry.resolve_version({}, base=models) == "v1"
    assert registry.resolve_version({"MODEL_VERSION": "v2"}, base=models) == "v2"


def test_missing_current_without_env_fails(tmp_path):
    with pytest.raises(registry.RegistryError):
        registry.resolve_version({}, base=tmp_path)


def test_load_returns_the_requested_version(models):
    loaded = registry.load("v2", models, RULES)
    assert loaded.version == "v2"
    assert loaded.model.predict([[0] * 7])[0] == 20.0


def test_unknown_version_lists_available(models):
    with pytest.raises(registry.RegistryError, match=r"available: \['v1', 'v2'\]"):
        registry.load("v9", models, RULES)


def test_tampered_model_file_is_refused(models):
    (models / "v1" / "model.pkl").write_bytes(b"not the model in metadata")
    with pytest.raises(registry.RegistryError, match="hash mismatch"):
        registry.load("v1", models, RULES)


def test_feature_without_validation_rule_is_refused(tmp_path):
    make_version(tmp_path, "v1", 1.0, features=["accuracy", "secretFeature"])
    with pytest.raises(registry.RegistryError, match="secretFeature"):
        registry.load("v1", tmp_path, RULES)


def test_repository_current_version_loads():
    """레포에 커밋된 CURRENT 버전이 실제로 불러와지는지 (배포 전 최소 확인)."""
    base = registry.DEFAULT_MODELS_DIR
    loaded = registry.load(registry.resolve_version({}, base=base), base, RULES)
    assert loaded.features
