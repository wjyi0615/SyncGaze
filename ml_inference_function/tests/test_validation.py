import pytest

from conftest import FEATURES, VALID
from validation import load_rules, validate_payload

RULES = load_rules()


def run(features):
    return validate_payload({"features": features}, FEATURES, RULES)


def test_valid_payload_keeps_feature_order_and_reports_extra_keys():
    vector, errors, ignored = run({**VALID, "duration_s": 60})
    assert errors == []
    assert vector == [VALID[f] for f in FEATURES]
    assert ignored == ["duration_s"]


@pytest.mark.parametrize("body", [None, [], {"x": 1}, {"features": [1, 2]}])
def test_body_must_be_features_object(body):
    vector, errors, _ = validate_payload(body, FEATURES, RULES)
    assert vector == [] and errors[0]["field"] == "features"


def test_missing_and_null_are_rejected_not_zero_filled():
    payload = dict(VALID)
    del payload["accuracy"]
    payload["timePerTarget_s"] = None  # Firestore 트리거가 실제로 보낼 수 있는 값
    vector, errors, _ = run(payload)
    assert vector == []
    assert {e["field"] for e in errors} == {"accuracy", "timePerTarget_s"}


@pytest.mark.parametrize("field,value", [
    ("accuracy", 101), ("accuracy", -1), ("totalTargets", 0),  # 프론트엔드가 값이 없을 때 보내는 0
    ("avgReactionTime_ms", float("nan")), ("gazeAccuracy", "12"), ("targetsHit", True),
    ("targetsHit", 3.5),
])
def test_bad_values_are_rejected(field, value):
    _, errors, _ = run({**VALID, field: value})
    assert [e["field"] for e in errors] == [field]


def test_targets_hit_cannot_exceed_total():
    _, errors, _ = run({**VALID, "targetsHit": 41, "totalTargets": 40})
    assert errors == [{"field": "targetsHit", "reason": "greater than totalTargets"}]
