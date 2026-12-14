"""Request validation for the inference function.

잘못된 입력을 0.0으로 채워 예측하지 않고, 무엇이 잘못됐는지 돌려준다.
호출하는 쪽(프론트엔드, Firestore 트리거)은 4xx를 받으면 이미 자체 fallback으로 넘어간다.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

RULES_PATH = Path(__file__).with_name("feature_rules.json")


def load_rules(path: Path = RULES_PATH) -> Dict[str, Dict[str, Any]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {k: v for k, v in raw.items() if not k.startswith("_")}


def _as_number(value: Any) -> float | None:
    # bool은 int의 하위 타입이라 명시적으로 거른다.
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def validate_payload(
    payload: Any,
    features: List[str],
    rules: Dict[str, Dict[str, Any]],
) -> Tuple[List[float], List[Dict[str, str]], List[str]]:
    """Return (vector in feature order, errors, ignored extra keys)."""
    if not isinstance(payload, dict) or not isinstance(payload.get("features"), dict):
        return [], [{"field": "features", "reason": "body must be JSON {\"features\": {...}}"}], []

    given = payload["features"]
    vector: List[float] = []
    errors: List[Dict[str, str]] = []

    for name in features:
        rule = rules[name]
        if given.get(name) is None:
            errors.append({"field": name, "reason": "missing"})
            continue
        number = _as_number(given[name])
        if number is None:
            errors.append({"field": name, "reason": "not a finite number"})
            continue
        if number < rule["min"] or number > rule["max"]:
            errors.append({"field": name, "reason": f"out of range [{rule['min']}, {rule['max']}]"})
            continue
        if rule.get("integer") and not number.is_integer():
            errors.append({"field": name, "reason": "must be an integer"})
            continue
        vector.append(number)

    # 필드 간 규칙: 맞힌 타깃 수는 전체 타깃 수를 넘을 수 없다.
    hit, total = given.get("targetsHit"), given.get("totalTargets")
    if (
        "targetsHit" in features
        and "totalTargets" in features
        and not errors
        and _as_number(hit) is not None
        and _as_number(total) is not None
        and hit > total
    ):
        errors.append({"field": "targetsHit", "reason": "greater than totalTargets"})

    ignored = sorted(k for k in given if k not in features)
    return (vector if not errors else []), errors, ignored
