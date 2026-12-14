"""HTTP inference function for predictedScore (Google Cloud Functions, Python).

POST /        {"features": {...}} -> {"predictedScore": <number>, "modelVersion": "v1"}
GET  /health  -> {"status": "ok", "modelVersion": "v1", ...}

- 서빙 버전: 환경변수 MODEL_VERSION, 없으면 models/CURRENT
- 입력 검증 실패: 400과 실패한 필드 목록 (0.0으로 채워 예측하지 않음)
- 로그: 요청마다 한 줄짜리 JSON (Cloud Logging이 severity와 필드를 그대로 인식)
"""

from __future__ import annotations

import json
import sys
import time
import uuid
from typing import Any, Dict

import functions_framework
import sklearn
from flask import Request, jsonify

import registry
from validation import load_rules, validate_payload

RULES = load_rules()


def log(severity: str, message: str, **fields: Any) -> None:
    print(json.dumps({"severity": severity, "message": message, **fields}, ensure_ascii=False), file=sys.stdout, flush=True)


def _load_active() -> registry.LoadedModel:
    base = registry.models_dir()
    version = registry.resolve_version(base=base)
    loaded = registry.load(version, base, RULES)
    trained_with = loaded.metadata.get("sklearn_version")
    if trained_with and trained_with != sklearn.__version__:
        log("WARNING", "sklearn version differs from training", modelVersion=version,
            trainedWith=trained_with, servingWith=sklearn.__version__)
    log("INFO", "model loaded", modelVersion=version, features=loaded.features)
    return loaded


# 콜드 스타트에서 한 번만 불러온다. 실패하면 함수가 뜨지 않아 배포 단계에서 바로 드러난다.
ACTIVE = _load_active()


def _request_id(request: Request) -> str:
    trace = request.headers.get("X-Cloud-Trace-Context", "")
    return trace.split("/")[0] or uuid.uuid4().hex


def _health() -> Any:
    meta: Dict[str, Any] = ACTIVE.metadata
    return jsonify({
        "status": "ok",
        "modelVersion": ACTIVE.version,
        "trainedAt": meta.get("created_at"),
        "gitCommit": meta.get("git_commit"),
        "features": ACTIVE.features,
    })


@functions_framework.http
def predict_score(request: Request):
    if request.method == "GET" and request.path.rstrip("/").endswith("/health"):
        return _health()
    if request.method != "POST":
        return jsonify({"error": "method_not_allowed"}), 405

    started = time.perf_counter()
    rid = _request_id(request)
    base = {"requestId": rid, "modelVersion": ACTIVE.version}

    vector, errors, ignored = validate_payload(request.get_json(silent=True), ACTIVE.features, RULES)
    if errors:
        log("WARNING", "invalid input", outcome="invalid_input", errors=errors,
            latencyMs=round((time.perf_counter() - started) * 1000, 2), **base)
        return jsonify({"error": "invalid_input", "details": errors, "modelVersion": ACTIVE.version}), 400

    try:
        predicted = float(ACTIVE.model.predict([vector])[0])
    except Exception as exc:  # 모델 내부 오류는 호출자 fallback으로 넘긴다.
        log("ERROR", "prediction failed", outcome="model_error", error=repr(exc), **base)
        return jsonify({"error": "model_error", "modelVersion": ACTIVE.version}), 500

    log("INFO", "prediction", outcome="ok", predictedScore=predicted, ignoredFields=ignored,
        latencyMs=round((time.perf_counter() - started) * 1000, 2), **base)
    return jsonify({"predictedScore": predicted, "modelVersion": ACTIVE.version})


# 로컬 실행: functions-framework --target predict_score --port 8080
