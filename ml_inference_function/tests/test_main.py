import importlib
import json

import flask
import pytest

from conftest import VALID


@pytest.fixture
def load_main(models, monkeypatch):
    """MODEL_VERSION을 바꿔 가며 콜드 스타트를 흉내 낸다."""
    def _load(version=None):
        monkeypatch.setenv("MODELS_DIR", str(models))
        if version:
            monkeypatch.setenv("MODEL_VERSION", version)
        else:
            monkeypatch.delenv("MODEL_VERSION", raising=False)
        import main
        return importlib.reload(main)
    return _load


def call(main, method="POST", path="/", body=None):
    app = flask.Flask(__name__)
    with app.test_request_context(path, method=method, json=body):
        rv = main.predict_score(flask.request)
        resp = app.make_response(rv)
        return resp.status_code, resp.get_json()


def test_predicts_with_current_version_and_reports_it(load_main):
    status, body = call(load_main(), body={"features": VALID})
    assert status == 200
    assert body == {"predictedScore": 10.0, "modelVersion": "v1"}


def test_model_version_env_switches_and_rolls_back(load_main):
    assert call(load_main("v2"), body={"features": VALID})[1] == {"predictedScore": 20.0, "modelVersion": "v2"}
    assert call(load_main("v1"), body={"features": VALID})[1] == {"predictedScore": 10.0, "modelVersion": "v1"}


def test_invalid_input_returns_400_with_details(load_main, capsys):
    main = load_main()
    capsys.readouterr()
    status, body = call(main, body={"features": {**VALID, "accuracy": 150}})
    assert status == 400
    assert body["error"] == "invalid_input"
    assert body["details"][0]["field"] == "accuracy"
    log = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert log["severity"] == "WARNING" and log["outcome"] == "invalid_input"


def test_success_is_logged_as_one_json_line(load_main, capsys):
    main = load_main()
    capsys.readouterr()
    call(main, body={"features": VALID})
    log = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert log["outcome"] == "ok" and log["modelVersion"] == "v1" and "latencyMs" in log


def test_health_reports_active_version(load_main):
    status, body = call(load_main("v2"), method="GET", path="/health")
    assert status == 200 and body["modelVersion"] == "v2" and body["status"] == "ok"


def test_other_methods_are_rejected(load_main):
    assert call(load_main(), method="PUT")[0] == 405


def test_unknown_version_fails_at_startup(load_main):
    import registry
    with pytest.raises(registry.RegistryError):
        load_main("v9")
