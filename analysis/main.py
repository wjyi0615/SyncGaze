"""Train the predictedScore model and register it as a new immutable version.

    python analysis/main.py --version v2
    python analysis/main.py --version v2 --features accuracy mouseAccuracy ...

결과는 ml_inference_function/models/<version>/ 에 model.pkl과 metadata.json으로 저장된다.
서빙 버전(models/CURRENT)은 바꾸지 않는다. 승격은 release_check.py --promote로 한다.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupKFold, KFold, cross_val_predict

REPO_ROOT = Path(__file__).resolve().parents[1]
SERVING_DIR = REPO_ROOT / "ml_inference_function"
sys.path.insert(0, str(SERVING_DIR))

from registry import sha256_file  # noqa: E402
from validation import load_rules  # noqa: E402

# score(= 맞힌 타깃 수)에서 계산되는 피처는 쓰지 않는다.
#   targetsHit == score, accuracy = targetsHit / totalTargets * 100,
#   totalTargets = 맞힌 수 + 놓친 수, timePerTarget_s = 60 / totalTargets
DEFAULT_FEATURES = ["mouseAccuracy", "gazeAccuracy", "avgReactionTime_ms"]
TARGET = "score"
GROUP_COLUMN = "participantLabel"  # 같은 사람이 학습과 검증에 동시에 들어가지 않게 나누는 기준
N_SPLITS = 4
LEAKAGE_CORR = 0.99


def git_commit() -> dict:
    def run(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()
    return {"commit": run("rev-parse", "HEAD") or None, "dirty": bool(run("status", "--porcelain", "--untracked-files=no"))}


def leakage_warnings(df: pd.DataFrame, features: list[str]) -> list[str]:
    warnings = []
    for name in features:
        if df[name].equals(df[TARGET]):
            warnings.append(f"feature '{name}' is identical to target '{TARGET}' (target leakage)")
        else:
            corr = df[name].corr(df[TARGET])
            if pd.notna(corr) and abs(corr) >= LEAKAGE_CORR:
                warnings.append(f"feature '{name}' has |corr|={abs(corr):.3f} with target '{TARGET}' (possible leakage)")
    return warnings


def train(version: str, data: Path, features: list[str], models_dir: Path, seed: int = 42) -> Path:
    rules = load_rules()
    unknown = [f for f in features if f not in rules]
    if unknown:
        raise SystemExit(f"no validation rule in feature_rules.json for: {unknown}")

    out = models_dir / version
    if out.exists():
        raise SystemExit(f"{out} already exists. Versions are immutable; pick a new version name.")

    df = pd.read_csv(data)
    missing_cols = [c for c in [*features, TARGET] if c not in df.columns]
    if missing_cols:
        raise SystemExit(f"columns missing in {data}: {missing_cols}")

    df = df.dropna(subset=[TARGET])
    n_imputed = int(df[features].isna().sum().sum())
    X = df[features].fillna(df[features].median(numeric_only=True)).to_numpy(dtype=float)
    y = df[TARGET].to_numpy(dtype=float)

    params = {"n_estimators": 400, "random_state": seed}
    # 데이터가 적어서 한 번의 holdout은 분할 운에 크게 흔들린다. 교차검증의 out-of-fold 예측으로 평가하고,
    # 그룹 열이 있으면 참가자 단위로 나눈다. 최종 모델은 전체 데이터로 학습한다.
    if GROUP_COLUMN in df.columns:
        groups = df[GROUP_COLUMN].astype(str).to_numpy()
        n_splits = min(N_SPLITS, len(set(groups)))
        cv, cv_kwargs = GroupKFold(n_splits), {"groups": groups}
        split = {"method": "GroupKFold", "n_splits": n_splits, "group_column": GROUP_COLUMN, "groups": len(set(groups))}
    else:
        cv, cv_kwargs = KFold(N_SPLITS, shuffle=True, random_state=seed), {}
        split = {"method": "KFold", "n_splits": N_SPLITS, "random_state": seed}
    oof = cross_val_predict(RandomForestRegressor(**params), X, y, cv=cv, **cv_kwargs)
    oof_base = cross_val_predict(DummyRegressor(), X, y, cv=cv, **cv_kwargs)
    val_mae = float(mean_absolute_error(y, oof))
    baseline_mae = float(mean_absolute_error(y, oof_base))
    model = RandomForestRegressor(**params).fit(X, y)

    out.mkdir(parents=True)
    joblib.dump(model, out / "model.pkl")

    git = git_commit()
    metadata = {
        "version": version,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git["commit"],
        "git_dirty": git["dirty"],
        "model_type": "sklearn.ensemble.RandomForestRegressor",
        "params": params,
        "sklearn_version": sklearn.__version__,
        "features": features,
        "target": TARGET,
        "data": {
            "path": str(data.resolve().relative_to(REPO_ROOT)) if data.resolve().is_relative_to(REPO_ROOT) else str(data),
            "sha256": sha256_file(data),
            "rows": int(len(df)),
            "imputed_values": n_imputed,
        },
        "split": split,
        "metrics": {"val_mae": round(val_mae, 4), "baseline_mae": round(baseline_mae, 4)},
        "warnings": leakage_warnings(df, features),
        "model_sha256": sha256_file(out / "model.pkl"),
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"registered {version}: val MAE {val_mae:.3f} (baseline {baseline_mae:.3f})")
    for w in metadata["warnings"]:
        print(f"WARNING: {w}")
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", required=True, help="새 버전 이름 (예: v2)")
    parser.add_argument("--data", type=Path, default=REPO_ROOT / "analysis" / "session_features_local.csv")
    parser.add_argument("--features", nargs="+", default=DEFAULT_FEATURES)
    parser.add_argument("--models-dir", type=Path, default=SERVING_DIR / "models")
    args = parser.parse_args(argv)
    train(args.version, args.data, args.features, args.models_dir)


if __name__ == "__main__":
    main()
