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
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

REPO_ROOT = Path(__file__).resolve().parents[1]
SERVING_DIR = REPO_ROOT / "ml_inference_function"
sys.path.insert(0, str(SERVING_DIR))

from registry import sha256_file  # noqa: E402
from validation import load_rules  # noqa: E402

DEFAULT_FEATURES = [
    "accuracy", "mouseAccuracy", "gazeAccuracy", "avgReactionTime_ms",
    "targetsHit", "totalTargets", "timePerTarget_s",
]
TARGET = "score"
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
    Xtr, Xv, ytr, yv = train_test_split(X, y, test_size=0.2, random_state=seed)
    model = RandomForestRegressor(**params).fit(Xtr, ytr)
    val_mae = float(mean_absolute_error(yv, model.predict(Xv)))
    baseline_mae = float(mean_absolute_error(yv, [ytr.mean()] * len(yv)))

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
        "split": {"test_size": 0.2, "random_state": seed, "train_rows": int(len(ytr)), "val_rows": int(len(yv))},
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
