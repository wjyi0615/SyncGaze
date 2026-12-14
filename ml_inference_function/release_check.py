"""Pre-release checks for a registered model version, with optional promotion.

    python ml_inference_function/release_check.py v2              # 검사만
    python ml_inference_function/release_check.py v2 --promote    # 통과하면 models/CURRENT를 v2로

검사 항목
1. 무결성: metadata와 model.pkl 해시 일치, 모든 피처에 검증 규칙 존재 (registry.load)
2. 스모크 테스트: release_samples.json의 고정 입력이 검증을 통과하고, 예측값이 유한한 0 이상 값
3. 기준선: 검증 MAE가 평균값 예측(baseline)보다 좋아야 함
4. 회귀: 같은 데이터·같은 평가 방식으로 학습한 현재 버전보다 MAE가 --max-regression 이상 나빠지면 실패
   (현재 버전에 학습 경고가 있으면 그 MAE는 믿을 수 없으므로 비교하지 않음)
5. 학습 경고(타깃 누수 의심 등): 있으면 실패, --allow-warnings로 명시적으로만 통과
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import registry  # noqa: E402
from validation import load_rules, validate_payload  # noqa: E402

SAMPLES_PATH = HERE / "release_samples.json"


def check(version: str, base: Path, max_regression: float, allow_warnings: bool) -> list[str]:
    rules = load_rules()
    failures: list[str] = []

    try:
        candidate = registry.load(version, base, rules)
    except registry.RegistryError as exc:
        return [f"integrity: {exc}"]
    meta = candidate.metadata
    print(f"candidate {version}: features={candidate.features} metrics={meta['metrics']}")

    samples = json.loads(SAMPLES_PATH.read_text(encoding="utf-8"))
    for i, sample in enumerate(samples):
        vector, errors, _ = validate_payload({"features": sample}, candidate.features, rules)
        if errors:
            failures.append(f"smoke: sample #{i} rejected by validation: {errors}")
            continue
        value = float(candidate.model.predict([vector])[0])
        if not math.isfinite(value) or value < 0:
            failures.append(f"smoke: sample #{i} predicted {value}")

    metrics = meta["metrics"]
    if metrics["val_mae"] >= metrics["baseline_mae"]:
        failures.append(f"baseline: val MAE {metrics['val_mae']} does not beat mean baseline {metrics['baseline_mae']}")

    current_file = base / "CURRENT"
    if current_file.exists():
        current_version = current_file.read_text(encoding="utf-8").strip()
        if current_version != version:
            current = json.loads((base / current_version / "metadata.json").read_text(encoding="utf-8"))
            if current["data"]["sha256"] != meta["data"]["sha256"]:
                print(f"note: {version} and current {current_version} were trained on different data; MAE not compared")
            elif current.get("split", {}).get("method") != meta.get("split", {}).get("method"):
                print(f"note: {version} and current {current_version} were evaluated differently; MAE not compared")
            elif current.get("warnings"):
                # 누수 의심 모델의 MAE는 부풀려져 있어서 기준으로 쓰면 정상 모델이 오히려 떨어진다.
                print(f"note: current {current_version} has training warnings; its MAE is not a valid reference")
            else:
                limit = current["metrics"]["val_mae"] * (1 + max_regression)
                if metrics["val_mae"] > limit:
                    failures.append(
                        f"regression: val MAE {metrics['val_mae']} > {limit:.4f} "
                        f"(current {current_version} {current['metrics']['val_mae']} + {max_regression:.0%})"
                    )

    for warning in meta.get("warnings", []):
        if allow_warnings:
            print(f"WARNING (allowed): {warning}")
        else:
            failures.append(f"training warning: {warning}")
    return failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("version")
    parser.add_argument("--models-dir", type=Path, default=HERE / "models")
    parser.add_argument("--max-regression", type=float, default=0.10)
    parser.add_argument("--allow-warnings", action="store_true")
    parser.add_argument("--promote", action="store_true", help="통과하면 models/CURRENT를 이 버전으로 바꾼다")
    args = parser.parse_args(argv)

    failures = check(args.version, args.models_dir, args.max_regression, args.allow_warnings)
    if failures:
        print("RELEASE CHECK FAILED")
        for f in failures:
            print(f"  - {f}")
        return 1

    print(f"RELEASE CHECK PASSED: {args.version}")
    if args.promote:
        current_file = args.models_dir / "CURRENT"
        previous = current_file.read_text(encoding="utf-8").strip() if current_file.exists() else None
        current_file.write_text(args.version + "\n", encoding="utf-8")
        print(f"promoted: CURRENT {previous} -> {args.version}")
        if previous:
            print(f"rollback: deploy with MODEL_VERSION={previous}, or write '{previous}' to models/CURRENT")
    return 0


if __name__ == "__main__":
    sys.exit(main())
