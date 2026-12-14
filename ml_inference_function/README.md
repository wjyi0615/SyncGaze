# ML Inference Function

세션 피처를 받아 `predictedScore`를 돌려주는 Google Cloud Functions(Python) HTTP 함수입니다.
프론트엔드(`frontend/src/services/predictionService.ts`)와 Firestore 트리거(`functions/index.js`)가 호출하고,
이 함수가 실패하면 두 호출자 모두 자체 휴리스틱으로 대체합니다.

## 왜 바꿨나

처음 버전은 `model.pkl` 하나를 함수 폴더에 넣고 배포하는 구조였습니다. 운영해 보면 다음 질문에 답할 수 없었습니다.

| 문제 | 이전 | 지금 |
|---|---|---|
| 지금 떠 있는 모델은 어떤 데이터·코드로 학습됐나 | 알 수 없음 | `metadata.json`에 데이터 해시, git 커밋, 파라미터, 검증 지표 기록 |
| 학습과 서빙의 피처 목록이 같은가 | 두 파일에 각각 하드코딩 | 버전별 `metadata.json`의 피처 목록을 서빙이 그대로 사용 |
| 잘못된 입력이 오면 | 0.0으로 채워 예측 | 400과 실패한 필드 목록 반환, 호출자는 fallback |
| 새 모델이 이상하면 | 되돌릴 방법 없음 | `MODEL_VERSION=v1`로 재배포해 롤백 |
| 어떤 모델이 낸 점수인가 | 기록 없음 | 응답·로그·Firestore에 `modelVersion` 기록 |

## 구조

```
ml_inference_function/
  main.py              # HTTP 핸들러 (POST 예측, GET /health)
  registry.py          # 버전 해석과 모델 로딩 (해시 검증 포함)
  validation.py        # 입력 검증
  feature_rules.json   # 피처별 허용 범위. 학습과 서빙이 같이 읽는다
  models/
    CURRENT            # 기본 서빙 버전 (v1)
    v1/model.pkl
    v1/metadata.json
  release_check.py     # 배포 전 검사와 승격
  release_samples.json # 스모크 테스트용 고정 입력
  tests/
```

## API

```bash
# 예측
curl -X POST "$URL" -H 'Content-Type: application/json' -d '{"features": {
  "accuracy": 80, "mouseAccuracy": 40, "gazeAccuracy": 20, "avgReactionTime_ms": 900,
  "targetsHit": 30, "totalTargets": 40, "timePerTarget_s": 1.2}}'
# -> {"predictedScore": 30.0, "modelVersion": "v1"}

# 잘못된 입력
# -> 400 {"error": "invalid_input", "details": [{"field": "accuracy", "reason": "out of range [0, 100]"}], "modelVersion": "v1"}

# 상태
curl "$URL/health"
# -> {"status": "ok", "modelVersion": "v1", "trainedAt": "...", "gitCommit": "...", "features": [...]}
```

요청마다 한 줄짜리 JSON 로그(`severity`, `outcome`, `modelVersion`, `latencyMs`, `requestId`)를 남깁니다.
Cloud Logging에서 `jsonPayload.outcome="invalid_input"`처럼 바로 조회할 수 있습니다.

## 새 모델 배포 흐름

```bash
# 1. 학습하고 새 버전으로 등록 (기존 버전은 덮어쓸 수 없음)
python analysis/main.py --version v2

# 2. 배포 전 검사. 통과하면 CURRENT를 v2로 승격
python ml_inference_function/release_check.py v2 --promote

# 3. 배포
cd ml_inference_function
gcloud functions deploy predictScore \
  --gen2 --runtime python311 --region "$REGION" \
  --trigger-http --allow-unauthenticated \
  --entry-point predict_score --source .
```

`release_check.py`가 확인하는 것:
1. `metadata.json`과 `model.pkl` 해시가 일치하고 모든 피처에 검증 규칙이 있는지
2. 고정 입력(`release_samples.json`)에 대해 유한한 0 이상의 값을 내는지
3. 검증 MAE가 평균값 예측(baseline)보다 좋은지
4. 같은 데이터로 학습한 현재 버전보다 MAE가 10% 넘게 나빠지지 않았는지
5. 학습 단계 경고(타깃 누수 의심 등)가 없는지. 있으면 `--allow-warnings`로 명시해야만 통과

## 롤백

모델 파일은 버전별로 함께 배포되므로, 환경변수만 바꿔 재배포하면 됩니다.

```bash
gcloud functions deploy predictScore --gen2 --region "$REGION" \
  --update-env-vars MODEL_VERSION=v1 --source . --entry-point predict_score
```

존재하지 않는 버전이나 해시가 맞지 않는 모델을 지정하면 콜드 스타트에서 바로 실패해서, 잘못된 모델로 응답하는 대신 배포 단계에서 드러납니다.

## 로컬 실행과 테스트

```bash
cd ml_inference_function
pip install -r requirements-dev.txt          # Python 3.11
python -m pytest -q tests
functions-framework --target predict_score --port 8080
MODEL_VERSION=v1 functions-framework --target predict_score --port 8080
```

## 알려진 한계

- **v1에는 타깃 누수가 있습니다.** 학습 데이터 43건 모두에서 타깃 `score`와 피처 `targetsHit`이 같은 값입니다.
  그래서 검증 MAE(1.63)가 baseline(15.20)보다 지나치게 좋게 나옵니다. v1은 기존 모델과 같은 설정으로 재학습해
  예측값이 기존 `model.pkl`과 43건 전부 일치함을 확인한 버전이며, 이 경고는 `release_check.py`가 막도록 되어 있습니다.
- 학습 데이터가 43건이라 모델 성능 개선은 이번 범위가 아닙니다. 이번 작업은 모델을 안전하게 교체·추적하는 구조에 집중했습니다.
- 모델 파일을 git과 배포 패키지에 함께 둡니다. 모델이 커지거나 버전이 늘면 GCS 같은 별도 저장소로 옮기는 게 맞습니다.
- 서빙 버전 전환은 재배포가 필요합니다. 트래픽을 나눠 새 버전을 일부에만 보내는 카나리 배포는 Cloud Run 리비전 트래픽 분할로 확장할 수 있습니다.
