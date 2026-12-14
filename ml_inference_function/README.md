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
    CURRENT            # 기본 서빙 버전 (v2)
    v1/                # 기존 모델 재현본 (타깃 누수 있음, 롤백 확인용으로 보관)
    v2/                # 누수 피처를 뺀 현재 모델
  release_check.py     # 배포 전 검사와 승격
  release_samples.json # 스모크 테스트용 고정 입력
  tests/
```

## API

```bash
# 예측 (모델이 쓰지 않는 필드는 무시하고 로그의 ignoredFields에 남김)
curl -X POST "$URL" -H 'Content-Type: application/json' -d '{"features": {
  "mouseAccuracy": 40, "gazeAccuracy": 20, "avgReactionTime_ms": 900}}'
# -> {"predictedScore": <number>, "modelVersion": "v2"}

# 잘못된 입력
# -> 400 {"error": "invalid_input", "details": [{"field": "gazeAccuracy", "reason": "out of range [0, 100]"}], "modelVersion": "v2"}

# 상태
curl "$URL/health"
# -> {"status": "ok", "modelVersion": "v2", "trainedAt": "...", "gitCommit": "...", "features": [...]}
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
4. 같은 데이터·같은 평가 방식으로 학습한 현재 버전보다 MAE가 10% 넘게 나빠지지 않았는지
   (현재 버전에 학습 경고가 있으면 그 MAE는 부풀려져 있으므로 비교하지 않음)
5. 학습 단계 경고(타깃 누수 의심 등)가 없는지. 있으면 `--allow-warnings`로 명시해야만 통과

## 롤백

모델 파일은 버전별로 함께 배포되므로, 환경변수만 바꿔 재배포하면 됩니다.

```bash
gcloud functions deploy predictScore --gen2 --region "$REGION" \
  --update-env-vars MODEL_VERSION=v1 --source . --entry-point predict_score   # v2 -> v1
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

## 타깃 누수와 v2

`release_check.py`를 처음 돌렸을 때 v1이 학습 경고로 막혔습니다. 확인해 보니 정답 `score`(60초 동안 맞힌 타깃 수)가
피처에서 그대로 계산되고 있었습니다.

| 피처 | 정답과의 관계 |
|---|---|
| `targetsHit` | 43건 모두 `score`와 같음 |
| `accuracy` | `targetsHit / totalTargets × 100` (오차 최대 0.002) |
| `totalTargets` | 맞힌 수 + 놓친 수 (상관계수 0.91) |
| `timePerTarget_s` | `60 / totalTargets`와 동일 |

또 데이터는 12명이 만든 43개 세션이고 3명이 32개를 차지해서, 무작위 분할로는 같은 사람이 학습과 검증에 동시에 들어갑니다.
v2는 `score`에서 계산되지 않는 3개 피처(`mouseAccuracy`, `gazeAccuracy`, `avgReactionTime_ms`)만 쓰고,
`participantLabel` 기준 GroupKFold(4) out-of-fold MAE로 평가합니다.

| 버전 | 피처 | 평가 | MAE | 기준선(평균값) |
|---|---|---|---|---|
| v1 | 7개 (누수 포함) | 무작위 holdout | 1.63 | 15.20 |
| v1 설정을 참가자 단위로 재평가 | 7개 | GroupKFold | 6.17 | 18.16 |
| **v2** | 3개 | GroupKFold | **12.67** | 18.16 |

v2의 12.67이 이 데이터에서 나올 수 있는 정직한 성능입니다.

**데이터 증강 실험 (적용하지 않음).** 학습 fold에만 가우시안 노이즈 복제본(5배)을 넣고 참가자 분할 20가지로 반복했습니다.
평균 MAE는 12.83에서 12.25로 줄었고 20번 중 16번 나았지만, 분할에 따른 흔들림(10.8~17.4)보다 훨씬 작습니다.
반대로 증강을 먼저 하고 무작위로 나누면 복제본이 검증에 섞여 MAE가 0.86까지 떨어지는 가짜 성능이 나옵니다.
같은 12명의 데이터를 흔드는 것이라 새로운 정보가 생기지 않으므로, 복잡도를 늘리지 않고 참가자를 더 모으는 쪽이 맞다고 판단했습니다.

## 알려진 한계

- **v1은 롤백 확인용으로만 남겨 둡니다.** 기존 `model.pkl`과 같은 설정으로 재학습해 43건 전부 예측값이 일치하는 재현본이지만, 위의 타깃 누수가 있습니다.
- **v2도 완전히 깨끗하지는 않습니다.** 60초 게임에서는 반응이 빠를수록 맞히는 수도 늘어나서 `avgReactionTime_ms`가 결과와 구조적으로 얽혀 있습니다.
  근본적으로는 같은 세션의 점수가 아니라 다음 세션 점수나 실제 실력 등급처럼 세션 바깥의 정답을 예측해야 하는데, 12명으로는 부족합니다.
- 기존 v1의 `model.pkl`은 scikit-learn 1.4.2로 저장됐지만 서빙은 1.5.2로 고정되어 있었습니다. 이제 메타데이터에 학습 버전을 남기고 다르면 경고 로그를 남깁니다.
- 모델 파일을 git과 배포 패키지에 함께 둡니다. 모델이 커지거나 버전이 늘면 GCS 같은 별도 저장소로 옮기는 게 맞습니다.
- 서빙 버전 전환은 재배포가 필요합니다. 트래픽을 나눠 새 버전을 일부에만 보내는 카나리 배포는 Cloud Run 리비전 트래픽 분할로 확장할 수 있습니다.
