# SyncGaze

**시선과 마우스 움직임을 함께 분석하는 FPS 게임 에임 코칭 서비스**

웹캠으로 추적한 시선과 마우스 기록으로 훈련 결과를 분석하고, 점수 예측과 AI 코칭 리포트를 보여 줍니다.
이 레포는 팀 프로젝트 [papercd/SyncGaze](https://github.com/papercd/SyncGaze)의 포크이며, 팀 프로젝트가 끝난 뒤 **점수 예측 모델의 학습·서빙 구조를 혼자 개선**한 버전입니다.

## 제가 맡은 부분

| 시기 | 한 일 | 코드 |
|---|---|---|
| 팀 프로젝트 (2025) | 세션 피처 추출, 점수 예측 모델 학습, 추론 API 배포(GCP Cloud Functions)와 화면 연동 | [`analysis/`](analysis/), [`ml_inference_function/`](ml_inference_function/) |
| 팀 프로젝트 (2025) | 결과·대시보드·리더보드 화면 일부 | [`frontend/src/pages/`](frontend/src/pages/) |
| 개인 개선 (2026) | 모델 버전 관리, 입력 검증, 배포 전 검사, 롤백, 타깃 누수 제거, CI | [`ml_inference_function/`](ml_inference_function/) |

Cloud Run 수집 서비스(`cloudrun/`)와 백엔드 API는 팀원이 만들었습니다. AI 코칭 리포트의 프롬프트는 팀원과 함께 설계했고, API 연동 코드는 팀원이 작성했습니다.

## 모델 서빙 구조

```mermaid
flowchart TB
  T["학습 → 버전 폴더에 저장<br/>model.pkl + metadata.json"] --> C["배포 전 검사<br/>release_check.py"]
  C -->|"통과: CURRENT 승격"| S["추론 함수 (Cloud Functions용)<br/>입력 검증 후 예측"]
  C -->|실패| X["승격 중단"]
  S -->|성공| F["점수 + modelVersion"]
  S -->|오류| H["호출한 쪽에서<br/>휴리스틱 점수로 대체"]
```

처음에는 `model.pkl` 하나를 함수 폴더에 넣는 구조라, 어떤 데이터로 학습한 모델인지 알 수 없고 되돌릴 방법도 없었습니다.

- **추적**: 버전마다 데이터 해시, git 커밋, 파라미터, 피처 목록, 검증 지표를 `metadata.json`에 남깁니다. 서빙은 이 피처 목록을 그대로 써서 학습과 어긋나지 않습니다.
- **입력 검증**: 잘못된 값을 0으로 채워 예측하지 않고, 400과 실패한 필드를 돌려줍니다.
- **배포 전 검사**: 파일 해시, 고정 입력 예측, 기준선 대비 오차, 현재 버전 대비 성능 하락, 누수 경고를 확인하고 통과해야 승격합니다.
- **롤백**: `MODEL_VERSION=v1`처럼 환경변수만 바꿔 재배포합니다. 없는 버전이나 해시가 다른 모델은 시작 단계에서 실패합니다.
- **CI**: 추론·학습 코드가 바뀌면 테스트와 배포 전 검사를 실행합니다. ([워크플로](.github/workflows/ml-inference.yml))

## 좋아 보이던 점수가 가짜였습니다

배포 전 검사를 처음 돌리자 기존 모델(v1)이 막혔습니다. 정답인 `score`(맞힌 타깃 수)가 입력 피처 `targetsHit`에 그대로 들어 있었습니다.
게다가 43개 세션을 12명이 만들어서, 무작위로 나누면 같은 사람이 학습과 검증에 함께 들어갔습니다.

누수 피처를 빼고, 참가자가 겹치지 않게 나눠 다시 평가했습니다.

| 버전 | 피처 | 평가 방식 | MAE | 기준선(평균값) |
|---|---|---|---|---|
| v1 | 7개 (누수 포함) | 무작위 분할 | 1.63 | 15.20 |
| v1 재평가 | 7개 (누수 포함) | 참가자 단위 분할 | 6.17 | 18.16 |
| **v2 (현재)** | 3개 | 참가자 단위 분할 | **12.67** | 18.16 |

숫자는 나빠졌지만, v2가 처음 보는 사람에게 기대할 수 있는 성능에 더 가깝습니다. 데이터가 12명뿐이라 일반화에는 한계가 있습니다.

API, 배포·롤백 명령, 증강 실험, 남은 한계는 [추론 함수 문서](ml_inference_function/README.md)에 있습니다.

---

# 서비스 전체 (팀 프로젝트)

SyncGaze is a multi-language eye-tracking training and analytics stack. The Vite + React frontend drives onboarding → calibration → training → results → AI reports, while the Node backend handles CSV uploads, survey storage, and Anthropic-powered reports. Optional Python services cover ML score prediction and Cloud Run ingestion.

## In-game overview
<img width="1685" height="948" alt="KakaoTalk_Photo_2025-11-23-18-19-09 001" src="https://github.com/user-attachments/assets/6d86c1f0-3e2b-4e54-be9a-1b6f0510a29b" />
<img width="1710" height="984" alt="KakaoTalk_Photo_2025-11-23-18-19-09 003" src="https://github.com/user-attachments/assets/5fee9ebe-0a48-4b37-ae0f-99d234445fd9" />
<img width="1279" height="738" alt="KakaoTalk_Photo_2025-11-23-18-19-10 004" src="https://github.com/user-attachments/assets/1457733b-67bf-4482-a0fe-9c2745736ce9" />
<img width="1710" height="981" alt="KakaoTalk_Photo_2025-11-23-18-19-10 005" src="https://github.com/user-attachments/assets/cc6e7c37-c57b-43b7-a1e7-486c5e3a07e9" />
<img width="1710" height="985" alt="KakaoTalk_Photo_2025-11-23-18-19-10 006" src="https://github.com/user-attachments/assets/a80805a6-9032-4a8d-9496-c3d52e265b10" />

## Repository layout
- `frontend/` – main Vite app (React + TypeScript) with WebGazer tracking, dashboard/results/report pages, bilingual UI (ko/en), Firebase Auth, and session persistence.
- `backend/` – Express API backed by firebase-admin for CSV uploads, survey writes, and Claude-based performance reports.
- `cloudrun/` – Python Cloud Run service that ingests Storage CSVs and writes joined summaries to Firestore/BigQuery.
- `ml_inference_function/` – Python HTTP function that returns `predictedScore` for a session; wire it via `VITE_PREDICTION_ENDPOINT`.
- `analysis/` – offline scripts/notebooks for feature extraction and model training.
- `tracker-app/` – original CRA prototype kept for reference only.
- `functions/` – firebase-functions friendly copy of the backend routes (use `backend/` for local/dev).

### Project map
```
SyncGaze/
├─ frontend/                 # Vite app (React + TS)
│  ├─ src/
│  │  ├─ pages/              # Landing, Auth, Dashboard, Calibration, Training, Results, Report, etc.
│  │  ├─ features/
│  │  │  ├─ onboarding/      # Survey, consent helpers & UI
│  │  │  └─ tracker/         # Calibration components, constants, types
│  │  ├─ state/              # Contexts: trackingSession, auth, language, settings
│  │  ├─ hooks/              # Webgazer + tracking utilities
│  │  ├─ services/           # API helpers (reports, predictions)
│  │  ├─ utils/              # analytics, exports, remote session storage
│  │  └─ __tests__/          # Unit/UI specs (Vitest + RTL)
│  ├─ cypress/               # E2E specs (trackerFlow, errorHandling)
│  └─ public/                # static assets
├─ backend/                  # Express API (upload CSV, survey, report proxy)
│  └─ src/routes/            # uploadCsv, submitSurvey, generateReport
├─ cloudrun/                 # Python CSV ingestor for Firestore/BigQuery
├─ ml_inference_function/    # Python HTTP function for predictedScore
├─ analysis/                 # Data prep/model training scripts
└─ tracker-app/              # Legacy CRA prototype
```

## Frontend (Vite)
Prereq: Node 18+.
1. `cd frontend && npm install`
2. Copy `.env.example` to `.env` and fill:
   - `VITE_FIREBASE_*` – Firebase client keys (required)
   - `VITE_API_BASE_URL` or `VITE_BACKEND_URL` – URL of the Node backend for CSV upload/report generation
   - `VITE_PREDICTION_ENDPOINT` or `VITE_PERFORMANCE_MODEL_ENDPOINT` – optional ML scoring endpoint (falls back to heuristic when absent)
3. Run `npm run dev` to start Vite, `npm run build` for production, `npm run preview` to serve the bundle.
4. Tests: `npm run test`, `npm run test:watch`, `npm run test:e2e`, `npm run test:e2e:open` (Vitest + Cypress, see `frontend/cypress/e2e`).

### Product flow highlights
- Auth + onboarding: email/password, Google, or anonymous sign-in (`AuthPage`), bilingual copy via `LanguageProvider`, survey + consent steps gate access and sync to Firestore with `saveSurveyAndConsent`.
- Calibration + training: WebGazer-backed calibration (`CalibrationPage`) with webcam gating, validation, and `RECALIBRATION_THRESHOLD` enforcement; `TrainingPage` records gaze/mouse/target telemetry.
- Results + storage: `ResultsPage` computes analytics (`calculatePerformanceAnalytics`), exports CSV via `exportSessionData`, optionally uploads to the backend/Storage, and persists sessions to Firestore with `saveSessionForUser` (including leaderboard opt-in and predicted score).
- Insights: dashboard, history, and leaderboard pages read from Firestore (`SessionRemoteHydrator` hydrates on login). `ReportPage` calls the backend to generate Anthropic-based coaching reports; `predictionService` uses the ML endpoint when configured and otherwise falls back to a deterministic score.

### Testing
- Unit/UI: Vitest + React Testing Library; tests colocated under `frontend/src/**/__tests__` and page-level specs. Run `npm run test` or `npm run test:watch`.
- E2E: Cypress specs in `frontend/cypress/e2e` (`trackerFlow.cy.ts`, `errorHandling.cy.ts`). Run `npm run test:e2e` (headless) or `npm run test:e2e:open`.
- Mocking/fixtures: rely on RTL queries for DOM; Cypress uses Vite dev server config from `cypress.config.cjs`.

## Backend (Express API)
Prereq: Node 18+.
1. `cd backend && npm install`
2. Configure environment:
   - `FIREBASE_STORAGE_BUCKET`
   - `FIREBASE_SERVICE_ACCOUNT_JSON` or `FIREBASE_PROJECT_ID` + `FIREBASE_CLIENT_EMAIL` + `FIREBASE_PRIVATE_KEY` (use `\n` for newlines) or `GOOGLE_APPLICATION_CREDENTIALS`
   - `ANTHROPIC_API_KEY` for report generation
   - `PORT` (optional, default `4000`)
3. `npm start` to launch the API.

Endpoints:
- `POST /api/upload-csv` – expects CSV body + `x-session-id`; uploads to Storage and records metadata in Firestore (and user-scoped copy when authenticated).
- `POST /api/submit-survey` – stores survey payloads under `sessions/{sessionId}/surveys` or `users/{uid}/surveys`.
- `POST /api/generate-report` – proxies prompts to Anthropic Claude and returns the generated report.

## Optional services
- `ml_inference_function/`: deployable Python HTTP function for performance scoring; set its URL in `VITE_PREDICTION_ENDPOINT`.
- `cloudrun/`: Cloud Run CSV ingestor wiring Storage events to Firestore/BigQuery (see `cloudrun/README.md`).
- `analysis/`: local data prep and model training assets.
- `tracker-app/`: legacy CRA UI; kept for context, not wired into the current Vite app.

## User flow (current Vite app)
1) Landing → user chooses Sign up / Sign in / Explore: language toggle persists choice.
2) Auth (`/auth`): email/password, Google, or anonymous login. On success, `TrackingSessionProvider` marks anonymous vs. identified sessions and redirects to `/dashboard`.
3) Onboarding survey/consent (`/onboarding/...`): required unless anonymous; data saved to Firestore via `saveSurveyAndConsent` and used to gate protected routes.
4) Calibration (`/calibration`): webcam permission + WebGazer session; validation enforces `RECALIBRATION_THRESHOLD`; exiting stops tracking, continuing routes to training.
5) Training (`/training`): collects gaze/mouse/target telemetry for the session.
6) Results (`/results`): computes analytics, exports CSV locally, optional upload to backend/Storage with `x-session-id`, and saves session + calibration + survey metadata to Firestore (and leaderboard if opted-in).
7) Report (`/report`): generates AI coaching report via backend Anthropic proxy; predicted score fetched from ML endpoint or fallback heuristic.
8) History/Leaderboard (`/sessions`, `/leaderboard`): renders stored sessions and optional leaderboard entries; hydration occurs after auth.

## Manual QA reminders
- Auth: email/Google/anonymous flows land on `/dashboard` and respect persisted language settings.
- Onboarding: survey + consent gates block tracker pages until completed; state survives reload via localStorage/Firestore hydration.
- Calibration: webcam permission gating, validation respects `RECALIBRATION_THRESHOLD`, and exiting stops WebGazer; proceeding routes into training.
- Training → Results: telemetry is captured, analytics render (reaction times, gaze/mouse accuracy, sync), and CSV export/upload succeeds with `x-session-id` metadata stored in Firestore/Storage.
- Reports + predictions: `ReportPage` surfaces Anthropic errors when the API key is missing, and score prediction falls back gracefully when the ML endpoint is absent.
- Leaderboard/history: sessions and leaderboard entries write to Firestore and re-hydrate on dashboard/leaderboard/sessions pages; consent and calibration status persist across tabs.
- Localization: ko/en toggle persists and updates UI copy across landing, dashboard, tracker, and report flows.
