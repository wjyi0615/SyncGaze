# SyncGaze Backend (Node.js)

A lightweight Express server that exposes the Firebase-admin powered endpoints for CSV uploads and survey submissions.

## Setup
1. Install dependencies
   ```bash
   cd backend
   npm install
   ```
2. Provide Firebase admin credentials and the target Storage bucket via environment variables:
   - `FIREBASE_STORAGE_BUCKET`
   - Either `FIREBASE_SERVICE_ACCOUNT_JSON` **or** the trio `FIREBASE_PROJECT_ID`, `FIREBASE_CLIENT_EMAIL`, `FIREBASE_PRIVATE_KEY` (use `\n` escapes for newlines)
   - Optionally `GOOGLE_APPLICATION_CREDENTIALS` for application default credentials

## Running locally
```
npm start
```
The server listens on `PORT` (default `4000`) and exposes:
- `POST /api/upload-csv` – accepts a CSV body, stores it in Storage, and records metadata in Firestore. Requires `x-session-id` header.
- `POST /api/submit-survey` – stores survey responses under `sessions/{sessionId}` or `users/{uid}`.

## Connecting from the frontend
Set `VITE_API_BASE_URL` (or `VITE_BACKEND_URL`) in the frontend `.env` to point to this server, e.g. `http://localhost:4000`.

## 리포트 생성: LLM 자동 전환과 호출 기록

`POST /api/generate-report`는 [`llmClient.js`](src/services/llmClient.js)를 거쳐 Claude를 부르고, 실패하면 OpenAI로 넘어갑니다.

- **계기**: 원래 코드는 `claude-sonnet-4-20250514`만 불렀는데, 이 모델은 2026-06-15에 [지원이 끝났습니다](https://platform.claude.com/docs/en/about-claude/model-deprecations). 제공사와 모델 하나에 묶여 있으면 이런 변화 한 번에 리포트가 멈춥니다.
- **같은 호출 방식**: `generateText({ prompt, maxTokens })` 하나로 두 제공사를 부릅니다. 요청과 응답 형식 차이는 제공사별 `request`, `parse`가 맡습니다.
- **전환 조건**: HTTP 오류, 시간 초과(45초), 네트워크 오류, 빈 응답. 모델이 요청을 거절한 경우는 장애가 아니므로 넘기지 않습니다.
- **기록**: 시도마다 JSON 한 줄(`event: "llm_call"`)로 제공사, 모델, 토큰 수, 응답 시간, 오류 종류를 남깁니다. 같은 요청은 `requestId`로 묶입니다. 프롬프트, 응답, API 키는 남기지 않습니다.

```json
{"event":"llm_call","requestId":"…","provider":"anthropic","model":"claude-sonnet-5-6","attempt":1,"latencyMs":212,"ok":false,"errorType":"http","status":529,"inputTokens":null,"outputTokens":null}
```

모델과 순서는 `ANTHROPIC_MODEL`, `OPENAI_MODEL`, `LLM_PROVIDER_ORDER`로 코드 수정 없이 바꿉니다. 키가 하나만 있으면 그 제공사만 씁니다.

테스트는 `npm test`(가짜 응답 사용, API 키 필요 없음)로 돌립니다.
실제 API는 `backend/.env`에 키를 넣고 `npm run try-llm`으로 확인합니다. `npm run try-llm -- --break-claude`는 잘못된 Claude 키를 써서 OpenAI로 넘어가는지 보여 줍니다. GitHub에서는 저장소 Secrets에 두 키를 넣고 [`llm-live-check`](../.github/workflows/llm-live-check.yml)를 실행합니다.

**한계**: 재시도, 비용 상한, 스트리밍은 없습니다. 이 엔드포인트에는 로그인 확인이 없으므로, 공개 배포 전에 인증과 호출 제한이 필요합니다.
