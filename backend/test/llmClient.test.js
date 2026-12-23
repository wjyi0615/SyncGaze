import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { test } from 'node:test';
import { createGenerateReportRoute } from '../src/routes/generateReport.js';
import { generateText } from '../src/services/llmClient.js';

const env = { ANTHROPIC_API_KEY: 'sk-ant-secret', OPENAI_API_KEY: 'sk-oai-secret' };
const json = (body, status = 200) => new Response(JSON.stringify(body), { status });
const claudeOk = () => json({
  content: [{ type: 'thinking', thinking: 'x' }, { type: 'text', text: '클로드 리포트' }],
  stop_reason: 'end_turn', usage: { input_tokens: 10, output_tokens: 20 },
});
const openaiOk = () => json({
  status: 'completed',
  output: [{ type: 'reasoning' }, { type: 'message', content: [{ type: 'output_text', text: 'OpenAI 리포트' }] }],
  usage: { input_tokens: 11, output_tokens: 21 },
});

const run = async ({ claude = claudeOk, openai = openaiOk, extraEnv = {}, keys = env } = {}) => {
  const calls = [];
  const logs = [];
  const fetchImpl = async (url, init) => {
    const name = url.includes('anthropic') ? 'anthropic' : 'openai';
    calls.push({ name, url, headers: init.headers, body: JSON.parse(init.body) });
    return (name === 'anthropic' ? claude : openai)(init);
  };
  let result = null;
  let error = null;
  try {
    result = await generateText({
      prompt: '비밀 프롬프트', maxTokens: 500, env: { ...keys, ...extraEnv }, fetchImpl, log: (l) => logs.push(l),
    });
  } catch (e) { error = e; }
  return { result, error, calls, logs };
};

test('Claude가 성공하면 OpenAI는 부르지 않고, thinking 블록은 뺀다', async () => {
  const { result, calls, logs } = await run();
  assert.equal(result.text, '클로드 리포트');
  assert.equal(result.fallback, false);
  assert.deepEqual(calls.map((c) => c.name), ['anthropic']);
  assert.equal(calls[0].body.max_tokens, 500);
  assert.equal(logs[0].inputTokens, 10);
  assert.equal(logs[0].outputTokens, 20);
  assert.equal(typeof logs[0].latencyMs, 'number');
});

for (const status of [401, 404, 429, 500, 529]) {
  test(`Claude HTTP ${status}이면 OpenAI로 넘어가고 두 시도를 모두 기록한다`, async () => {
    const { result, calls, logs } = await run({ claude: () => json({ error: {} }, status) });
    assert.equal(result.provider, 'openai');
    assert.equal(result.text, 'OpenAI 리포트');
    assert.equal(result.fallback, true);
    assert.equal(calls[1].body.max_output_tokens, 500);
    assert.deepEqual(logs.map((l) => [l.provider, l.attempt, l.ok, l.status, l.errorType]), [
      ['anthropic', 1, false, status, 'http'], ['openai', 2, true, 200, null],
    ]);
    assert.equal(logs[0].requestId, logs[1].requestId);
  });
}

test('네트워크 오류, 깨진 JSON, 빈 응답도 전환한다', async () => {
  const cases = {
    network: () => { throw new TypeError('fetch failed'); },
    bad_response: () => new Response('<html>'),
    empty: () => json({ content: [], stop_reason: 'max_tokens', usage: { input_tokens: 1, output_tokens: 500 } }),
  };
  for (const [type, claude] of Object.entries(cases)) {
    const { result, logs } = await run({ claude });
    assert.equal(result.provider, 'openai', type);
    assert.equal(logs[0].errorType, type);
  }
});

test('실제 HTTP 서버가 응답하지 않으면 시간 초과로 전환한다', async () => {
  const server = createServer(() => {}); // 응답하지 않는 서버
  await new Promise((r) => server.listen(0, '127.0.0.1', r));
  try {
    const url = `http://127.0.0.1:${server.address().port}`;
    const { result, logs } = await run({ claude: (init) => fetch(url, init), extraEnv: { LLM_TIMEOUT_MS: '100' } });
    assert.equal(result.provider, 'openai');
    assert.equal(logs[0].errorType, 'timeout');
    assert.ok(logs[0].latencyMs >= 90);
  } finally {
    server.closeAllConnections();
    server.close();
  }
});

test('모델이 거절하면 다른 제공사로 돌리지 않는다', async () => {
  const { error, calls } = await run({ claude: () => json({ content: [], stop_reason: 'refusal' }) });
  assert.equal(error.type, 'refusal');
  assert.equal(calls.length, 1);
});

test('둘 다 실패하면 all_failed', async () => {
  const { error, logs } = await run({ claude: () => json({}, 500), openai: () => json({}, 503) });
  assert.equal(error.type, 'all_failed');
  assert.equal(logs.length, 2);
});

test('키가 하나면 그 제공사만 쓰고, 없으면 설정 오류', async () => {
  const one = await run({ keys: { OPENAI_API_KEY: 'k' } });
  assert.deepEqual(one.calls.map((c) => c.name), ['openai']);
  assert.equal((await run({ keys: {} })).error.type, 'config');
});

test('순서와 모델은 환경변수로 바꾼다', async () => {
  const { calls } = await run({ extraEnv: { LLM_PROVIDER_ORDER: 'openai, anthropic', OPENAI_MODEL: 'm1' } });
  assert.deepEqual(calls.map((c) => [c.name, c.body.model]), [['openai', 'm1']]);
  assert.equal((await run({ extraEnv: { LLM_PROVIDER_ORDER: 'toString' } })).error.type, 'config');
});

test('로그에 프롬프트, 응답, API 키가 없다', async () => {
  const { logs } = await run({ claude: () => json({ error: 'sk-ant-secret' }, 500) });
  const text = JSON.stringify(logs);
  for (const secret of ['비밀 프롬프트', 'OpenAI 리포트', 'sk-ant-secret', 'sk-oai-secret']) {
    assert.ok(!text.includes(secret), secret);
  }
});

test('라우트: 기존 프론트엔드 형식을 지키고 오류를 상태 코드로 바꾼다', async () => {
  const call = async (body, generate) => {
    const res = { code: 200, status(c) { this.code = c; return this; }, json(b) { this.body = b; return this; } };
    await createGenerateReportRoute(generate)({ body }, res);
    return res;
  };
  const via = (options) => async () => { const r = await run(options); if (r.error) throw r.error; return r.result; };
  const ok = await call({ prompt: 'p', model: 'claude-sonnet-4-20250514' }, via({ claude: () => json({}, 404) }));
  assert.equal(ok.body.content[0].text, 'OpenAI 리포트');
  assert.equal(ok.body.fallback, true);
  assert.equal((await call({}, via())).code, 400);
  assert.equal((await call({ prompt: 'p' }, via({ claude: () => json({}, 500), openai: () => json({}, 500) }))).code, 502);
  assert.equal((await call({ prompt: 'p' }, via({ claude: () => json({ stop_reason: 'refusal' }) }))).code, 422);
  assert.equal((await call({ prompt: 'p' }, via({ keys: {} }))).code, 500);
});

test('backend와 functions의 코드가 같다', () => {
  for (const file of ['services/llmClient.js', 'routes/generateReport.js']) {
    const read = (dir) => readFileSync(new URL(`../../${dir}/src/${file}`, import.meta.url), 'utf8');
    assert.equal(read('functions'), read('backend'), file);
  }
});
