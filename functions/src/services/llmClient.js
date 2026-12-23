// LLM 호출 계층: 제공사가 달라도 generateText() 하나로 호출하고,
// 앞 제공사가 실패하면 다음 제공사로 넘어가며, 시도마다 한 줄씩 기록한다.
//
// backend/와 functions/가 따로 배포되므로 같은 파일을 양쪽에 둔다.
// 둘이 달라지면 backend/test/llmClient.test.js가 실패한다.
import { randomUUID } from 'node:crypto';

const DEFAULT_TIMEOUT_MS = 45_000;
const DEFAULT_ORDER = 'anthropic,openai';

export class LlmError extends Error {
  constructor(type, message, { status = null, usage = null } = {}) {
    super(message);
    this.name = 'LlmError';
    this.type = type;
    this.status = status;
    this.usage = usage;
  }
}

const anthropic = {
  apiKey: (env) => env.ANTHROPIC_API_KEY,
  model: (env) => env.ANTHROPIC_MODEL || 'claude-sonnet-5-6',
  request: ({ prompt, maxTokens, model, apiKey }) => ({
    url: 'https://api.anthropic.com/v1/messages',
    headers: { 'x-api-key': apiKey, 'anthropic-version': '2023-06-01' },
    body: { model, max_tokens: maxTokens, messages: [{ role: 'user', content: prompt }] },
  }),
  parse: (data) => ({
    text: (data.content ?? []).filter((b) => b.type === 'text').map((b) => b.text).join(''),
    refused: data.stop_reason === 'refusal',
    truncated: data.stop_reason === 'max_tokens',
    usage: data.usage,
  }),
};

const openai = {
  apiKey: (env) => env.OPENAI_API_KEY,
  model: (env) => env.OPENAI_MODEL || 'gpt-6-luna',
  request: ({ prompt, maxTokens, model, apiKey }) => ({
    url: 'https://api.openai.com/v1/responses',
    headers: { Authorization: `Bearer ${apiKey}` },
    body: {
      model,
      input: prompt,
      max_output_tokens: maxTokens,
      reasoning: { effort: 'low' }, // 추론 토큰도 max_output_tokens에 포함된다
      store: false,
    },
  }),
  parse: (data) => {
    const parts = (data.output ?? []).filter((o) => o.type === 'message').flatMap((o) => o.content ?? []);
    return {
      text: parts.filter((p) => p.type === 'output_text').map((p) => p.text).join(''),
      refused: parts.some((p) => p.type === 'refusal') || data.incomplete_details?.reason === 'content_filter',
      truncated: data.incomplete_details?.reason === 'max_output_tokens',
      usage: data.usage,
    };
  },
};

const PROVIDERS = { anthropic, openai };

const toUsage = (usage) => ({
  inputTokens: usage?.input_tokens ?? null,
  outputTokens: usage?.output_tokens ?? null,
});

const readOrder = (env) => {
  const names = (env.LLM_PROVIDER_ORDER || DEFAULT_ORDER).split(',').map((n) => n.trim()).filter(Boolean);
  const unknown = names.filter((n) => !Object.hasOwn(PROVIDERS, n));
  if (unknown.length) throw new LlmError('config', `Unknown provider in LLM_PROVIDER_ORDER: ${unknown.join(', ')}`);
  return [...new Set(names)];
};

const callProvider = async (provider, { prompt, maxTokens, model, apiKey, timeoutMs, fetchImpl }) => {
  const { url, headers, body } = provider.request({ prompt, maxTokens, model, apiKey });
  let data;
  try {
    const response = await fetchImpl(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...headers },
      body: JSON.stringify(body),
      signal: AbortSignal.timeout(timeoutMs), // 본문을 다 읽을 때까지 적용된다
    });
    if (!response.ok) {
      await response.body?.cancel();
      throw new LlmError('http', `HTTP ${response.status}`, { status: response.status });
    }
    data = await response.json();
  } catch (error) {
    if (error instanceof LlmError) throw error;
    if (error.name === 'TimeoutError') throw new LlmError('timeout', `No response in ${timeoutMs} ms`);
    if (error instanceof SyntaxError) throw new LlmError('bad_response', 'Response was not JSON');
    throw new LlmError('network', 'Request failed');
  }

  const parsed = provider.parse(data);
  const usage = toUsage(parsed.usage);
  if (parsed.refused) throw new LlmError('refusal', 'Model declined the request', { usage });
  if (!parsed.text.trim()) throw new LlmError('empty', 'Model returned no text', { usage });
  return { text: parsed.text, truncated: parsed.truncated, usage };
};

const logLine = (entry) => console.log(JSON.stringify(entry));

/**
 * @returns {Promise<{requestId, text, provider, model, usage, latencyMs, fallback, truncated}>}
 * 모든 제공사가 실패하면 LlmError(type: 'all_failed')를 던진다.
 */
export const generateText = async ({
  prompt,
  maxTokens,
  env = process.env,
  fetchImpl = fetch,
  log = logLine,
}) => {
  const requestId = randomUUID();
  const configured = readOrder(env).filter((name) => PROVIDERS[name].apiKey(env));
  if (!configured.length) throw new LlmError('config', 'No LLM API key is configured');
  const timeoutMs = Number(env.LLM_TIMEOUT_MS) > 0 ? Number(env.LLM_TIMEOUT_MS) : DEFAULT_TIMEOUT_MS;

  for (const [index, name] of configured.entries()) {
    const provider = PROVIDERS[name];
    const model = provider.model(env);
    const startedAt = performance.now();
    // 프롬프트, 응답 내용, API 키는 기록하지 않는다.
    const record = (fields) =>
      log({
        event: 'llm_call',
        requestId,
        provider: name,
        model,
        attempt: index + 1,
        latencyMs: Math.round(performance.now() - startedAt),
        ...fields,
      });

    try {
      const result = await callProvider(provider, {
        prompt, maxTokens, model, apiKey: provider.apiKey(env), timeoutMs, fetchImpl,
      });
      const latencyMs = Math.round(performance.now() - startedAt);
      record({ ok: true, errorType: null, status: 200, ...result.usage, truncated: result.truncated });
      return { requestId, provider: name, model, latencyMs, fallback: index > 0, ...result };
    } catch (error) {
      if (!(error instanceof LlmError)) throw error;
      record({ ok: false, errorType: error.type, status: error.status, ...(error.usage ?? toUsage(null)) });
      // 모델이 거절한 요청은 장애가 아니므로 다른 제공사로 돌리지 않는다.
      if (error.type === 'refusal') throw error;
    }
  }
  throw new LlmError('all_failed', 'Every configured LLM provider failed');
};
