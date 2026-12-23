import { generateText, LlmError } from '../services/llmClient.js';

const MAX_TOKENS = 4000;

export const createGenerateReportRoute = (generate = generateText) => async (req, res) => {
  const prompt = req.body?.prompt;
  if (typeof prompt !== 'string' || !prompt.trim()) {
    return res.status(400).json({ error: 'Prompt is required' });
  }

  try {
    // 모델은 서버 환경변수로 정한다. 클라이언트가 보낸 model은 쓰지 않는다.
    const result = await generate({ prompt, maxTokens: MAX_TOKENS });
    return res.json({
      content: [{ type: 'text', text: result.text }], // 기존 프론트엔드가 읽는 형식
      requestId: result.requestId,
      provider: result.provider,
      model: result.model,
      fallback: result.fallback,
    });
  } catch (error) {
    if (error instanceof LlmError && error.type === 'refusal') {
      return res.status(422).json({ error: 'The model declined this request' });
    }
    if (error instanceof LlmError && error.type === 'all_failed') {
      return res.status(502).json({ error: 'Report generation failed' });
    }
    console.error('generateReport error:', error);
    return res.status(500).json({ error: 'Server configuration error' });
  }
};

export const generateReportRoute = createGenerateReportRoute();
