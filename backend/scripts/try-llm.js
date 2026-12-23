// 실제 API로 한 번 호출해 본다. `npm run try-llm` / 전환 확인: `npm run try-llm -- --break-claude`
import dotenv from 'dotenv';
import { generateText } from '../src/services/llmClient.js';

dotenv.config();
const env = { ...process.env };
if (process.argv.includes('--break-claude')) env.ANTHROPIC_API_KEY = 'invalid-key-for-test';

try {
  const { text, ...info } = await generateText({
    prompt: 'FPS 에임 연습 팁을 한 문장으로 알려줘.', maxTokens: 1000, env,
  });
  console.log('\n응답:', text, '\n정보:', info);
  const expected = process.argv.find((arg) => arg.startsWith('--expect='))?.slice('--expect='.length);
  if (expected && info.provider !== expected) {
    console.error(`${expected}가 답해야 하는데 ${info.provider}가 답했습니다.`);
    process.exitCode = 1;
  }
} catch (error) {
  console.error(`실패 (${error.type}): ${error.message}`);
  process.exitCode = 1;
}
