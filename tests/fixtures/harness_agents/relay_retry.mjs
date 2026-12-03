// Use the actual Pi provider streams and assistant-level retry matcher, without network calls.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { stream as codex } from '../../../node_modules/@earendil-works/pi-ai/dist/api/openai-codex-responses.js';
import { stream as anthropic } from '../../../node_modules/@earendil-works/pi-ai/dist/api/anthropic-messages.js';
import { stream as completions } from '../../../node_modules/@earendil-works/pi-ai/dist/api/openai-completions.js';
import { isRetryableAssistantError } from '../../../node_modules/@earendil-works/pi-ai/dist/utils/retry.js';

const cases = JSON.parse(readFileSync(0, 'utf8'));
const token = 'test.' + btoa(JSON.stringify({'https://api.openai.com/auth': {chatgpt_account_id: 'test'}})) + '.test';
const providers = [
  ['openai-codex', 'openai-codex-responses', codex, token],
  ['anthropic', 'anthropic-messages', anthropic, 'test-key'],
  ['openai', 'openai-completions', completions, 'test-key'],
];
for (const [provider, api, stream, apiKey] of providers) {
  const model = {
    api, provider, id: 'fixture', baseUrl: 'http://localhost/v1',
    reasoning: false, input: ['text'], maxTokens: 100, cost: {},
  };
  for (const row of cases) {
    let fetches = 0;
    const answer = await stream(model, {
      messages: [{role: 'user', content: 'Hello', timestamp: 0}],
    }, {
      apiKey, transport: 'sse', maxRetries: 0,
      fetch: async () => {
        ++fetches;
        return new Response(row.body, {
          status: row.status, statusText: row.reason,
          headers: row.body ? {'Content-Type': 'application/json'} : {},
        });
      },
    }).result();
    assert.equal(fetches, 1, `${api}: ${answer.errorMessage}`);
    assert.equal(answer.stopReason, 'error', api);
    if (row.body) assert(answer.errorMessage.includes(JSON.parse(row.body).error.message), api);
    assert.equal(isRetryableAssistantError(answer), row.retryable,
      `${api} HTTP ${row.status}: ${answer.errorMessage}`);
  }
}
