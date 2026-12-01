import OpenAI from 'openai';
import { env } from '../../config/env.js';

export interface OpenAIEmbeddingsOptions {
  apiKey?: string;
  model?: string;
  maxRetries?: number;
  baseDelayMs?: number;
  client?: Pick<OpenAI, 'embeddings'>;
}

function sleep(ms: number): Promise<void> {
  if (ms <= 0) return Promise.resolve();
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function parseRetryAfterMs(error: unknown): number | null {
  if (!error || typeof error !== 'object') return null;
  const errObj = error as {
    headers?: Record<string, unknown> | { get?: (name: string) => string | null };
  };
  const headers = errObj.headers;
  if (!headers) return null;

  let raw: unknown;
  if (typeof (headers as { get?: unknown }).get === 'function') {
    raw = (headers as { get: (name: string) => string | null }).get('retry-after');
  } else {
    const rec = headers as Record<string, unknown>;
    raw = rec['retry-after'] ?? rec['Retry-After'];
  }

  if (raw === undefined || raw === null) return null;
  const num = Number(raw);
  if (!Number.isNaN(num) && num >= 0) {
    return Math.ceil(num * 1000);
  }
  const dateMs = Date.parse(String(raw));
  if (!Number.isNaN(dateMs)) {
    return Math.max(0, dateMs - Date.now());
  }
  return null;
}

export async function computeOpenAIEmbeddings(
  texts: string[],
  options: OpenAIEmbeddingsOptions = {}
): Promise<number[][]> {
  if (texts.length === 0) return [];

  const apiKey = options.apiKey ?? env.OPENAI_API_KEY;
  if (!apiKey && !options.client) {
    throw new Error('OPENAI_API_KEY is not configured');
  }

  const client = options.client ?? new OpenAI({ apiKey, maxRetries: 0 });
  const model = options.model ?? env.EMBEDDINGS_MODEL;
  const maxRetries = options.maxRetries ?? 2;
  const baseDelayMs = options.baseDelayMs ?? 500;

  let attempt = 0;
  while (true) {
    try {
      const response = await client.embeddings.create({
        model,
        input: texts,
      });

      const sorted = [...response.data].sort((a, b) => a.index - b.index);
      return sorted.map((item) => item.embedding);
    } catch (err) {
      if (attempt >= maxRetries) {
        throw err;
      }
      const retryAfterMs = parseRetryAfterMs(err);
      const backoffMs =
        retryAfterMs !== null ? retryAfterMs : baseDelayMs * Math.pow(2, attempt);
      attempt += 1;
      await sleep(backoffMs);
    }
  }
}
