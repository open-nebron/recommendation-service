import crypto from 'node:crypto';
import type { Db } from 'mongodb';
import type OpenAI from 'openai';
import { env } from '../../config/env.js';
import { getContentEmbeddingsCollection, type EmbeddingProvider } from '../../plugins/mongo.js';
import { computeOpenAIEmbeddings } from './openai.js';
import { computeXenovaEmbeddings, isXenovaDegraded } from './xenova.js';

export interface EmbeddingResult {
  embedding: number[];
  dim: number;
  provider: EmbeddingProvider;
  hash: string;
  cached?: boolean;
}

export interface ComputeEmbeddingOptions {
  apiKey?: string;
  db?: Db;
  openaiClient?: Pick<OpenAI, 'embeddings'>;
  openaiBaseDelayMs?: number;
  xenovaModel?: string;
  openaiModel?: string;
}

export interface SourceTextInput {
  contentType: 'post' | 'reel';
  title?: string | null;
  caption?: string | null;
  body?: string | null;
  transcript?: string | null;
  mediaTags?: string[];
  hashtags?: string[];
}

export function constructSourceText(item: SourceTextInput): string {
  const cleanTags = (item.hashtags ?? [])
    .map((tag) => tag.trim())
    .filter(Boolean)
    .join(' ');
  const cleanMediaTags = (item.mediaTags ?? [])
    .map((tag) => tag.trim())
    .filter(Boolean)
    .join(' ');

  if (item.contentType === 'reel') {
    const caption = (item.caption ?? item.title ?? item.body ?? '').slice(0, 500).trim();
    const transcript = (item.transcript ?? '').slice(0, 600).trim();
    return [caption, cleanTags, transcript, cleanMediaTags].filter(Boolean).join(' ').trim();
  }

  const titleOrCaption = (item.title ?? item.caption ?? '').slice(0, 500).trim();
  const bodySnippet = (item.body ?? '').slice(0, 200).trim();
  return [titleOrCaption, cleanTags, bodySnippet].filter(Boolean).join(' ').trim();
}

export function hashText(text: string): string {
  return crypto.createHash('sha256').update(text).digest('hex');
}

export function getEmbeddingsHealthStatus(apiKeyOverride?: string): {
  provider: 'openai' | 'xenova' | 'degraded';
  model: string;
} {
  const key = apiKeyOverride !== undefined ? apiKeyOverride : env.OPENAI_API_KEY;
  if (key && key.trim().length > 0) {
    return {
      provider: 'openai',
      model: env.EMBEDDINGS_MODEL,
    };
  }
  if (isXenovaDegraded()) {
    return {
      provider: 'degraded',
      model: env.XENOVA_MODEL,
    };
  }
  return {
    provider: 'xenova',
    model: env.XENOVA_MODEL,
  };
}

async function lookupCachedByHash(
  hashes: string[],
  db?: Db
): Promise<Map<string, EmbeddingResult>> {
  const map = new Map<string, EmbeddingResult>();
  if (!db || hashes.length === 0) return map;

  const docs = await getContentEmbeddingsCollection(db)
    .find(
      { hash: { $in: hashes }, embeddingDim: { $gt: 0 } },
      { projection: { hash: 1, embedding: 1, embeddingDim: 1, embeddingProvider: 1 } }
    )
    .toArray();

  for (const doc of docs) {
    if (doc.hash && doc.embedding && doc.embedding.length > 0 && !map.has(doc.hash)) {
      map.set(doc.hash, {
        embedding: doc.embedding,
        dim: doc.embeddingDim,
        provider: doc.embeddingProvider,
        hash: doc.hash,
        cached: true,
      });
    }
  }
  return map;
}

export async function batchComputeEmbeddings(
  texts: string[],
  options: ComputeEmbeddingOptions = {}
): Promise<EmbeddingResult[]> {
  if (texts.length === 0) return [];

  const apiKey = options.apiKey !== undefined ? options.apiKey : env.OPENAI_API_KEY;
  const hasOpenAI = Boolean((apiKey && apiKey.trim().length > 0) || options.openaiClient);

  const hashes = texts.map((t) => (t.trim().length > 0 ? hashText(t) : ''));
  const nonEmptyHashes = Array.from(new Set(hashes.filter(Boolean)));
  const cachedByHash = await lookupCachedByHash(nonEmptyHashes, options.db);

  const results: Array<EmbeddingResult | null> = new Array(texts.length).fill(null);
  const toComputeIndices: number[] = [];
  const hashFirstIdx = new Map<string, number>();

  for (let i = 0; i < texts.length; i += 1) {
    const trimmed = texts[i].trim();
    if (!trimmed) {
      results[i] = {
        embedding: [],
        dim: 0,
        provider: 'none',
        hash: '',
        cached: false,
      };
      continue;
    }

    const h = hashes[i];
    const cached = cachedByHash.get(h);
    if (cached) {
      results[i] = { ...cached, cached: true };
      continue;
    }

    if (!hashFirstIdx.has(h)) {
      hashFirstIdx.set(h, i);
      toComputeIndices.push(i);
    }
  }

  if (toComputeIndices.length > 0) {
    const uniqueTexts = toComputeIndices.map((idx) => texts[idx]);
    let computedVectors: number[][] | null = null;
    let usedProvider: EmbeddingProvider = 'xenova';

    if (hasOpenAI) {
      try {
        computedVectors = await computeOpenAIEmbeddings(uniqueTexts, {
          apiKey,
          model: options.openaiModel ?? env.EMBEDDINGS_MODEL,
          baseDelayMs: options.openaiBaseDelayMs,
          client: options.openaiClient,
        });
        usedProvider = 'openai';
      } catch (err: any) {
        console.warn(
          `[Embeddings] OpenAI embedding failed (${err?.message || 'unknown error'}); falling back to Xenova.`
        );
      }
    }

    if (!computedVectors) {
      computedVectors = await computeXenovaEmbeddings(
        uniqueTexts,
        options.xenovaModel ?? env.XENOVA_MODEL
      );
      usedProvider = 'xenova';
    }

    const computedByHash = new Map<string, EmbeddingResult>();
    for (let j = 0; j < toComputeIndices.length; j += 1) {
      const idx = toComputeIndices[j];
      const vec = computedVectors[j] ?? [];
      const h = hashes[idx];
      const entry: EmbeddingResult = {
        embedding: vec,
        dim: vec.length,
        provider: vec.length > 0 ? usedProvider : 'none',
        hash: h,
        cached: false,
      };
      results[idx] = entry;
      computedByHash.set(h, entry);
    }

    for (let i = 0; i < texts.length; i += 1) {
      if (!results[i]) {
        const entry = computedByHash.get(hashes[i]);
        results[i] = entry ?? { embedding: [], dim: 0, provider: 'none', hash: hashes[i], cached: false };
      }
    }
  }

  return results as EmbeddingResult[];
}

export async function computeEmbedding(
  text: string,
  options: ComputeEmbeddingOptions = {}
): Promise<EmbeddingResult> {
  const [res] = await batchComputeEmbeddings([text], options);
  return res;
}
