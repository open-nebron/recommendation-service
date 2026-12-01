import { describe, it, expect, beforeAll, afterAll, beforeEach, vi } from 'vitest';
import crypto from 'node:crypto';
import type { Db, MongoClient } from 'mongodb';
import {
  connectMongo,
  closeMongo,
  getContentEmbeddingsCollection,
  getContentMetadataCollection,
} from '../src/plugins/mongo.js';
import {
  computeEmbedding,
  constructSourceText,
  hashText,
} from '../src/modules/embeddings/index.js';
import { setXenovaExtractorForTest } from '../src/modules/embeddings/xenova.js';
import { runComputeEmbeddingsJob } from '../src/jobs/compute-embeddings.js';

describe('Embeddings & Source Text (B3-1)', () => {
  let client: MongoClient;
  let db: Db;
  let dbName: string;

  beforeAll(async () => {
    await closeMongo();
    dbName = `test_rec_emb_${crypto.randomUUID().replace(/-/g, '')}`;
    const conn = await connectMongo(`mongodb://localhost:27017/${dbName}`);
    client = conn.client;
    db = conn.db;
  });

  afterAll(async () => {
    setXenovaExtractorForTest(null);
    await db.dropDatabase();
    await closeMongo();
  });

  beforeEach(async () => {
    setXenovaExtractorForTest(null);
    await getContentEmbeddingsCollection(db).deleteMany({});
    await getContentMetadataCollection(db).deleteMany({});
  });

  it('computeEmbedding returns 1536 dims via OpenAI mock client', async () => {
    const fakeVec = Array.from({ length: 1536 }, (_, idx) => (idx % 10) * 0.01);
    const createMock = vi.fn().mockResolvedValue({
      data: [{ index: 0, embedding: fakeVec }],
    });

    const result = await computeEmbedding('Nebron AI engineering notes', {
      apiKey: 'sk-test-key',
      openaiClient: { embeddings: { create: createMock } as any },
    });

    expect(result.provider).toBe('openai');
    expect(result.dim).toBe(1536);
    expect(result.embedding).toHaveLength(1536);
    expect(createMock).toHaveBeenCalledTimes(1);
  });

  it('falls back to Xenova (384 dims) when OPENAI_API_KEY is missing', async () => {
    const fake384 = new Float32Array(384).fill(0.25);
    const extractorMock = vi.fn().mockResolvedValue({ data: fake384 });
    setXenovaExtractorForTest(extractorMock);

    const result = await computeEmbedding('Local transformer embedding test', {
      apiKey: '',
    });

    expect(result.provider).toBe('xenova');
    expect(result.dim).toBe(384);
    expect(result.embedding).toHaveLength(384);
    expect(extractorMock).toHaveBeenCalledTimes(1);
  });

  it('falls back to Xenova when OpenAI throws', async () => {
    const createMock = vi.fn().mockRejectedValue(new Error('OpenAI 500 error'));
    const fake384 = new Float32Array(384).fill(0.5);
    const extractorMock = vi.fn().mockResolvedValue({ data: fake384 });
    setXenovaExtractorForTest(extractorMock);

    const result = await computeEmbedding('Fallback after OpenAI failure', {
      apiKey: 'sk-test-key',
      openaiClient: { embeddings: { create: createMock } as any },
      openaiBaseDelayMs: 0,
    });

    expect(createMock).toHaveBeenCalledTimes(3); // initial + 2 retries
    expect(extractorMock).toHaveBeenCalledTimes(1);
    expect(result.provider).toBe('xenova');
    expect(result.dim).toBe(384);
  });

  it('reuses cached embedding from content_embeddings when text hash matches', async () => {
    const text = 'Deduplicated post text for caching check';
    const hash = hashText(text);
    const cachedVec = Array.from({ length: 1536 }, () => 0.123);

    await getContentEmbeddingsCollection(db).insertOne({
      contentType: 'post',
      contentId: 'existing_post_1',
      embedding: cachedVec,
      embeddingDim: 1536,
      embeddingProvider: 'openai',
      hash,
      updatedAt: new Date(),
    });

    const createMock = vi.fn();
    const result = await computeEmbedding(text, {
      db,
      apiKey: 'sk-test-key',
      openaiClient: { embeddings: { create: createMock } as any },
    });

    expect(createMock).not.toHaveBeenCalled();
    expect(result.cached).toBe(true);
    expect(result.dim).toBe(1536);
    expect(result.embedding).toEqual(cachedVec);
  });

  it('constructSourceText combines title, hashtags, and body for posts', () => {
    const text = constructSourceText({
      contentType: 'post',
      title: 'Launch Day',
      hashtags: ['nebron', 'launch'],
      body: 'We just shipped private accounts and ML recommendations.',
    });

    expect(text).toBe(
      'Launch Day nebron launch We just shipped private accounts and ML recommendations.'
    );
  });

  it('constructSourceText uses caption only for reels without hashtags', () => {
    const text = constructSourceText({
      contentType: 'reel',
      caption: 'Sunset timelapse over Mumbai',
      hashtags: [],
    });

    expect(text).toBe('Sunset timelapse over Mumbai');
  });

  it('skips empty-text post and stores empty embedding with dim 0', async () => {
    await getContentMetadataCollection(db).insertOne({
      contentType: 'post',
      contentId: 'empty_post_1',
      authorId: 'author_1',
      body: '   ',
      hashtags: [],
      createdAt: new Date(),
      updatedAt: new Date(),
    });

    const summary = await runComputeEmbeddingsJob({ db });
    expect(summary).toEqual({ computed: 0, skipped: 1 });

    const stored = await getContentEmbeddingsCollection(db).findOne({
      contentType: 'post',
      contentId: 'empty_post_1',
    });
    expect(stored).toBeTruthy();
    expect(stored?.embedding).toEqual([]);
    expect(stored?.embeddingDim).toBe(0);
    expect(stored?.embeddingProvider).toBe('none');
  });
});
