import { describe, it, expect, beforeAll, afterAll, beforeEach, vi } from 'vitest';
import crypto from 'node:crypto';
import type { Db, MongoClient } from 'mongodb';
import {
  connectMongo,
  closeMongo,
  getContentEmbeddingsCollection,
  getContentMetadataCollection,
  getUserContentAffinityCollection,
  getUserInteractionsCollection,
  getUserSimilarityCollection,
} from '../src/plugins/mongo.js';
import { runComputeEmbeddingsJob } from '../src/jobs/compute-embeddings.js';
import { runUpdateUserAffinityJob } from '../src/jobs/update-user-affinity.js';
import { runUpdateUserSimilarityJob } from '../src/jobs/update-user-similarity.js';

describe('Recommendation Batch Jobs (B3-1)', () => {
  let client: MongoClient;
  let db: Db;
  let dbName: string;

  beforeAll(async () => {
    await closeMongo();
    dbName = `test_rec_jobs_${crypto.randomUUID().replace(/-/g, '')}`;
    const conn = await connectMongo(`mongodb://localhost:27017/${dbName}`);
    client = conn.client;
    db = conn.db;
  });

  afterAll(async () => {
    await db.dropDatabase();
    await closeMongo();
  });

  beforeEach(async () => {
    await Promise.all([
      getContentEmbeddingsCollection(db).deleteMany({}),
      getContentMetadataCollection(db).deleteMany({}),
      getUserInteractionsCollection(db).deleteMany({}),
      getUserContentAffinityCollection(db).deleteMany({}),
      getUserSimilarityCollection(db).deleteMany({}),
    ]);
  });

  it('compute-embeddings processes recent content in batches', async () => {
    const now = new Date();
    await getContentMetadataCollection(db).insertMany([
      {
        contentType: 'post',
        contentId: 'p1',
        authorId: 'a1',
        body: 'Distributed systems deep dive #architecture',
        hashtags: ['architecture'],
        createdAt: now,
        updatedAt: now,
      },
      {
        contentType: 'post',
        contentId: 'p2',
        authorId: 'a2',
        body: '',
        hashtags: [],
        createdAt: now,
        updatedAt: now,
      },
    ]);

    const fakeVec = Array.from({ length: 1536 }, () => 0.1);
    const createMock = vi.fn().mockResolvedValue({
      data: [{ index: 0, embedding: fakeVec }],
    });

    const res = await runComputeEmbeddingsJob({
      db,
      embeddingOptions: {
        apiKey: 'sk-test-key',
        openaiClient: { embeddings: { create: createMock } as any },
      },
    });

    expect(res).toEqual({ computed: 1, skipped: 1 });
    const rows = await getContentEmbeddingsCollection(db).find({}).toArray();
    expect(rows).toHaveLength(2);
  });

  it('update-user-affinity computes weighted average embedding, hashtags, and authors', async () => {
    const now = new Date();
    await getContentMetadataCollection(db).insertMany([
      {
        contentType: 'post',
        contentId: 'c1',
        authorId: 'author_A',
        body: 'First',
        hashtags: ['ai', 'ml'],
        createdAt: now,
        updatedAt: now,
      },
      {
        contentType: 'reel',
        contentId: 'c2',
        authorId: 'author_B',
        caption: 'Second',
        hashtags: ['ai'],
        createdAt: now,
        updatedAt: now,
      },
    ]);

    await getContentEmbeddingsCollection(db).insertMany([
      {
        contentType: 'post',
        contentId: 'c1',
        embedding: [1, 0, 0],
        embeddingDim: 3,
        embeddingProvider: 'openai',
        hash: 'h1',
        updatedAt: now,
      },
      {
        contentType: 'reel',
        contentId: 'c2',
        embedding: [0, 1, 0],
        embeddingDim: 3,
        embeddingProvider: 'openai',
        hash: 'h2',
        updatedAt: now,
      },
    ]);

    // weights: c1 = 1.0, c2 = 2.0 -> weighted avg = [1/3, 2/3, 0]
    await getUserInteractionsCollection(db).insertMany([
      {
        userId: 'u1',
        contentType: 'post',
        contentId: 'c1',
        interactionType: 'like',
        weight: 1.0,
        at: now,
      },
      {
        userId: 'u1',
        contentType: 'reel',
        contentId: 'c2',
        interactionType: 'share',
        weight: 2.0,
        at: now,
      },
    ]);

    const res = await runUpdateUserAffinityJob({ db });
    expect(res.usersUpdated).toBe(1);

    const affinity = await getUserContentAffinityCollection(db).findOne({ userId: 'u1' });
    expect(affinity).toBeTruthy();
    expect(affinity?.embeddingDim).toBe(3);
    expect(affinity?.embedding[0]).toBeCloseTo(1 / 3, 5);
    expect(affinity?.embedding[1]).toBeCloseTo(2 / 3, 5);
    expect(affinity?.embedding[2]).toBeCloseTo(0, 5);
    expect(affinity?.topContentTypes).toEqual({ post: 1.0, reel: 2.0 });
    expect(affinity?.topHashtags[0]).toEqual({ tag: 'ai', weight: 3.0 });
    expect(affinity?.topAuthors[0]).toEqual({ authorId: 'author_B', weight: 2.0 });
  });

  it('update-user-similarity produces top-N cosine neighbors sorted DESC', async () => {
    const now = new Date();
    await getUserContentAffinityCollection(db).insertMany([
      {
        userId: 'u_main',
        topContentTypes: { post: 1, reel: 0 },
        topHashtags: [],
        topAuthors: [],
        embedding: [1, 0, 0],
        embeddingDim: 3,
        updatedAt: now,
      },
      {
        userId: 'u_close',
        topContentTypes: { post: 1, reel: 0 },
        topHashtags: [],
        topAuthors: [],
        embedding: [0.9, 0.1, 0],
        embeddingDim: 3,
        updatedAt: now,
      },
      {
        userId: 'u_far',
        topContentTypes: { post: 0, reel: 1 },
        topHashtags: [],
        topAuthors: [],
        embedding: [0, 1, 0],
        embeddingDim: 3,
        updatedAt: now,
      },
    ]);

    const res = await runUpdateUserSimilarityJob({ db, topN: 2 });
    expect(res.usersUpdated).toBe(3);

    const sim = await getUserSimilarityCollection(db).findOne({ userId: 'u_main' });
    expect(sim?.neighbors).toHaveLength(2);
    expect(sim?.neighbors[0].userId).toBe('u_close');
    expect(sim?.neighbors[0].similarity).toBeGreaterThan(0.99);
    expect(sim?.neighbors[1].userId).toBe('u_far');
    expect(sim?.neighbors[1].similarity).toBe(0);
  });

  it('batch jobs are idempotent across repeated runs', async () => {
    const now = new Date();
    await getContentMetadataCollection(db).insertOne({
      contentType: 'post',
      contentId: 'idem_1',
      authorId: 'a_idem',
      body: 'Idempotent check',
      hashtags: ['idem'],
      createdAt: now,
      updatedAt: now,
    });
    await getContentEmbeddingsCollection(db).insertOne({
      contentType: 'post',
      contentId: 'idem_1',
      embedding: [0.6, 0.8],
      embeddingDim: 2,
      embeddingProvider: 'openai',
      hash: 'h_idem',
      updatedAt: now,
    });
    await getUserInteractionsCollection(db).insertOne({
      userId: 'u_idem',
      contentType: 'post',
      contentId: 'idem_1',
      interactionType: 'like',
      weight: 1.0,
      at: now,
    });

    await runUpdateUserAffinityJob({ db });
    const firstAffinity = await getUserContentAffinityCollection(db).findOne({ userId: 'u_idem' });
    await runUpdateUserAffinityJob({ db });
    const secondAffinity = await getUserContentAffinityCollection(db).findOne({ userId: 'u_idem' });

    expect(secondAffinity?.embedding).toEqual(firstAffinity?.embedding);
    expect(secondAffinity?.topHashtags).toEqual(firstAffinity?.topHashtags);

    await runUpdateUserSimilarityJob({ db });
    await runUpdateUserSimilarityJob({ db });
    const simCount = await getUserSimilarityCollection(db).countDocuments({ userId: 'u_idem' });
    expect(simCount).toBe(1);
  });
});
