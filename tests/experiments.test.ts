import { describe, it, expect, beforeAll, afterAll, beforeEach, vi } from 'vitest';
import crypto from 'node:crypto';
import type { FastifyInstance } from 'fastify';
import type { Db, MongoClient } from 'mongodb';
import { Redis } from 'ioredis';
import {
  connectMongo,
  closeMongo,
  getContentEmbeddingsCollection,
  getExperimentExposuresCollection,
  getExperimentMetricsCollection,
  getExperimentsCollection,
  getNegativeSignalsCollection,
  getRecommendationCacheLogCollection,
  getUserContentAffinityCollection,
  getUserInteractionsCollection,
  getUserSimilarityCollection,
} from '../src/plugins/mongo.js';
import { jwksService } from '../src/plugins/jwt.js';
import { env } from '../src/config/env.js';
import { deleteKeysByPattern } from '../src/plugins/redis.js';
import { buildApp } from '../src/app.js';
import { RecommendationService } from '../src/modules/recommendations/service.js';
import type { CoreBackendClient, CorePostItem } from '../src/modules/recommendations/core-client.js';
import { assignVariant } from '../src/modules/experiments/bucket.js';
import { REC_EXPOSURES_STREAM } from '../src/modules/analytics/exposure.js';
import {
  EXPOSURES_ROLLUP_CURSOR_KEY,
  runExperimentRollupJob,
} from '../src/jobs/experiment-rollup.js';
import { getOrCreateTestAuthKeys, createMockAccessToken } from './mocks/jwt.mock.js';

function makePost(
  id: string,
  authorId: string,
  opts: { likes?: number; hoursAgo?: number; hashtags?: string[] } = {}
): CorePostItem {
  return {
    postId: id,
    id,
    authorId,
    body: `Experiment test post ${id}`,
    imageUrl: null,
    mentions: [],
    hashtags: opts.hashtags ?? [`tag_${id}`],
    likeCount: opts.likes ?? 20,
    commentCount: 2,
    saveCount: 1,
    shareCount: 0,
    likedByViewer: false,
    savedByViewer: false,
    createdAt: new Date(Date.now() - (opts.hoursAgo ?? 4) * 3_600_000).toISOString(),
    isPrivate: false,
    author: {
      userId: authorId,
      username: `user_${authorId}`,
      name: `User ${authorId}`,
      avatarUrl: null,
      verified: false,
      isPrivate: false,
    },
  };
}

describe('A/B Testing Framework (REC2-4)', () => {
  let client: MongoClient;
  let db: Db;
  let dbName: string;
  let redis: Redis;
  let app: FastifyInstance;
  let mockCore: CoreBackendClient;

  const adminHeaders = { 'x-internal-token': env.INTERNAL_TOKEN };

  beforeAll(async () => {
    await closeMongo();
    dbName = `test_rec2_4_${crypto.randomUUID().replace(/-/g, '')}`;
    const conn = await connectMongo(`mongodb://localhost:27017/${dbName}`);
    client = conn.client;
    db = conn.db;
    redis = new Redis(env.REDIS_URL);

    const keys = await getOrCreateTestAuthKeys();
    jwksService.setLocalJwks(keys.jwks);
  });

  afterAll(async () => {
    if (app) await app.close();
    await deleteKeysByPattern(redis, 'feed:usr_exp_*');
    await deleteKeysByPattern(redis, 'feed:mmr_u_*');
    await deleteKeysByPattern(redis, 'feed:stop_u_*');
    await redis.del(EXPOSURES_ROLLUP_CURSOR_KEY).catch(() => {});
    await redis.quit();
    await db.dropDatabase();
    await closeMongo();
  });

  beforeEach(async () => {
    await Promise.all([
      getExperimentsCollection(db).deleteMany({}),
      getExperimentExposuresCollection(db).deleteMany({}),
      getExperimentMetricsCollection(db).deleteMany({}),
      getUserInteractionsCollection(db).deleteMany({}),
      getUserContentAffinityCollection(db).deleteMany({}),
      getUserSimilarityCollection(db).deleteMany({}),
      getContentEmbeddingsCollection(db).deleteMany({}),
      getRecommendationCacheLogCollection(db).deleteMany({}),
      getNegativeSignalsCollection(db).deleteMany({}),
      deleteKeysByPattern(redis, 'feed:usr_exp_*'),
      deleteKeysByPattern(redis, 'feed:mmr_u_*'),
      deleteKeysByPattern(redis, 'feed:stop_u_*'),
      redis.del(EXPOSURES_ROLLUP_CURSOR_KEY),
    ]);

    const sameAuthor = Array.from({ length: 5 }, (_, i) =>
      makePost(`dom_${i}`, 'author_dominant', { likes: 90 - i, hoursAgo: 3 + i, hashtags: ['t_dom'] })
    );
    const varied = [
      makePost('v_1', 'author_a', { likes: 75, hoursAgo: 4, hashtags: ['music'] }),
      makePost('v_2', 'author_b', { likes: 72, hoursAgo: 5, hashtags: ['science'] }),
      makePost('v_3', 'author_c', { likes: 70, hoursAgo: 6, hashtags: ['travel'] }),
      makePost('v_4', 'author_d', { likes: 68, hoursAgo: 7, hashtags: ['food'] }),
    ];

    mockCore = {
      getFollowingIds: vi.fn(async () => []),
      getBlockedIds: vi.fn(async () => []),
      getRecentImpressions: vi.fn(async () => ({ postIds: [], reelIds: [] })),
      getContentByAuthors: vi.fn(async () => ({ posts: [], reels: [] })),
      getContentBatch: vi.fn(async () => ({ posts: [], reels: [] })),
      getUsersBatch: vi.fn(async () => ({ users: [] })),
      getTrending: vi.fn(async () => ({ posts: [...sameAuthor, ...varied], reels: [] })),
      getPublicDiscovery: vi.fn(async () => ({ posts: [], reels: [] })),
      getRecentlyGainedFollowers: vi.fn(async () => ({ users: [] })),
    };

    if (app) await app.close();
    const service = new RecommendationService({ db, redis, coreClient: mockCore });
    app = await buildApp({ recommendationService: service });
  });

  async function seedWarmViewer(userId: string) {
    const now = new Date();
    await getUserInteractionsCollection(db).insertMany(
      Array.from({ length: 6 }, (_, i) => ({
        userId,
        contentType: 'post' as const,
        contentId: `ix_${i}`,
        interactionType: 'like' as const,
        weight: 1,
        at: now,
      }))
    );
    await getUserContentAffinityCollection(db).insertOne({
      userId,
      topContentTypes: { post: 6, reel: 0 },
      topHashtags: [],
      topAuthors: [{ authorId: 'author_dominant', weight: 6 }],
      embedding: [1, 0, 0],
      embeddingDim: 3,
      updatedAt: now,
    });
  }

  it('1. assignVariant is deterministic per (userId, experiment.key)', () => {
    const exp = {
      key: 'feed-blend-v2',
      status: 'running' as const,
      variants: [
        { key: 'control', weight: 50, config: {} },
        { key: 'test', weight: 50, config: { mmrLambda: 0.5 } },
      ],
    };
    const first = assignVariant('user_alpha_1', exp);
    for (let i = 0; i < 20; i += 1) {
      expect(assignVariant('user_alpha_1', exp)).toBe(first);
    }
  });

  it('2. weight distribution across 1000 users matches configured split within +/-3%', () => {
    const exp = {
      key: 'split-50-50-test',
      status: 'running' as const,
      variants: [
        { key: 'control', weight: 50, config: {} },
        { key: 'test', weight: 50, config: {} },
      ],
    };

    let controlCount = 0;
    for (let i = 0; i < 1000; i += 1) {
      if (assignVariant(`bucket_user_${i}`, exp) === 'control') {
        controlCount += 1;
      }
    }
    const ratio = controlCount / 1000;
    expect(ratio).toBeGreaterThanOrEqual(0.47);
    expect(ratio).toBeLessThanOrEqual(0.53);
  });

  it('3. exposure logging writes experimentKey and variantKey to Redis stream rec:exposures', async () => {
    await app.inject({
      method: 'POST',
      url: '/admin/experiments',
      headers: adminHeaders,
      payload: {
        key: 'exp-exposure-test',
        name: 'Exposure Test',
        variants: [
          { key: 'control', weight: 50, config: {} },
          { key: 'test', weight: 50, config: { mmrLambda: 0.5 } },
        ],
        status: 'running',
      },
    });

    const userId = 'usr_exp_stream';
    await seedWarmViewer(userId);
    const token = await createMockAccessToken(userId);

    const res = await app.inject({
      method: 'GET',
      url: '/recommendations/feed?limit=5',
      headers: { authorization: `Bearer ${token}` },
    });
    expect(res.statusCode).toBe(200);
    expect(res.headers['x-rec-variant']).toMatch(/^exp-exposure-test:(control|test)$/);

    const entries = await redis.xrange(REC_EXPOSURES_STREAM, '-', '+');
    const matching = entries
      .map(([, fields]) => {
        const idx = fields.indexOf('payload');
        return idx >= 0 ? JSON.parse(fields[idx + 1]) : null;
      })
      .filter((p) => p && p.userId === userId);
    expect(matching.length).toBeGreaterThanOrEqual(1);
    const parsed = matching[matching.length - 1];
    expect(parsed.experimentKey).toBe('exp-exposure-test');
    expect(['control', 'test']).toContain(parsed.variantKey);
  });

  it('4. experiment rollup job consumes rec:exposures and produces accurate engagement metrics', async () => {
    const expAt = new Date();
    const rollupUserId = `usr_rollup_${crypto.randomUUID().slice(0, 8)}`;
    const isoStream = `rec:exposures:test:${crypto.randomUUID().slice(0, 8)}`;
    const isoCursor = `${isoStream}:cursor`;
    const payload = {
      userId: rollupUserId,
      items: [
        { contentType: 'post', contentId: 'p_roll_1', score: 0.8, position: 0 },
        { contentType: 'post', contentId: 'p_roll_2', score: 0.7, position: 1 },
      ],
      variant: 'exp-roll:test',
      experimentKey: 'exp-roll',
      variantKey: 'test',
      at: expAt.toISOString(),
    };
    await redis.xadd(
      isoStream,
      '*',
      'userId',
      rollupUserId,
      'variant',
      'exp-roll:test',
      'at',
      expAt.toISOString(),
      'payload',
      JSON.stringify(payload)
    );

    await getUserInteractionsCollection(db).insertOne({
      userId: rollupUserId,
      contentType: 'post',
      contentId: 'p_roll_1',
      interactionType: 'like',
      weight: 1,
      at: new Date(expAt.getTime() + 1000),
    });

    const res = await runExperimentRollupJob({ db, redis, streamKey: isoStream, cursorKey: isoCursor });
    await redis.del(isoStream, isoCursor).catch(() => {});
    expect(res.streamEntriesRead).toBe(1);
    expect(res.exposuresInserted).toBe(2);
    expect(res.metricBucketsUpdated).toBe(1);

    const metrics = await getExperimentMetricsCollection(db).findOne({
      experimentKey: 'exp-roll',
      variantKey: 'test',
    });
    expect(metrics?.exposures).toBe(2);
    expect(metrics?.engagements.like).toBe(1);
    expect(metrics?.uniqueEngaged).toBe(1);
    expect(metrics?.ctr).toBeCloseTo(0.5, 4);
  });

  it('5. GET /admin/experiments/:key/metrics returns expected shape with daily breakdown', async () => {
    await app.inject({
      method: 'POST',
      url: '/admin/experiments',
      headers: adminHeaders,
      payload: {
        key: 'exp-shape',
        name: 'Metrics Shape',
        variants: [
          { key: 'control', weight: 50, config: {} },
          { key: 'test', weight: 50, config: {} },
        ],
        status: 'running',
      },
    });

    const today = new Date().toISOString().slice(0, 10);
    await getExperimentMetricsCollection(db).insertOne({
      experimentKey: 'exp-shape',
      variantKey: 'control',
      date: today,
      exposures: 200,
      engagements: { like: 20, comment: 4, share: 2, save: 4, viewLong: 0 },
      uniqueEngaged: 25,
      ctr: 0.15,
    });

    const res = await app.inject({
      method: 'GET',
      url: '/admin/experiments/exp-shape/metrics?period=7d',
      headers: adminHeaders,
    });
    expect(res.statusCode).toBe(200);
    const body = res.json();
    expect(body.experiment.key).toBe('exp-shape');
    expect(body.variants).toHaveLength(2);
    const ctrl = body.variants.find((v: any) => v.key === 'control');
    expect(ctrl.exposures).toBe(200);
    expect(ctrl.uniqueEngaged).toBe(25);
    expect(ctrl.engagementRate).toBeCloseTo(0.15, 4);
    expect(ctrl.breakdown).toEqual({ like: 20, comment: 4, share: 2, save: 4, viewLong: 0 });
    expect(ctrl.daily).toEqual([{ date: today, exposures: 200, engagementRate: 0.15 }]);
  });

  it('6. winner determined accurately when one variant achieves higher engagement rate', async () => {
    await app.inject({
      method: 'POST',
      url: '/admin/experiments',
      headers: adminHeaders,
      payload: {
        key: 'exp-winner',
        name: 'Winner Check',
        variants: [
          { key: 'control', weight: 50, config: {} },
          { key: 'test', weight: 50, config: {} },
        ],
        status: 'running',
      },
    });

    const today = new Date().toISOString().slice(0, 10);
    await getExperimentMetricsCollection(db).insertMany([
      {
        experimentKey: 'exp-winner',
        variantKey: 'control',
        date: today,
        exposures: 500,
        engagements: { like: 25, comment: 0, share: 0, save: 0, viewLong: 0 },
        uniqueEngaged: 20,
        ctr: 0.05,
      },
      {
        experimentKey: 'exp-winner',
        variantKey: 'test',
        date: today,
        exposures: 500,
        engagements: { like: 100, comment: 20, share: 5, save: 5, viewLong: 0 },
        uniqueEngaged: 95,
        ctr: 0.26,
      },
    ]);

    const res = await app.inject({
      method: 'GET',
      url: '/admin/experiments/exp-winner/metrics',
      headers: adminHeaders,
    });
    expect(res.statusCode).toBe(200);
    expect(res.json().winner).toBe('test');
  });

  it('7. confidence reflects sample size (low < 100 <= medium < 1000 <= high)', async () => {
    await app.inject({
      method: 'POST',
      url: '/admin/experiments',
      headers: adminHeaders,
      payload: {
        key: 'exp-conf',
        name: 'Confidence Scale',
        variants: [
          { key: 'control', weight: 50, config: {} },
          { key: 'test', weight: 50, config: {} },
        ],
        status: 'running',
      },
    });
    const today = new Date().toISOString().slice(0, 10);
    const metricsCol = getExperimentMetricsCollection(db);

    const checkConfidence = async (ctrlExp: number, testExp: number, expected: string) => {
      await metricsCol.deleteMany({ experimentKey: 'exp-conf' });
      await metricsCol.insertMany([
        {
          experimentKey: 'exp-conf',
          variantKey: 'control',
          date: today,
          exposures: ctrlExp,
          engagements: { like: 10, comment: 0, share: 0, save: 0, viewLong: 0 },
          uniqueEngaged: 10,
          ctr: 0.1,
        },
        {
          experimentKey: 'exp-conf',
          variantKey: 'test',
          date: today,
          exposures: testExp,
          engagements: { like: 10, comment: 0, share: 0, save: 0, viewLong: 0 },
          uniqueEngaged: 10,
          ctr: 0.1,
        },
      ]);
      const res = await app.inject({
        method: 'GET',
        url: '/admin/experiments/exp-conf/metrics',
        headers: adminHeaders,
      });
      expect(res.json().confidence).toBe(expected);
    };

    await checkConfidence(50, 150, 'low');
    await checkConfidence(150, 500, 'medium');
    await checkConfidence(1200, 1500, 'high');
  });

  it('8. stopping experiment routes all users back to control and prevents restarting', async () => {
    await app.inject({
      method: 'POST',
      url: '/admin/experiments',
      headers: adminHeaders,
      payload: {
        key: 'exp-stop',
        name: 'Stop Routing',
        variants: [
          { key: 'control', weight: 50, config: {} },
          { key: 'test', weight: 50, config: { mmrLambda: 0.4 } },
        ],
        status: 'running',
      },
    });

    const expBefore = await getExperimentsCollection(db).findOne({ key: 'exp-stop' });
    // Find a user assigned to 'test' while running
    let testUser = '';
    for (let i = 0; i < 50; i += 1) {
      const candidate = `stop_u_${i}`;
      if (assignVariant(candidate, expBefore!) === 'test') {
        testUser = candidate;
        break;
      }
    }
    expect(testUser).not.toBe('');

    const stopRes = await app.inject({
      method: 'PATCH',
      url: '/admin/experiments/exp-stop',
      headers: adminHeaders,
      payload: { status: 'stopped' },
    });
    expect(stopRes.statusCode).toBe(200);
    expect(stopRes.json().status).toBe('stopped');
    expect(stopRes.json().stoppedAt).toBeTruthy();

    const expStopped = await getExperimentsCollection(db).findOne({ key: 'exp-stop' });
    expect(assignVariant(testUser, expStopped!)).toBe('control');

    const restartAttempt = await app.inject({
      method: 'PATCH',
      url: '/admin/experiments/exp-stop',
      headers: adminHeaders,
      payload: { status: 'running' },
    });
    expect(restartAttempt.statusCode).toBe(400);
  });

  it('9. applies variant config overrides (mmrLambda) in live feed calculation', async () => {
    // Variant 'test' sets very strong diversity penalty mmrLambda = 0.25 vs control 0.99
    await app.inject({
      method: 'POST',
      url: '/admin/experiments',
      headers: adminHeaders,
      payload: {
        key: 'exp-mmr-override',
        name: 'MMR Lambda Override',
        variants: [
          { key: 'control', weight: 50, config: { mmrLambda: 0.99 } },
          { key: 'test', weight: 50, config: { mmrLambda: 0.25 } },
        ],
        status: 'running',
      },
    });

    const exp = (await getExperimentsCollection(db).findOne({ key: 'exp-mmr-override' }))!;
    let controlUid = '';
    let testUid = '';
    for (let i = 0; i < 100 && (!controlUid || !testUid); i += 1) {
      const uid = `mmr_u_${i}`;
      const v = assignVariant(uid, exp);
      if (v === 'control' && !controlUid) controlUid = uid;
      if (v === 'test' && !testUid) testUid = uid;
    }

    await seedWarmViewer(controlUid);
    await seedWarmViewer(testUid);
    const [ctrlTok, testTok] = await Promise.all([
      createMockAccessToken(controlUid),
      createMockAccessToken(testUid),
    ]);

    const [ctrlRes, testRes] = await Promise.all([
      app.inject({
        method: 'GET',
        url: '/recommendations/feed?limit=9',
        headers: { authorization: `Bearer ${ctrlTok}` },
      }),
      app.inject({
        method: 'GET',
        url: '/recommendations/feed?limit=9',
        headers: { authorization: `Bearer ${testTok}` },
      }),
    ]);

    expect(ctrlRes.headers['x-rec-variant']).toBe('exp-mmr-override:control');
    expect(testRes.headers['x-rec-variant']).toBe('exp-mmr-override:test');

    const ctrlDomTop4 = ctrlRes
      .json()
      .data.slice(0, 4)
      .filter((i: any) => i.content.authorId === 'author_dominant').length;
    const testDomTop4 = testRes
      .json()
      .data.slice(0, 4)
      .filter((i: any) => i.content.authorId === 'author_dominant').length;
    expect(ctrlDomTop4).toBeGreaterThan(testDomTop4);
  });

  it('10. enforces internal admin auth on experiment endpoints', async () => {
    const res = await app.inject({
      method: 'GET',
      url: '/admin/experiments',
    });
    expect([401, 403]).toContain(res.statusCode);
  });

  it('11. rejects creating an experiment when variant weights do not sum to 100', async () => {
    const res = await app.inject({
      method: 'POST',
      url: '/admin/experiments',
      headers: adminHeaders,
      payload: {
        key: 'bad-weights',
        name: 'Invalid Sum',
        variants: [
          { key: 'control', weight: 60, config: {} },
          { key: 'test', weight: 60, config: {} },
        ],
      },
    });
    expect(res.statusCode).toBe(400);
  });

  it('12. rejects duplicate experiment keys with 409 conflict', async () => {
    const payload = {
      key: 'unique-exp-key',
      name: 'First',
      variants: [
        { key: 'control', weight: 50, config: {} },
        { key: 'test', weight: 50, config: {} },
      ],
    };
    const r1 = await app.inject({
      method: 'POST',
      url: '/admin/experiments',
      headers: adminHeaders,
      payload,
    });
    expect(r1.statusCode).toBe(201);

    const r2 = await app.inject({
      method: 'POST',
      url: '/admin/experiments',
      headers: adminHeaders,
      payload,
    });
    expect(r2.statusCode).toBe(409);
  });
});
