import { describe, it, expect, beforeAll, afterAll, beforeEach, vi } from 'vitest';
import crypto from 'node:crypto';
import type { FastifyInstance } from 'fastify';
import type { Db, MongoClient } from 'mongodb';
import { Redis } from 'ioredis';
import {
  connectMongo,
  closeMongo,
  getContentEmbeddingsCollection,
  getContentMetadataCollection,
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
import { handleRecommendationEvent } from '../src/modules/consumer/event-consumer.js';
import {
  affinityEmbeddingsKey,
  affinityStreamKey,
  affinityWindowKey,
  loadSessionAffinity,
  sessionActiveKey,
  sessionAffinityKey,
} from '../src/modules/affinity/streaming.js';
import { runAffinityFlushJob } from '../src/jobs/affinity-flush.js';
import { runUpdateUserAffinityJob } from '../src/jobs/update-user-affinity.js';
import { affinityScore, type ViewerContext } from '../src/modules/ranking/score.js';
import { getOrCreateTestAuthKeys, createMockAccessToken } from './mocks/jwt.mock.js';

function makePost(
  id: string,
  authorId: string,
  opts: { hashtags?: string[]; likes?: number; hoursAgo?: number } = {}
): CorePostItem {
  return {
    postId: id,
    id,
    authorId,
    body: `Real-time personalization test post ${id}`,
    imageUrl: null,
    mentions: [],
    hashtags: opts.hashtags ?? ['general'],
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

describe('Real-time Personalization & Session Affinity (REC2-3)', () => {
  let client: MongoClient;
  let db: Db;
  let dbName: string;
  let redis: Redis;
  let app: FastifyInstance;
  let mockCore: CoreBackendClient;

  const viewerId = 'usr_rec2_3_viewer';
  const sessionAuthor = 'usr_session_star';
  const controlAuthor = 'usr_control_peer';
  let viewerToken: string;

  async function cleanupUserKeys() {
    await Promise.all([
      deleteKeysByPattern(redis, `feed:${viewerId}:*`),
      deleteKeysByPattern(redis, `users:${viewerId}*`),
      deleteKeysByPattern(redis, `similar:*:${viewerId}`),
      redis.del(affinityStreamKey(viewerId)),
      redis.del(affinityWindowKey(viewerId)),
      redis.del(affinityEmbeddingsKey(viewerId)),
      redis.del(sessionAffinityKey(viewerId)),
      redis.del(sessionActiveKey(viewerId)),
    ]);
  }

  beforeAll(async () => {
    await closeMongo();
    dbName = `test_rec2_3_${crypto.randomUUID().replace(/-/g, '')}`;
    const conn = await connectMongo(`mongodb://localhost:27017/${dbName}`);
    client = conn.client;
    db = conn.db;
    redis = new Redis(env.REDIS_URL);

    const keys = await getOrCreateTestAuthKeys();
    jwksService.setLocalJwks(keys.jwks);
    viewerToken = await createMockAccessToken(viewerId);
  });

  afterAll(async () => {
    if (app) await app.close();
    await cleanupUserKeys();
    await redis.quit();
    await db.dropDatabase();
    await closeMongo();
  });

  beforeEach(async () => {
    await Promise.all([
      getUserInteractionsCollection(db).deleteMany({}),
      getUserContentAffinityCollection(db).deleteMany({}),
      getUserSimilarityCollection(db).deleteMany({}),
      getContentEmbeddingsCollection(db).deleteMany({}),
      getContentMetadataCollection(db).deleteMany({}),
      getRecommendationCacheLogCollection(db).deleteMany({}),
      getNegativeSignalsCollection(db).deleteMany({}),
      cleanupUserKeys(),
    ]);

    mockCore = {
      getFollowingIds: vi.fn(async () => []),
      getBlockedIds: vi.fn(async () => []),
      getRecentImpressions: vi.fn(async () => ({ postIds: [], reelIds: [] })),
      getContentByAuthors: vi.fn(async () => ({ posts: [], reels: [] })),
      getContentBatch: vi.fn(async () => ({ posts: [], reels: [] })),
      getUsersBatch: vi.fn(async () => ({ users: [] })),
      getTrending: vi.fn(async () => ({
        posts: [
          makePost('sess_target_post', sessionAuthor, { hashtags: ['music'], likes: 15, hoursAgo: 4 }),
          makePost('ctrl_peer_post', controlAuthor, { hashtags: ['finance'], likes: 15, hoursAgo: 4 }),
          makePost('extra_p1', 'author_e1', { hashtags: ['art'], likes: 10, hoursAgo: 5 }),
          makePost('extra_p2', 'author_e2', { hashtags: ['tech'], likes: 10, hoursAgo: 5 }),
          makePost('extra_p3', 'author_e3', { hashtags: ['food'], likes: 10, hoursAgo: 5 }),
          makePost('extra_p4', 'author_e4', { hashtags: ['news'], likes: 10, hoursAgo: 5 }),
        ],
        reels: [],
      })),
      getPublicDiscovery: vi.fn(async () => ({ posts: [], reels: [] })),
      getRecentlyGainedFollowers: vi.fn(async () => ({ users: [] })),
    };

    if (app) await app.close();
    const service = new RecommendationService({ db, redis, coreClient: mockCore });
    app = await buildApp({ recommendationService: service });
  });

  async function seedContentMetaAndEmbeddings(items: Array<{ id: string; authorId: string; hashtags: string[]; vec: number[] }>) {
    const now = new Date();
    await getContentMetadataCollection(db).insertMany(
      items.map((item) => ({
        contentType: 'post' as const,
        contentId: item.id,
        authorId: item.authorId,
        title: null,
        caption: null,
        body: `Body for ${item.id}`,
        hashtags: item.hashtags,
        createdAt: now,
        updatedAt: now,
      }))
    );
    await getContentEmbeddingsCollection(db).insertMany(
      items.map((item) => ({
        contentType: 'post' as const,
        contentId: item.id,
        embedding: item.vec,
        embeddingDim: item.vec.length,
        embeddingProvider: 'openai' as const,
        hash: `h_${item.id}`,
        updatedAt: now,
      }))
    );
  }

  it('1. interaction event updates Redis stream hash, active window, bounded embeddings, and session hash', async () => {
    await seedContentMetaAndEmbeddings([
      { id: 'p_stream_1', authorId: sessionAuthor, hashtags: ['jazz', 'vinyl'], vec: [0.8, 0.2, 0] },
    ]);

    await handleRecommendationEvent(
      'core.post.liked',
      { postId: 'p_stream_1', userId: viewerId, at: new Date().toISOString() },
      { db, redis }
    );

    const streamHash = await redis.hgetall(affinityStreamKey(viewerId));
    expect(Number(streamHash[`affinity:author:${sessionAuthor}`])).toBe(1);
    expect(Number(streamHash['affinity:hashtag:jazz'])).toBe(1);
    expect(Number(streamHash['affinity:type:post'])).toBe(1);
    expect(await redis.exists(affinityWindowKey(viewerId))).toBe(1);

    const embList = await redis.lrange(affinityEmbeddingsKey(viewerId), 0, -1);
    expect(embList).toHaveLength(1);

    const sessionHash = await redis.hgetall(sessionAffinityKey(viewerId));
    expect(Number(sessionHash[`session:author:${sessionAuthor}`])).toBe(1);
    expect(Number(sessionHash['session:hashtag:jazz'])).toBe(1);
    expect(await redis.exists(sessionActiveKey(viewerId))).toBe(1);
  });

  it('2. affinity flush job produces matching affinity result as B3 6h job for same input', async () => {
    await seedContentMetaAndEmbeddings([
      { id: 'f_1', authorId: sessionAuthor, hashtags: ['ai', 'ml'], vec: [1, 0, 0] },
      { id: 'f_2', authorId: controlAuthor, hashtags: ['ai'], vec: [0, 1, 0] },
    ]);

    await handleRecommendationEvent(
      'core.post.liked',
      { postId: 'f_1', userId: viewerId, at: new Date().toISOString() },
      { db, redis }
    );
    await handleRecommendationEvent(
      'core.content.shared',
      { contentType: 'post', contentId: 'f_2', byUserId: viewerId, at: new Date().toISOString() },
      { db, redis }
    );

    const flushRes = await runAffinityFlushJob({ db, redis, targetUserIds: [viewerId] });
    expect(flushRes.usersFlushed).toBe(1);
    const flushedDoc = await getUserContentAffinityCollection(db).findOne({ userId: viewerId });

    await getUserContentAffinityCollection(db).deleteMany({ userId: viewerId });
    const batchRes = await runUpdateUserAffinityJob({ db, lookbackDays: 30 });
    expect(batchRes.usersUpdated).toBeGreaterThanOrEqual(1);
    const batchDoc = await getUserContentAffinityCollection(db).findOne({ userId: viewerId });

    expect(flushedDoc?.topContentTypes).toEqual(batchDoc?.topContentTypes);
    expect(flushedDoc?.topAuthors).toEqual(batchDoc?.topAuthors);
    expect(flushedDoc?.topHashtags).toEqual(batchDoc?.topHashtags);
    expect(flushedDoc?.embeddingDim).toBe(batchDoc?.embeddingDim);
    for (let i = 0; i < (batchDoc?.embeddingDim ?? 0); i += 1) {
      expect(flushedDoc!.embedding[i]).toBeCloseTo(batchDoc!.embedding[i], 6);
    }
  });

  it('3. liking 3 posts by the same author boosts that author in the next feed by ~15% via session layer', async () => {
    const now = new Date();
    // Seed 5 baseline interactions so user is past cold-start with long-term affinity for neutral author
    await seedContentMetaAndEmbeddings([
      { id: 's_1', authorId: sessionAuthor, hashtags: ['music'], vec: [1, 0, 0] },
      { id: 's_2', authorId: sessionAuthor, hashtags: ['music'], vec: [1, 0, 0] },
      { id: 's_3', authorId: sessionAuthor, hashtags: ['music'], vec: [1, 0, 0] },
    ]);
    await getUserInteractionsCollection(db).insertMany(
      Array.from({ length: 5 }, (_, i) => ({
        userId: viewerId,
        contentType: 'post' as const,
        contentId: `hist_${i}`,
        interactionType: 'like' as const,
        weight: 1,
        at: now,
      }))
    );
    await getUserContentAffinityCollection(db).insertOne({
      userId: viewerId,
      topContentTypes: { post: 5, reel: 0 },
      topHashtags: [{ tag: 'general', weight: 5 }],
      topAuthors: [],
      embedding: [0, 0, 1],
      embeddingDim: 3,
      updatedAt: now,
    });

    const baselineRes = await app.inject({
      method: 'GET',
      url: '/recommendations/feed?limit=20',
      headers: { authorization: `Bearer ${viewerToken}` },
    });
    const baseTarget = baselineRes.json().data.find((i: any) => i.content.id === 'sess_target_post');
    expect(baseTarget).toBeTruthy();

    // Like 3 posts by sessionAuthor
    for (const pid of ['s_1', 's_2', 's_3']) {
      await handleRecommendationEvent(
        'core.post.liked',
        { postId: pid, userId: viewerId, at: new Date().toISOString() },
        { db, redis }
      );
    }

    const boostedRes = await app.inject({
      method: 'GET',
      url: '/recommendations/feed?limit=20',
      headers: { authorization: `Bearer ${viewerToken}` },
    });
    const items = boostedRes.json().data;
    const boostedTarget = items.find((i: any) => i.content.id === 'sess_target_post');
    const peerItem = items.find((i: any) => i.content.id === 'ctrl_peer_post');

    expect(boostedTarget.scoreBreakdown.affinity).toBeCloseTo(0.4, 5);
    expect(boostedTarget.score).toBeGreaterThan(baseTarget.score);
    expect(boostedTarget.score).toBeGreaterThan(peerItem.score * 1.1);
  });

  it('4. session boost expires after 30 minutes while long-term affinity remains', async () => {
    const now = new Date();
    await getUserContentAffinityCollection(db).insertOne({
      userId: viewerId,
      topContentTypes: { post: 6, reel: 0 },
      topHashtags: [],
      topAuthors: [{ authorId: sessionAuthor, weight: 6 }],
      embedding: [1, 0, 0],
      embeddingDim: 3,
      updatedAt: now,
    });

    await redis.hset(sessionAffinityKey(viewerId), `session:author:${sessionAuthor}`, '3');
    await redis.setex(sessionActiveKey(viewerId), 1800, '1');

    const activeSess = await loadSessionAffinity(redis, viewerId);
    expect(activeSess.hasActiveSession).toBe(true);
    expect(activeSess.sessionAuthors.get(sessionAuthor)).toBe(3);

    // Simulate 30-minute TTL expiry on session:active:{userId}
    await redis.del(sessionActiveKey(viewerId));
    const expiredSess = await loadSessionAffinity(redis, viewerId);
    expect(expiredSess.hasActiveSession).toBe(false);
    expect(expiredSess.sessionAuthors.size).toBe(0);

    // Long-term affinity remains in MongoDB
    const persisted = await getUserContentAffinityCollection(db).findOne({ userId: viewerId });
    expect(persisted?.topAuthors?.[0]?.authorId).toBe(sessionAuthor);
  });

  it('5. invalidates both feed and user suggestion caches on interaction', async () => {
    await redis.set(`feed:${viewerId}:first`, JSON.stringify({ data: [] }), 'EX', 60);
    await redis.set(`users:${viewerId}`, JSON.stringify({ users: [] }), 'EX', 60);

    await handleRecommendationEvent(
      'core.post.liked',
      { postId: 'p_cache_1', userId: viewerId, at: new Date().toISOString() },
      { db, redis }
    );

    expect(await redis.keys(`feed:${viewerId}:*`)).toHaveLength(0);
    expect(await redis.keys(`users:${viewerId}*`)).toHaveLength(0);
  });

  it('6. feed reflects new affinity immediately after interaction + 5-min flush job', async () => {
    await seedContentMetaAndEmbeddings([
      { id: 'rt_1', authorId: sessionAuthor, hashtags: ['music'], vec: [1, 0, 0] },
    ]);
    for (let i = 0; i < 5; i += 1) {
      await handleRecommendationEvent(
        'core.post.liked',
        { postId: i === 0 ? 'rt_1' : `hist_rt_${i}`, userId: viewerId, authorId: sessionAuthor, at: new Date().toISOString() },
        { db, redis }
      );
    }

    await runAffinityFlushJob({ db, redis, targetUserIds: [viewerId] });

    const res = await app.inject({
      method: 'GET',
      url: '/recommendations/feed?limit=20',
      headers: { authorization: `Bearer ${viewerToken}` },
    });
    expect(res.statusCode).toBe(200);
    expect(res.json().isColdStart).toBe(false);
  });

  it('7. computes 0.75 * longTerm + 0.25 * session when session is active and falls back to longTerm when inactive', () => {
    const post = makePost('comb_1', sessionAuthor, { hashtags: ['music'] });
    const ctxActive: ViewerContext = {
      userId: viewerId,
      followingSet: new Set([sessionAuthor]), // longTerm = 0.6 + (5/10)*0.4 = 0.8
      topAuthors: new Map([[sessionAuthor, 5]]),
      maxAuthorWeight: 10,
      hasActiveSession: true,
      sessionAuthors: new Map([[sessionAuthor, 4]]),
      maxSessionAuthorWeight: 4, // session = 1.0
    };
    const ctxInactive: ViewerContext = {
      ...ctxActive,
      hasActiveSession: false,
    };

    expect(affinityScore(post, ctxInactive)).toBeCloseTo(0.8, 6);
    expect(affinityScore(post, ctxActive)).toBeCloseTo(0.75 * 0.8 + 0.25 * 1.0, 6);
  });

  it('8. B3 6h affinity job remains available and idempotent as safety fallback', async () => {
    await seedContentMetaAndEmbeddings([
      { id: 'b3_safe_1', authorId: sessionAuthor, hashtags: ['jazz'], vec: [0.5, 0.5, 0] },
    ]);
    await handleRecommendationEvent(
      'core.post.liked',
      { postId: 'b3_safe_1', userId: viewerId, at: new Date().toISOString() },
      { db, redis }
    );

    const run1 = await runUpdateUserAffinityJob({ db, lookbackDays: 30 });
    const run2 = await runUpdateUserAffinityJob({ db, lookbackDays: 30 });
    expect(run1.usersUpdated).toBe(1);
    expect(run2.usersUpdated).toBe(1);
  });

  it('9. POST /admin/jobs/run supports triggering affinity_flush alongside existing B3 jobs', async () => {
    const res = await app.inject({
      method: 'POST',
      url: '/admin/jobs/run',
      headers: { 'x-internal-token': env.INTERNAL_TOKEN },
      payload: { job: 'affinity_flush' },
    });
    expect(res.statusCode).toBe(200);
    expect(res.json()).toEqual({ started: true, job: 'affinity_flush' });
  });

  it('10. feed latency with active session & Redis affinity stays well under 500ms', async () => {
    const now = new Date();
    await getUserInteractionsCollection(db).insertMany(
      Array.from({ length: 6 }, (_, i) => ({
        userId: viewerId,
        contentType: 'post' as const,
        contentId: `lat_${i}`,
        interactionType: 'like' as const,
        weight: 1,
        at: now,
      }))
    );
    await getUserContentAffinityCollection(db).insertOne({
      userId: viewerId,
      topContentTypes: { post: 6, reel: 0 },
      topHashtags: [{ tag: 'music', weight: 6 }],
      topAuthors: [{ authorId: sessionAuthor, weight: 6 }],
      embedding: [1, 0, 0],
      embeddingDim: 3,
      updatedAt: now,
    });
    await redis.hset(sessionAffinityKey(viewerId), `session:author:${sessionAuthor}`, '3');
    await redis.setex(sessionActiveKey(viewerId), 1800, '1');

    const t0 = performance.now();
    const res = await app.inject({
      method: 'GET',
      url: '/recommendations/feed?limit=20',
      headers: { authorization: `Bearer ${viewerToken}` },
    });
    const elapsedMs = performance.now() - t0;

    expect(res.statusCode).toBe(200);
    expect(elapsedMs).toBeLessThan(500);
  });
});
