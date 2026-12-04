import { describe, it, expect, beforeAll, afterAll, beforeEach, vi } from 'vitest';
import crypto from 'node:crypto';
import type { FastifyInstance } from 'fastify';
import type { Db, MongoClient } from 'mongodb';
import { Redis } from 'ioredis';
import {
  connectMongo,
  closeMongo,
  getContentEmbeddingsCollection,
  getNegativeSignalsCollection,
  getRecommendationCacheLogCollection,
  getUserContentAffinityCollection,
  getUserInteractionsCollection,
  getUserSimilarityCollection,
} from '../src/plugins/mongo.js';
import { jwksService } from '../src/plugins/jwt.js';
import { env, parseEnv } from '../src/config/env.js';
import { deleteKeysByPattern } from '../src/plugins/redis.js';
import { buildApp } from '../src/app.js';
import { RecommendationService } from '../src/modules/recommendations/service.js';
import type { CoreBackendClient, CorePostItem } from '../src/modules/recommendations/core-client.js';
import {
  DEFAULT_EXPLORATION_EPSILON,
  RANKING_WEIGHTS,
} from '../src/modules/ranking/score.js';
import { DEFAULT_MMR_LAMBDA } from '../src/modules/ranking/mmr.js';
import { generateReason } from '../src/modules/ranking/reason.js';
import { getOrCreateTestAuthKeys, createMockAccessToken } from './mocks/jwt.mock.js';

function makePost(
  id: string,
  authorId: string,
  opts: {
    likes?: number;
    hoursAgo?: number;
    hashtags?: string[];
  } = {}
): CorePostItem {
  const createdAt = new Date(Date.now() - (opts.hoursAgo ?? 4) * 3_600_000).toISOString();
  return {
    postId: id,
    id,
    authorId,
    body: `REC2-5 polish test post ${id}`,
    imageUrl: null,
    mentions: [],
    hashtags: opts.hashtags ?? [`tag_${id}`],
    likeCount: opts.likes ?? 20,
    commentCount: 2,
    saveCount: 1,
    shareCount: 0,
    likedByViewer: false,
    savedByViewer: false,
    createdAt,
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

describe('Ranking Tuning, Similar Content Diversity & Debug Headers (REC2-5)', () => {
  let client: MongoClient;
  let db: Db;
  let dbName: string;
  let redis: Redis;
  let app: FastifyInstance;
  let mockCore: CoreBackendClient;

  const viewerId = 'usr_rec2_5_viewer';
  const adminId = 'usr_rec2_5_admin';
  let viewerToken: string;
  let adminToken: string;

  beforeAll(async () => {
    await closeMongo();
    dbName = `test_rec2_5_${crypto.randomUUID().replace(/-/g, '')}`;
    const conn = await connectMongo(`mongodb://localhost:27017/${dbName}`);
    client = conn.client;
    db = conn.db;
    redis = new Redis(env.REDIS_URL);

    const keys = await getOrCreateTestAuthKeys();
    jwksService.setLocalJwks(keys.jwks);
    viewerToken = await createMockAccessToken(viewerId);
    adminToken = await createMockAccessToken(adminId, { isAdmin: true, role: 'admin' });
  });

  afterAll(async () => {
    if (app) await app.close();
    await deleteKeysByPattern(redis, `feed:${viewerId}:*`);
    await deleteKeysByPattern(redis, `feed:${adminId}:*`);
    await deleteKeysByPattern(redis, `similar:post:*:${viewerId}`);
    await deleteKeysByPattern(redis, `similar:post:*:${adminId}`);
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
      getRecommendationCacheLogCollection(db).deleteMany({}),
      getNegativeSignalsCollection(db).deleteMany({}),
      deleteKeysByPattern(redis, `feed:${viewerId}:*`),
      deleteKeysByPattern(redis, `feed:${adminId}:*`),
      deleteKeysByPattern(redis, `similar:post:*:${viewerId}`),
      deleteKeysByPattern(redis, `similar:post:*:${adminId}`),
    ]);

    const feedPosts = [
      makePost('p1', 'author_1', { likes: 60, hashtags: ['ai'] }),
      makePost('p2', 'author_2', { likes: 45, hashtags: ['music'] }),
      makePost('p3', 'author_3', { likes: 30, hashtags: ['design'] }),
    ];

    // Similar content pool: 4 items from author_dup with slightly higher cosine sim,
    // plus diverse authors author_alt_1 & author_alt_2
    const similarPool: Record<string, CorePostItem> = {
      src_post: makePost('src_post', 'author_src', { hashtags: ['rust'] }),
      dup_1: makePost('dup_1', 'author_dup', { hashtags: ['systems'] }),
      dup_2: makePost('dup_2', 'author_dup', { hashtags: ['systems'] }),
      dup_3: makePost('dup_3', 'author_dup', { hashtags: ['systems'] }),
      dup_4: makePost('dup_4', 'author_dup', { hashtags: ['systems'] }),
      alt_1: makePost('alt_1', 'author_alt_1', { hashtags: ['wasm'], hoursAgo: 10 }),
      alt_2: makePost('alt_2', 'author_alt_2', { hashtags: ['linux'], hoursAgo: 12 }),
    };

    mockCore = {
      getFollowingIds: vi.fn(async () => ['author_1']),
      getBlockedIds: vi.fn(async () => []),
      getRecentImpressions: vi.fn(async () => ({ postIds: [], reelIds: [] })),
      getContentByAuthors: vi.fn(async () => ({ posts: [feedPosts[0]], reels: [] })),
      getContentBatch: vi.fn(async (postIds: string[]) => ({
        posts: postIds.map((id) => similarPool[id]).filter(Boolean),
        reels: [],
      })),
      getUsersBatch: vi.fn(async () => ({ users: [] })),
      getTrending: vi.fn(async () => ({ posts: feedPosts, reels: [] })),
      getPublicDiscovery: vi.fn(async () => ({ posts: [], reels: [] })),
      getRecentlyGainedFollowers: vi.fn(async () => ({ users: [] })),
    };

    if (app) await app.close();
    const service = new RecommendationService({ db, redis, coreClient: mockCore });
    app = await buildApp({ recommendationService: service });
  });

  it('1. tuned ranking constants and default 600s cache TTL match REC2-5 targets', () => {
    const sum =
      RANKING_WEIGHTS.velocity +
      RANKING_WEIGHTS.quality +
      RANKING_WEIGHTS.affinity +
      RANKING_WEIGHTS.recency +
      RANKING_WEIGHTS.exploration;
    expect(sum).toBeCloseTo(1.0, 10);
    expect(RANKING_WEIGHTS.affinity).toBe(0.25);
    expect(DEFAULT_EXPLORATION_EPSILON).toBe(0.08);
    expect(DEFAULT_MMR_LAMBDA).toBe(0.65);

    const parsed = parseEnv({});
    expect(parsed.CACHE_TTL_SECONDS).toBe(600);
  });

  it('2. getSimilarContent applies MMR diversity so top results span multiple creators', async () => {
    const now = new Date();
    await getContentEmbeddingsCollection(db).insertMany([
      { contentType: 'post', contentId: 'src_post', embedding: [1, 0, 0], embeddingDim: 3, updatedAt: now },
      { contentType: 'post', contentId: 'dup_1', embedding: [0.99, 0.14, 0], embeddingDim: 3, updatedAt: now },
      { contentType: 'post', contentId: 'dup_2', embedding: [0.98, 0.2, 0], embeddingDim: 3, updatedAt: now },
      { contentType: 'post', contentId: 'dup_3', embedding: [0.97, 0.24, 0], embeddingDim: 3, updatedAt: now },
      { contentType: 'post', contentId: 'dup_4', embedding: [0.96, 0.28, 0], embeddingDim: 3, updatedAt: now },
      { contentType: 'post', contentId: 'alt_1', embedding: [0.93, 0.36, 0], embeddingDim: 3, updatedAt: now },
      { contentType: 'post', contentId: 'alt_2', embedding: [0.91, 0.41, 0], embeddingDim: 3, updatedAt: now },
    ]);

    const res = await app.inject({
      method: 'GET',
      url: '/recommendations/similar-content?contentType=post&contentId=src_post&limit=4',
      headers: { authorization: `Bearer ${viewerToken}` },
    });

    expect(res.statusCode).toBe(200);
    const body = res.json() as {
      data: Array<{ content: { id: string; authorId: string }; similarity: number }>;
    };
    expect(body.data.length).toBe(4);
    expect(body.data[0].content.id).toBe('dup_1');
    const uniqueAuthors = new Set(body.data.map((item) => item.content.authorId));
    expect(uniqueAuthors.size).toBeGreaterThanOrEqual(3);
  });

  it('3. getSimilarContent filters out negative-signaled authors and content', async () => {
    const now = new Date();
    await getContentEmbeddingsCollection(db).insertMany([
      { contentType: 'post', contentId: 'src_post', embedding: [1, 0, 0], embeddingDim: 3, updatedAt: now },
      { contentType: 'post', contentId: 'dup_1', embedding: [0.99, 0.14, 0], embeddingDim: 3, updatedAt: now },
      { contentType: 'post', contentId: 'alt_1', embedding: [0.93, 0.36, 0], embeddingDim: 3, updatedAt: now },
      { contentType: 'post', contentId: 'alt_2', embedding: [0.91, 0.41, 0], embeddingDim: 3, updatedAt: now },
    ]);

    await getNegativeSignalsCollection(db).insertOne({
      userId: viewerId,
      targetType: 'author',
      targetId: 'author_dup',
      reason: 'mute_author',
      at: now,
    });

    const res = await app.inject({
      method: 'GET',
      url: '/recommendations/similar-content?contentType=post&contentId=src_post&limit=5',
      headers: { authorization: `Bearer ${viewerToken}` },
    });

    expect(res.statusCode).toBe(200);
    const body = res.json() as { data: Array<{ content: { authorId: string } }> };
    expect(body.data.some((d) => d.content.authorId === 'author_dup')).toBe(false);
    expect(body.data.length).toBe(2);
  });

  it('4. debug headers X-Rec-Cache and X-Rec-Debug are exposed only to admins', async () => {
    const regularRes = await app.inject({
      method: 'GET',
      url: '/recommendations/feed?limit=5',
      headers: { authorization: `Bearer ${viewerToken}` },
    });
    expect(regularRes.statusCode).toBe(200);
    expect(regularRes.headers['x-rec-variant']).toBe('v2');
    expect(regularRes.headers['cache-control']).toContain('private');
    expect(regularRes.headers['x-rec-cache']).toBeUndefined();
    expect(regularRes.headers['x-rec-debug']).toBeUndefined();

    const adminFirst = await app.inject({
      method: 'GET',
      url: '/recommendations/feed?limit=5',
      headers: { authorization: `Bearer ${adminToken}` },
    });
    expect(adminFirst.statusCode).toBe(200);
    expect(adminFirst.headers['x-rec-variant']).toBe('v2');
    expect(adminFirst.headers['x-rec-cache']).toBe('miss');
    expect(adminFirst.headers['x-rec-debug']).toBe('admin');

    const adminSecond = await app.inject({
      method: 'GET',
      url: '/recommendations/feed?limit=5',
      headers: { authorization: `Bearer ${adminToken}` },
    });
    expect(adminSecond.statusCode).toBe(200);
    expect(adminSecond.headers['x-rec-cache']).toBe('hit');
  });

  it('5. negative feedback invalidates cached feed so next admin request sees cache miss', async () => {
    await app.inject({
      method: 'GET',
      url: '/recommendations/feed?limit=5',
      headers: { authorization: `Bearer ${adminToken}` },
    });
    const hitCheck = await app.inject({
      method: 'GET',
      url: '/recommendations/feed?limit=5',
      headers: { authorization: `Bearer ${adminToken}` },
    });
    expect(hitCheck.headers['x-rec-cache']).toBe('hit');

    const feedbackRes = await app.inject({
      method: 'POST',
      url: '/recommendations/feedback',
      headers: { authorization: `Bearer ${adminToken}` },
      payload: {
        targetType: 'content',
        targetId: 'p1',
        reason: 'not_interested',
      },
    });
    expect(feedbackRes.statusCode).toBe(204);

    const afterFeedback = await app.inject({
      method: 'GET',
      url: '/recommendations/feed?limit=5',
      headers: { authorization: `Bearer ${adminToken}` },
    });
    expect(afterFeedback.headers['x-rec-cache']).toBe('miss');
  });

  it('6. generateReason surfaces creator engagement copy for high-affinity unfollowed authors', () => {
    const label = generateReason({
      reason: 'discovery',
      isFollowedAuthor: false,
      scoreBreakdown: {
        velocity: 0.3,
        quality: 0.9,
        affinity: 0.55,
        recency: 0.25,
        exploration: 0,
      },
      ageHours: 6,
    });
    expect(label).toBe('From creators you engage with');
  });
});
