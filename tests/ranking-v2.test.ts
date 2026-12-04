import { describe, it, expect, beforeAll, afterAll, beforeEach, vi } from 'vitest';
import crypto from 'node:crypto';
import type { FastifyInstance } from 'fastify';
import type { Db, MongoClient } from 'mongodb';
import { Redis } from 'ioredis';
import {
  connectMongo,
  closeMongo,
  getContentEmbeddingsCollection,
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
import {
  RANKING_WEIGHTS,
  affinityScore,
  computeRankingScore,
  qualityScore,
  recencyScore,
  velocityScore,
  type ViewerContext,
} from '../src/modules/ranking/score.js';
import { blend } from '../src/modules/recommendations/feed.js';
import { REC_EXPOSURES_STREAM } from '../src/modules/analytics/exposure.js';
import { handleRecommendationEvent } from '../src/modules/consumer/event-consumer.js';
import { getOrCreateTestAuthKeys, createMockAccessToken } from './mocks/jwt.mock.js';

function makeCandidatePost(
  id: string,
  authorId: string,
  opts: {
    likes?: number;
    comments?: number;
    shares?: number;
    saves?: number;
    hoursAgo?: number;
    body?: string;
    imageUrl?: string | null;
    verified?: boolean;
    activeReportCount?: number;
    negativeSignalsCount?: number;
    sensitive?: boolean;
    uniqueCommenterCount?: number;
  } = {}
): CorePostItem & {
  activeReportCount?: number;
  negativeSignalsCount?: number;
  sensitive?: boolean;
  uniqueCommenterCount?: number;
} {
  const now = Date.now();
  const createdAt = new Date(now - (opts.hoursAgo ?? 2) * 3_600_000).toISOString();
  return {
    postId: id,
    id,
    authorId,
    body: opts.body ?? `Detailed ranking v2 test post content ${id}`,
    imageUrl: opts.imageUrl ?? null,
    mentions: [],
    hashtags: ['ranking', 'test'],
    likeCount: opts.likes ?? 10,
    commentCount: opts.comments ?? 2,
    saveCount: opts.saves ?? 1,
    shareCount: opts.shares ?? 0,
    activeReportCount: opts.activeReportCount ?? 0,
    negativeSignalsCount: opts.negativeSignalsCount ?? 0,
    sensitive: opts.sensitive ?? false,
    uniqueCommenterCount: opts.uniqueCommenterCount ?? 0,
    likedByViewer: false,
    savedByViewer: false,
    createdAt,
    isPrivate: false,
    author: {
      userId: authorId,
      username: `user_${authorId}`,
      name: `User ${authorId}`,
      avatarUrl: null,
      verified: opts.verified ?? false,
      isPrivate: false,
    },
  };
}

describe('Ranking v2 (REC2-1)', () => {
  let client: MongoClient;
  let db: Db;
  let dbName: string;
  let redis: Redis;
  let app: FastifyInstance;
  let mockCore: CoreBackendClient;

  const viewerId = 'usr_rec2_viewer';
  const followedAuthor = 'usr_rec2_followed';
  const randomAuthor = 'usr_rec2_random';
  let viewerToken: string;

  beforeAll(async () => {
    await closeMongo();
    dbName = `test_rec2_1_${crypto.randomUUID().replace(/-/g, '')}`;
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
    await deleteKeysByPattern(redis, `feed:${viewerId}:*`);
    await redis.del(REC_EXPOSURES_STREAM).catch(() => {});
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
      deleteKeysByPattern(redis, `feed:${viewerId}:*`),
      redis.del(REC_EXPOSURES_STREAM),
    ]);

    mockCore = {
      getFollowingIds: vi.fn(async () => [followedAuthor]),
      getBlockedIds: vi.fn(async () => []),
      getRecentImpressions: vi.fn(async () => ({ postIds: [], reelIds: [] })),
      getContentByAuthors: vi.fn(async () => ({
        posts: [
          makeCandidatePost('followed_post_1', followedAuthor, { likes: 20, hoursAgo: 2 }),
          makeCandidatePost('followed_post_2', followedAuthor, { likes: 15, hoursAgo: 3 }),
        ],
        reels: [],
      })),
      getContentBatch: vi.fn(async () => ({ posts: [], reels: [] })),
      getUsersBatch: vi.fn(async () => ({ users: [] })),
      getTrending: vi.fn(async () => ({
        posts: [
          makeCandidatePost('trend_post_1', randomAuthor, { likes: 20, hoursAgo: 2 }),
          makeCandidatePost('trend_post_2', randomAuthor, { likes: 12, hoursAgo: 3 }),
          makeCandidatePost('trend_post_3', randomAuthor, { likes: 8, hoursAgo: 4 }),
        ],
        reels: [],
      })),
      getPublicDiscovery: vi.fn(async () => ({
        posts: [makeCandidatePost('disc_post_1', 'usr_disc_1', { likes: 4, hoursAgo: 5 })],
        reels: [],
      })),
      getRecentlyGainedFollowers: vi.fn(async () => ({ users: [] })),
    };

    if (app) await app.close();
    const service = new RecommendationService({ db, redis, coreClient: mockCore });
    app = await buildApp({ recommendationService: service });
  });

  async function seedWarmViewer(topAuthorWeight = 5) {
    const now = new Date();
    const interactions = Array.from({ length: 6 }, (_, i) => ({
      userId: viewerId,
      contentType: 'post' as const,
      contentId: `ix_${i}`,
      interactionType: 'like' as const,
      weight: 1.0,
      at: now,
    }));
    await getUserInteractionsCollection(db).insertMany(interactions);
    await getUserContentAffinityCollection(db).insertOne({
      userId: viewerId,
      topContentTypes: { post: 6, reel: 0 },
      topHashtags: [{ tag: 'ranking', weight: 6 }],
      topAuthors: [{ authorId: followedAuthor, weight: topAuthorWeight }],
      embedding: [1, 0, 0],
      embeddingDim: 3,
      updatedAt: now,
    });
  }

  it('1. velocityScore increases monotonically with engagement', () => {
    const now = Date.now();
    const low = makeCandidatePost('v_low', randomAuthor, { likes: 1, comments: 0, hoursAgo: 2 });
    const mid = makeCandidatePost('v_mid', randomAuthor, { likes: 25, comments: 5, hoursAgo: 2 });
    const high = makeCandidatePost('v_high', randomAuthor, {
      likes: 200,
      comments: 40,
      shares: 20,
      saves: 15,
      hoursAgo: 2,
    });

    const sLow = velocityScore(low, now);
    const sMid = velocityScore(mid, now);
    const sHigh = velocityScore(high, now);

    expect(sLow).toBeGreaterThanOrEqual(0);
    expect(sMid).toBeGreaterThan(sLow);
    expect(sHigh).toBeGreaterThan(sMid);
    expect(sHigh).toBeLessThanOrEqual(1);
  });

  it('2. recencyScore follows expected decay curve at 0.5h, 1h, 6h, 24h, 168h, and 300h', () => {
    const now = Date.now();
    const at = (hoursAgo: number) => ({
      ...makeCandidatePost(`age_${hoursAgo}`, randomAuthor),
      createdAt: new Date(now - hoursAgo * 3_600_000).toISOString(),
    });

    expect(recencyScore(at(0.5), now)).toBe(1.0);
    expect(recencyScore(at(1), now)).toBeCloseTo(1.0, 5);
    expect(recencyScore(at(3.5), now)).toBeCloseTo(0.8, 5);
    expect(recencyScore(at(6), now)).toBeCloseTo(0.6, 5);
    expect(recencyScore(at(24), now)).toBeCloseTo(0.24, 5);
    expect(recencyScore(at(168), now)).toBe(0.05);
    expect(recencyScore(at(167.9), now)).toBeCloseTo(0.0961, 3);
    expect(recencyScore(at(300), now)).toBe(0.05);
  });

  it('3. qualityScore subtracts on active reports, negative signals, short empty body, and boosts verified + commenters', () => {
    const clean = makeCandidatePost('q_clean', randomAuthor);
    const reported = makeCandidatePost('q_rep', randomAuthor, { activeReportCount: 2 });
    const negativelySignaled = makeCandidatePost('q_neg', randomAuthor, { negativeSignalsCount: 5 });
    const shortNoMedia = makeCandidatePost('q_short', randomAuthor, { body: 'hi', imageUrl: null });
    const highQuality = makeCandidatePost('q_hq', randomAuthor, {
      verified: true,
      uniqueCommenterCount: 4,
    });

    expect(qualityScore(clean)).toBe(1.0);
    expect(qualityScore(reported)).toBeCloseTo(0.7, 5);
    expect(qualityScore(negativelySignaled)).toBeCloseTo(0.8, 5);
    expect(qualityScore(shortNoMedia)).toBeCloseTo(0.9, 5);
    expect(qualityScore(highQuality)).toBe(1.0);
    expect(
      qualityScore(
        makeCandidatePost('q_rep_ver', randomAuthor, {
          activeReportCount: 1,
          verified: true,
          uniqueCommenterCount: 3,
        })
      )
    ).toBeCloseTo(0.85, 5);
  });

  it('4. affinityScore scores followed authors higher than non-followed and zeros negative-signaled authors', () => {
    const ctx: ViewerContext = {
      userId: viewerId,
      followingSet: new Set([followedAuthor]),
      topAuthors: new Map([[followedAuthor, 10]]),
      maxAuthorWeight: 10,
      negativeSignaledAuthors: new Set(['usr_muted']),
    };

    const followedPost = makeCandidatePost('af_1', followedAuthor);
    const unknownPost = makeCandidatePost('af_2', randomAuthor);
    const mutedPost = makeCandidatePost('af_3', 'usr_muted');

    expect(affinityScore(followedPost, ctx)).toBeCloseTo(1.0, 5);
    expect(affinityScore(unknownPost, ctx)).toBeCloseTo(0.2, 5);
    expect(affinityScore(mutedPost, ctx)).toBe(0);
    expect(affinityScore(followedPost, ctx)).toBeGreaterThan(affinityScore(unknownPost, ctx));
  });

  it('5. overall ranking places followed-author content above equal-engagement random trending', async () => {
    await seedWarmViewer();
    const res = await app.inject({
      method: 'GET',
      url: '/recommendations/feed?limit=20',
      headers: { authorization: `Bearer ${viewerToken}` },
    });
    expect(res.statusCode).toBe(200);
    const body = res.json();
    expect(body.isColdStart).toBe(false);
    expect(body.data.length).toBeGreaterThanOrEqual(5);

    const followedIdx = body.data.findIndex((i: any) => i.content.id === 'followed_post_1');
    const trendingIdx = body.data.findIndex((i: any) => i.content.id === 'trend_post_1');
    expect(followedIdx).toBeGreaterThanOrEqual(0);
    expect(trendingIdx).toBeGreaterThan(followedIdx);
  });

  it('6. scoreBreakdown weighted sum equals item score', () => {
    const ctx: ViewerContext = {
      userId: viewerId,
      followingSet: new Set([followedAuthor]),
      topAuthors: new Map([[followedAuthor, 4]]),
      maxAuthorWeight: 8,
    };
    const post = makeCandidatePost('sum_1', followedAuthor, { likes: 42, comments: 5, hoursAgo: 4 });
    const res = computeRankingScore(post, ctx, 0);

    const recomputed =
      RANKING_WEIGHTS.velocity * res.scoreBreakdown.velocity +
      RANKING_WEIGHTS.quality * res.scoreBreakdown.quality +
      RANKING_WEIGHTS.affinity * res.scoreBreakdown.affinity +
      RANKING_WEIGHTS.recency * res.scoreBreakdown.recency +
      RANKING_WEIGHTS.exploration * res.scoreBreakdown.exploration;

    expect(res.score).toBeCloseTo(recomputed, 10);
  });

  it('7. epsilon-greedy boosts approximately 10% of 1000 candidates', () => {
    const ctx: ViewerContext = {
      userId: viewerId,
      followingSet: new Set(),
      topAuthors: new Map(),
      maxAuthorWeight: 0,
    };

    const candidates = Array.from({ length: 1000 }, (_, i) => ({
      contentType: 'post' as const,
      content: makeCandidatePost(`exp_${i}`, `author_${i}`),
      reason: 'discovery' as const,
    }));

    const blended = blend(candidates, ctx, { epsilon: 0.1 });
    const boostedCount = blended.filter((item) => item.scoreBreakdown.exploration === 1).length;
    expect(boostedCount).toBeGreaterThanOrEqual(60);
    expect(boostedCount).toBeLessThanOrEqual(140);
  });

  it('8. feed cache hits on repeat request, logs exposure stream, and invalidates on interaction', async () => {
    await seedWarmViewer();

    const first = await app.inject({
      method: 'GET',
      url: '/recommendations/feed?limit=10',
      headers: { authorization: `Bearer ${viewerToken}` },
    });
    expect(first.statusCode).toBe(200);
    const trendingCallsAfterFirst = (mockCore.getTrending as any).mock.calls.length;

    const exposures = await redis.xrange(REC_EXPOSURES_STREAM, '-', '+');
    expect(exposures.length).toBeGreaterThanOrEqual(1);

    const second = await app.inject({
      method: 'GET',
      url: '/recommendations/feed?limit=10',
      headers: { authorization: `Bearer ${viewerToken}` },
    });
    expect(second.statusCode).toBe(200);
    expect(second.json()).toEqual(first.json());
    expect((mockCore.getTrending as any).mock.calls.length).toBe(trendingCallsAfterFirst);

    await handleRecommendationEvent(
      'core.post.liked',
      { postId: 'trend_post_1', userId: viewerId, at: new Date().toISOString() },
      { db, redis }
    );

    await app.inject({
      method: 'GET',
      url: '/recommendations/feed?limit=10',
      headers: { authorization: `Bearer ${viewerToken}` },
    });
    expect((mockCore.getTrending as any).mock.calls.length).toBeGreaterThan(
      trendingCallsAfterFirst
    );
  });

  it('9. preserves existing /recommendations/feed contract while adding scoreBreakdown and reasonLabel', async () => {
    await seedWarmViewer();
    const res = await app.inject({
      method: 'GET',
      url: '/recommendations/feed?limit=5',
      headers: { authorization: `Bearer ${viewerToken}` },
    });
    expect(res.statusCode).toBe(200);
    const body = res.json();
    expect(body).toHaveProperty('data');
    expect(body).toHaveProperty('hasMore');
    expect(body).toHaveProperty('cursor');
    expect(body).toHaveProperty('isColdStart');

    for (const item of body.data) {
      expect(['post', 'reel']).toContain(item.contentType);
      expect(typeof item.score).toBe('number');
      expect(['following', 'similar_interest', 'trending', 'discovery']).toContain(item.reason);
      expect(item.reasonLabel === null || typeof item.reasonLabel === 'string').toBe(true);
      expect(item.scoreBreakdown).toEqual(
        expect.objectContaining({
          velocity: expect.any(Number),
          quality: expect.any(Number),
          affinity: expect.any(Number),
          recency: expect.any(Number),
          exploration: expect.any(Number),
        })
      );
    }
  });

  it('10. ranks a feed for a user following 100 authors well under 500ms', async () => {
    const hundredFollows = Array.from({ length: 100 }, (_, i) => `followed_100_${i}`);
    const hundredPosts = hundredFollows.map((a, i) =>
      makeCandidatePost(`p100_${i}`, a, { likes: i % 50, hoursAgo: 1 + (i % 12) })
    );

    (mockCore.getFollowingIds as any).mockResolvedValue(hundredFollows);
    (mockCore.getContentByAuthors as any).mockResolvedValue({ posts: hundredPosts, reels: [] });
    await seedWarmViewer();

    const start = performance.now();
    const res = await app.inject({
      method: 'GET',
      url: '/recommendations/feed?limit=20',
      headers: { authorization: `Bearer ${viewerToken}` },
    });
    const elapsedMs = performance.now() - start;

    expect(res.statusCode).toBe(200);
    expect(res.json().data).toHaveLength(20);
    expect(elapsedMs).toBeLessThan(500);
  });
});
