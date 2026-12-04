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
import { env } from '../src/config/env.js';
import { deleteKeysByPattern } from '../src/plugins/redis.js';
import { buildApp } from '../src/app.js';
import { RecommendationService } from '../src/modules/recommendations/service.js';
import type { CoreBackendClient, CorePostItem } from '../src/modules/recommendations/core-client.js';
import { mmrRerank, MMR_LAMBDA_REDIS_KEY } from '../src/modules/ranking/mmr.js';
import { generateReason } from '../src/modules/ranking/reason.js';
import { handleRecommendationEvent } from '../src/modules/consumer/event-consumer.js';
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
    body: `Diversity & negative signal test post ${id}`,
    imageUrl: null,
    mentions: [],
    hashtags: opts.hashtags ?? ['tech'],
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

describe('Diversity, Reason Labels & Negative Signals (REC2-2)', () => {
  let client: MongoClient;
  let db: Db;
  let dbName: string;
  let redis: Redis;
  let app: FastifyInstance;
  let mockCore: CoreBackendClient;

  const viewerId = 'usr_rec2_2_viewer';
  let viewerToken: string;

  beforeAll(async () => {
    await closeMongo();
    dbName = `test_rec2_2_${crypto.randomUUID().replace(/-/g, '')}`;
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
    await deleteKeysByPattern(redis, `users:${viewerId}*`);
    await deleteKeysByPattern(redis, `ratelimit:rec_feedback:${viewerId}*`);
    await redis.del(MMR_LAMBDA_REDIS_KEY).catch(() => {});
    await redis.del('nebron.events').catch(() => {});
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
      deleteKeysByPattern(redis, `users:${viewerId}*`),
      deleteKeysByPattern(redis, `ratelimit:rec_feedback:${viewerId}*`),
      redis.del(MMR_LAMBDA_REDIS_KEY),
    ]);

    const sameAuthorSpamPosts = Array.from({ length: 8 }, (_, i) =>
      makePost(`spam_a_${i}`, 'author_monopoly', {
        likes: 90 - i,
        hashtags: [`tag_${i}`],
        hoursAgo: 3 + i,
      })
    );
    const diversePosts = [
      makePost('div_1', 'author_b', { likes: 75, hashtags: ['cooking'], hoursAgo: 4 }),
      makePost('div_2', 'author_c', { likes: 70, hashtags: ['music'], hoursAgo: 5 }),
      makePost('div_3', 'author_d', { likes: 65, hashtags: ['travel'], hoursAgo: 6 }),
      makePost('topic_blocked', 'author_e', { likes: 85, hashtags: ['spoilers'], hoursAgo: 2 }),
      makePost('global_neg_target', 'author_f', { likes: 50, hashtags: ['news'], hoursAgo: 3 }),
    ];

    mockCore = {
      getFollowingIds: vi.fn(async () => ['author_monopoly']),
      getBlockedIds: vi.fn(async () => []),
      getRecentImpressions: vi.fn(async () => ({ postIds: [], reelIds: [] })),
      getContentByAuthors: vi.fn(async () => ({ posts: sameAuthorSpamPosts, reels: [] })),
      getContentBatch: vi.fn(async () => ({ posts: [], reels: [] })),
      getUsersBatch: vi.fn(async (ids) => ({
        users: ids.map((id) => ({
          userId: id,
          username: `name_${id}`,
          name: `Display ${id}`,
          avatarUrl: null,
          verified: false,
          isPrivate: false,
          followerCount: 12,
        })),
      })),
      getTrending: vi.fn(async () => ({ posts: diversePosts, reels: [] })),
      getPublicDiscovery: vi.fn(async () => ({ posts: [], reels: [] })),
      getRecentlyGainedFollowers: vi.fn(async () => ({ users: [] })),
    };

    if (app) await app.close();
    const service = new RecommendationService({ db, redis, coreClient: mockCore });
    app = await buildApp({ recommendationService: service });
  });

  async function seedWarmUser() {
    const now = new Date();
    const ix = Array.from({ length: 6 }, (_, i) => ({
      userId: viewerId,
      contentType: 'post' as const,
      contentId: `ix_${i}`,
      interactionType: 'like' as const,
      weight: 1,
      at: now,
    }));
    await getUserInteractionsCollection(db).insertMany(ix);
    await getUserContentAffinityCollection(db).insertOne({
      userId: viewerId,
      topContentTypes: { post: 6, reel: 0 },
      topHashtags: [],
      topAuthors: [{ authorId: 'author_monopoly', weight: 6 }],
      embedding: [1, 0, 0],
      embeddingDim: 3,
      updatedAt: now,
    });
  }

  it('1. mmrRerank preserves top-1 relevance item unchanged vs no-MMR', () => {
    const candidates = [
      { score: 0.95, contentType: 'post' as const, authorId: 'a1', hashtags: ['ai'], createdAt: new Date().toISOString() },
      { score: 0.90, contentType: 'post' as const, authorId: 'a1', hashtags: ['ai'], createdAt: new Date().toISOString() },
      { score: 0.85, contentType: 'post' as const, authorId: 'a2', hashtags: ['music'], createdAt: new Date().toISOString() },
    ];
    const noMmr = [...candidates].sort((a, b) => b.score - a.score);
    const withMmr = mmrRerank(candidates, 0.7, 3);
    expect(withMmr[0]).toEqual(noMmr[0]);
  });

  it('2. mmrRerank reduces author concentration in top items', () => {
    const baseMs = Date.now();
    const candidates = [
      ...Array.from({ length: 8 }, (_, i) => ({
        id: `a_${i}`,
        score: 0.95 - i * 0.005,
        contentType: 'post' as const,
        authorId: 'dominant_author',
        hashtags: [`dom_${i}`],
        createdAt: new Date(baseMs - (i + 1) * 7_200_000).toISOString(),
      })),
      ...Array.from({ length: 8 }, (_, i) => ({
        id: `other_${i}`,
        score: 0.945 - i * 0.005,
        contentType: 'post' as const,
        authorId: `author_${i}`,
        hashtags: [`other_${i}`],
        createdAt: new Date(baseMs - (i + 10) * 7_200_000).toISOString(),
      })),
    ];

    const reranked = mmrRerank(candidates, 0.7, 10);
    const dominantCountInTop5 = reranked.slice(0, 5).filter((c) => c.authorId === 'dominant_author').length;
    expect(reranked[0].authorId).toBe('dominant_author');
    expect(reranked[1].authorId).not.toBe('dominant_author');
    expect(dominantCountInTop5).toBeLessThan(3);
  });

  it('3. generateReason returns labels matching dominant signal', () => {
    const baseBreakdown = { velocity: 0.2, quality: 1, affinity: 0.2, recency: 0.2, exploration: 0 };
    expect(
      generateReason({
        reason: 'following',
        isFollowedAuthor: true,
        scoreBreakdown: baseBreakdown,
        ageHours: 5,
      })
    ).toBe('From someone you follow');

    expect(
      generateReason({
        reason: 'trending',
        isFollowedAuthor: false,
        scoreBreakdown: { ...baseBreakdown, velocity: 0.95 },
        velocityPercentile: 0.95,
        ageHours: 5,
      })
    ).toBe('Trending now');

    expect(
      generateReason({
        reason: 'similar_interest',
        isFollowedAuthor: false,
        scoreBreakdown: baseBreakdown,
        similarityScore: 0.82,
        ageHours: 5,
      })
    ).toBe('Because you liked similar content');

    expect(
      generateReason({
        reason: 'discovery',
        isFollowedAuthor: false,
        scoreBreakdown: baseBreakdown,
        ageHours: 1,
      })
    ).toBe('New from the last few hours');

    expect(
      generateReason({
        reason: 'discovery',
        isFollowedAuthor: false,
        scoreBreakdown: { ...baseBreakdown, exploration: 1 },
        ageHours: 10,
      })
    ).toBe('New to you');

    expect(
      generateReason({
        reason: 'discovery',
        isFollowedAuthor: false,
        scoreBreakdown: baseBreakdown,
        ageHours: 10,
      })
    ).toBe('Popular in your network');
  });

  it('4. POST /recommendations/feedback upserts idempotently and invalidates feed cache', async () => {
    await seedWarmUser();
    await app.inject({
      method: 'GET',
      url: '/recommendations/feed?limit=20',
      headers: { authorization: `Bearer ${viewerToken}` },
    });
    const cachedBefore = await redis.keys(`feed:${viewerId}:*`);
    expect(cachedBefore.length).toBeGreaterThan(0);

    const first = await app.inject({
      method: 'POST',
      url: '/recommendations/feedback',
      headers: { authorization: `Bearer ${viewerToken}` },
      payload: { targetType: 'content', targetId: 'div_1', reason: 'not_interested' },
    });
    expect(first.statusCode).toBe(204);

    const second = await app.inject({
      method: 'POST',
      url: '/recommendations/feedback',
      headers: { authorization: `Bearer ${viewerToken}` },
      payload: { targetType: 'content', targetId: 'div_1', reason: 'show_fewer_like_this' },
    });
    expect(second.statusCode).toBe(204);

    const rows = await getNegativeSignalsCollection(db).find({ userId: viewerId }).toArray();
    expect(rows).toHaveLength(1);
    expect(rows[0].reason).toBe('show_fewer_like_this');

    const cachedAfter = await redis.keys(`feed:${viewerId}:*`);
    expect(cachedAfter).toHaveLength(0);
  });

  it('5. GET and DELETE /recommendations/feedback manage signals accurately', async () => {
    await app.inject({
      method: 'POST',
      url: '/recommendations/feedback',
      headers: { authorization: `Bearer ${viewerToken}` },
      payload: { targetType: 'author', targetId: 'author_monopoly', reason: 'mute_author' },
    });

    const listRes = await app.inject({
      method: 'GET',
      url: '/recommendations/feedback',
      headers: { authorization: `Bearer ${viewerToken}` },
    });
    expect(listRes.statusCode).toBe(200);
    const listBody = listRes.json();
    expect(listBody.data).toHaveLength(1);
    expect(listBody.data[0].targetType).toBe('author');
    expect(listBody.data[0].targetId).toBe('author_monopoly');
    expect(listBody.data[0].author?.username).toBe('name_author_monopoly');

    const delRes = await app.inject({
      method: 'DELETE',
      url: '/recommendations/feedback/author/author_monopoly',
      headers: { authorization: `Bearer ${viewerToken}` },
    });
    expect(delRes.statusCode).toBe(204);

    const afterList = await app.inject({
      method: 'GET',
      url: '/recommendations/feedback',
      headers: { authorization: `Bearer ${viewerToken}` },
    });
    expect(afterList.json().data).toHaveLength(0);
  });

  it('6. filtered content is removed from feed on next request and restored after DELETE undo', async () => {
    await seedWarmUser();
    await app.inject({
      method: 'POST',
      url: '/recommendations/feedback',
      headers: { authorization: `Bearer ${viewerToken}` },
      payload: { targetType: 'content', targetId: 'div_1', reason: 'not_interested' },
    });

    const filteredRes = await app.inject({
      method: 'GET',
      url: '/recommendations/feed?limit=20',
      headers: { authorization: `Bearer ${viewerToken}` },
    });
    const idsHidden = filteredRes.json().data.map((i: any) => i.content.id);
    expect(idsHidden).not.toContain('div_1');

    await app.inject({
      method: 'DELETE',
      url: '/recommendations/feedback/content/div_1',
      headers: { authorization: `Bearer ${viewerToken}` },
    });

    const restoredRes = await app.inject({
      method: 'GET',
      url: '/recommendations/feed?limit=20',
      headers: { authorization: `Bearer ${viewerToken}` },
    });
    const idsRestored = restoredRes.json().data.map((i: any) => i.content.id);
    expect(idsRestored).toContain('div_1');
  });

  it('7. muted author content is removed completely from feed', async () => {
    await seedWarmUser();
    await app.inject({
      method: 'POST',
      url: '/recommendations/feedback',
      headers: { authorization: `Bearer ${viewerToken}` },
      payload: { targetType: 'author', targetId: 'author_monopoly', reason: 'mute_author' },
    });

    const res = await app.inject({
      method: 'GET',
      url: '/recommendations/feed?limit=20',
      headers: { authorization: `Bearer ${viewerToken}` },
    });
    const authors = res.json().data.map((i: any) => i.content.authorId);
    expect(authors).not.toContain('author_monopoly');
  });

  it('8. topic mute filters items containing that hashtag', async () => {
    await seedWarmUser();
    await app.inject({
      method: 'POST',
      url: '/recommendations/feedback',
      headers: { authorization: `Bearer ${viewerToken}` },
      payload: { targetType: 'topic', targetId: '#Spoilers', reason: 'show_fewer_like_this' },
    });

    const res = await app.inject({
      method: 'GET',
      url: '/recommendations/feed?limit=20',
      headers: { authorization: `Bearer ${viewerToken}` },
    });
    const ids = res.json().data.map((i: any) => i.content.id);
    expect(ids).not.toContain('topic_blocked');
  });

  it('9. core.rec.feedback consumer event invalidates feed cache', async () => {
    await redis.set(`feed:${viewerId}:first`, JSON.stringify({ cached: true }), 'EX', 60);
    await handleRecommendationEvent(
      'core.rec.feedback',
      { userId: viewerId, targetType: 'content', targetId: 'div_1', reason: 'not_interested' },
      { db, redis }
    );
    const remaining = await redis.keys(`feed:${viewerId}:*`);
    expect(remaining).toHaveLength(0);
  });

  it('10. feedback rate limiter rejects the 31st request within a minute with 429', async () => {
    for (let i = 0; i < 30; i += 1) {
      const ok = await app.inject({
        method: 'GET',
        url: '/recommendations/feedback',
        headers: { authorization: `Bearer ${viewerToken}` },
      });
      expect(ok.statusCode).toBe(200);
    }
    const limited = await app.inject({
      method: 'GET',
      url: '/recommendations/feedback',
      headers: { authorization: `Bearer ${viewerToken}` },
    });
    expect(limited.statusCode).toBe(429);
    expect(Number(limited.headers['retry-after'])).toBeGreaterThanOrEqual(1);
  });

  it('11. content with 5+ unique show_fewer_like_this signals receives -0.2 quality penalty globally', async () => {
    await seedWarmUser();
    await getNegativeSignalsCollection(db).insertMany(
      ['u1', 'u2', 'u3', 'u4', 'u5'].map((uid) => ({
        userId: uid,
        targetType: 'content' as const,
        targetId: 'global_neg_target',
        reason: 'show_fewer_like_this' as const,
        at: new Date(),
      }))
    );

    const res = await app.inject({
      method: 'GET',
      url: '/recommendations/feed?limit=20',
      headers: { authorization: `Bearer ${viewerToken}` },
    });
    expect(res.statusCode).toBe(200);
    const target = res.json().data.find((i: any) => i.content.id === 'global_neg_target');
    expect(target).toBeTruthy();
    expect(target.scoreBreakdown.quality).toBeCloseTo(0.8, 5);
  });

  it('12. feed response preserves valid shape and populates reasonLabel on every item', async () => {
    await seedWarmUser();
    const res = await app.inject({
      method: 'GET',
      url: '/recommendations/feed?limit=20',
      headers: { authorization: `Bearer ${viewerToken}` },
    });
    expect(res.statusCode).toBe(200);
    const body = res.json();
    expect(Array.isArray(body.data)).toBe(true);
    expect(body.data.length).toBeGreaterThan(0);

    for (const item of body.data) {
      expect(typeof item.reasonLabel).toBe('string');
      expect(item.reasonLabel.length).toBeGreaterThan(0);
      expect(item.scoreBreakdown).toBeTruthy();
    }
  });
});
