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
import {
  RecommendationsUnavailableError,
  type CoreBackendClient,
  type CorePostItem,
  type CoreUserItem,
} from '../src/modules/recommendations/core-client.js';
import { handleRecommendationEvent } from '../src/modules/consumer/event-consumer.js';
import { getOrCreateTestAuthKeys, createMockAccessToken } from './mocks/jwt.mock.js';

function makePost(
  id: string,
  authorId: string,
  opts: { isPrivate?: boolean; likes?: number; hoursAgo?: number } = {}
): CorePostItem {
  const createdAt = new Date(Date.now() - (opts.hoursAgo ?? 1) * 3_600_000).toISOString();
  return {
    postId: id,
    id,
    authorId,
    body: `Post ${id}`,
    imageUrl: null,
    mentions: [],
    hashtags: ['test'],
    likeCount: opts.likes ?? 10,
    commentCount: 2,
    saveCount: 1,
    shareCount: 0,
    likedByViewer: false,
    savedByViewer: false,
    createdAt,
    isPrivate: Boolean(opts.isPrivate),
    author: {
      userId: authorId,
      username: `user_${authorId}`,
      name: `User ${authorId}`,
      avatarUrl: null,
      verified: false,
      isPrivate: Boolean(opts.isPrivate),
    },
  };
}

function makeUser(userId: string, opts: { isPrivate?: boolean; followerCount?: number } = {}): CoreUserItem {
  return {
    userId,
    username: `u_${userId}`,
    name: `Name ${userId}`,
    avatarUrl: null,
    verified: false,
    isPrivate: Boolean(opts.isPrivate),
    followerCount: opts.followerCount ?? 10,
  };
}

describe('Recommendation Endpoints & Algorithms (B3-2)', () => {
  let client: MongoClient;
  let db: Db;
  let dbName: string;
  let redis: Redis;
  let mockCore: CoreBackendClient;
  let app: FastifyInstance;

  const viewerId = 'usr_rec_viewer';
  const followedAuthor = 'usr_followed_pub';
  const followedPrivateAuthor = 'usr_followed_priv';
  const blockedAuthor = 'usr_blocked_1';
  const unfollowedPrivateAuthor = 'usr_unfollowed_priv';
  const publicAuthor = 'usr_public_other';
  let viewerToken: string;

  beforeAll(async () => {
    await closeMongo();
    dbName = `test_rec_algo_${crypto.randomUUID().replace(/-/g, '')}`;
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
    await deleteKeysByPattern(redis, `similar:*:${viewerId}`);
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
      deleteKeysByPattern(redis, `users:${viewerId}*`),
      deleteKeysByPattern(redis, `similar:*:${viewerId}`),
    ]);

    mockCore = {
      getFollowingIds: vi.fn(async () => [followedAuthor, followedPrivateAuthor]),
      getBlockedIds: vi.fn(async () => [blockedAuthor]),
      getRecentImpressions: vi.fn(async () => ({ postIds: ['seen_post'], reelIds: [] })),
      getContentByAuthors: vi.fn(async () => ({
        posts: [
          makePost('follow_p1', followedAuthor, { likes: 20 }),
          makePost('follow_p_priv', followedPrivateAuthor, { isPrivate: true, likes: 15 }),
        ],
        reels: [],
      })),
      getContentBatch: vi.fn(async (postIds) => ({
        posts: postIds.map((id) => {
          if (id === 'sim_priv_unfollowed') {
            return makePost(id, unfollowedPrivateAuthor, { isPrivate: true, likes: 50 });
          }
          if (id === 'sim_own') {
            return makePost(id, viewerId, { likes: 50 });
          }
          if (id === 'sim_blocked') {
            return makePost(id, blockedAuthor, { likes: 50 });
          }
          return makePost(id, publicAuthor, { likes: 30 });
        }),
        reels: [],
      })),
      getUsersBatch: vi.fn(async (userIds) => ({
        users: userIds.map((id) => {
          if (id === unfollowedPrivateAuthor) {
            return makeUser(id, { isPrivate: true, followerCount: 100 });
          }
          return makeUser(id, { followerCount: 40 });
        }),
      })),
      getTrending: vi.fn(async () => ({
        posts: [
          makePost('trend_p1', publicAuthor, { likes: 100 }),
          makePost('trend_p2', publicAuthor, { likes: 90 }),
          makePost('own_p', viewerId, { likes: 999 }),
          makePost('blocked_p', blockedAuthor, { likes: 888 }),
          makePost('seen_post', publicAuthor, { likes: 777 }),
          makePost('priv_unfollowed_trend', unfollowedPrivateAuthor, {
            isPrivate: true,
            likes: 666,
          }),
        ],
        reels: [],
      })),
      getPublicDiscovery: vi.fn(async () => ({
        posts: [makePost('disc_p1', publicAuthor, { likes: 5 })],
        reels: [],
      })),
      getRecentlyGainedFollowers: vi.fn(async () => ({
        users: [makeUser('pop_user_1', { followerCount: 500 })],
      })),
    };

    if (app) await app.close();
    const service = new RecommendationService({ db, redis, coreClient: mockCore });
    app = await buildApp({ recommendationService: service });
  });

  async function seedWarmUser() {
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
      topHashtags: [{ tag: 'ai', weight: 6 }],
      topAuthors: [{ authorId: followedAuthor, weight: 3 }],
      embedding: [1, 0, 0],
      embeddingDim: 3,
      updatedAt: now,
    });
    await getContentEmbeddingsCollection(db).insertMany([
      {
        contentType: 'post',
        contentId: 'sim_p1',
        embedding: [0.99, 0.1, 0],
        embeddingDim: 3,
        embeddingProvider: 'openai',
        hash: 'h_sim1',
        updatedAt: now,
      },
      {
        contentType: 'post',
        contentId: 'sim_priv_unfollowed',
        embedding: [0.98, 0.1, 0],
        embeddingDim: 3,
        embeddingProvider: 'openai',
        hash: 'h_sim_priv',
        updatedAt: now,
      },
      {
        contentType: 'post',
        contentId: 'sim_own',
        embedding: [0.97, 0.1, 0],
        embeddingDim: 3,
        embeddingProvider: 'openai',
        hash: 'h_sim_own',
        updatedAt: now,
      },
      {
        contentType: 'post',
        contentId: 'sim_blocked',
        embedding: [0.96, 0.1, 0],
        embeddingDim: 3,
        embeddingProvider: 'openai',
        hash: 'h_sim_blocked',
        updatedAt: now,
      },
      {
        contentType: 'post',
        contentId: 'seen_post',
        embedding: [0.95, 0.1, 0],
        embeddingDim: 3,
        embeddingProvider: 'openai',
        hash: 'h_seen',
        updatedAt: now,
      },
    ]);
  }

  async function seedUserSuggestionsGraph() {
    const now = new Date();
    await getUserSimilarityCollection(db).insertOne({
      userId: viewerId,
      neighbors: [
        { userId: 'nbr_1', similarity: 0.9 },
        { userId: 'nbr_2', similarity: 0.85 },
      ],
      updatedAt: now,
    });

    await getUserContentAffinityCollection(db).insertMany([
      {
        userId: viewerId,
        topContentTypes: { post: 5, reel: 0 },
        topHashtags: [],
        topAuthors: [],
        embedding: [1, 0, 0],
        embeddingDim: 3,
        updatedAt: now,
      },
      {
        userId: 'sim_user_1',
        topContentTypes: { post: 5, reel: 0 },
        topHashtags: [],
        topAuthors: [],
        embedding: [0.95, 0.05, 0],
        embeddingDim: 3,
        updatedAt: now,
      },
    ]);

    (mockCore.getFollowingIds as any).mockImplementation(async (uid: string) => {
      if (uid === viewerId) return [followedAuthor, followedPrivateAuthor];
      if (uid === 'nbr_1') return ['fof_cand_1', unfollowedPrivateAuthor, blockedAuthor];
      if (uid === 'nbr_2') return ['fof_cand_1', unfollowedPrivateAuthor, viewerId];
      if (uid === followedAuthor) return ['fof_cand_1'];
      return [];
    });
  }

  async function seedSimilarContentEmbeddings() {
    const now = new Date();
    await getContentEmbeddingsCollection(db).insertMany([
      {
        contentType: 'post',
        contentId: 'src_post',
        embedding: [1, 0, 0],
        embeddingDim: 3,
        embeddingProvider: 'openai',
        hash: 'h_src',
        updatedAt: now,
      },
      {
        contentType: 'post',
        contentId: 'close_post',
        embedding: [0.95, 0.1, 0],
        embeddingDim: 3,
        embeddingProvider: 'openai',
        hash: 'h_close',
        updatedAt: now,
      },
      {
        contentType: 'post',
        contentId: 'far_post',
        embedding: [0.2, 0.9, 0],
        embeddingDim: 3,
        embeddingProvider: 'openai',
        hash: 'h_far',
        updatedAt: now,
      },
      {
        contentType: 'post',
        contentId: 'sim_own',
        embedding: [0.99, 0, 0],
        embeddingDim: 3,
        embeddingProvider: 'openai',
        hash: 'h_own',
        updatedAt: now,
      },
      {
        contentType: 'post',
        contentId: 'sim_priv_unfollowed',
        embedding: [0.99, 0, 0],
        embeddingDim: 3,
        embeddingProvider: 'openai',
        hash: 'h_priv',
        updatedAt: now,
      },
    ]);
  }

  describe('Feed Algorithm', () => {
    it('returns trending fallback for cold-start users', async () => {
      const res = await app.inject({
        method: 'GET',
        url: '/recommendations/feed',
        headers: { authorization: `Bearer ${viewerToken}` },
      });
      expect(res.statusCode).toBe(200);
      const body = res.json();
      expect(body.isColdStart).toBe(true);
      expect(body.data.every((item: any) => item.reason === 'trending')).toBe(true);
    });

    it('returns blended personalized feed for warm users with affinity', async () => {
      await seedWarmUser();
      const res = await app.inject({
        method: 'GET',
        url: '/recommendations/feed?limit=20',
        headers: { authorization: `Bearer ${viewerToken}` },
      });
      expect(res.statusCode).toBe(200);
      expect(res.json().isColdStart).toBe(false);
    });

    it('excludes own content from feed', async () => {
      await seedWarmUser();
      const res = await app.inject({
        method: 'GET',
        url: '/recommendations/feed?limit=20',
        headers: { authorization: `Bearer ${viewerToken}` },
      });
      const ids = res.json().data.map((item: any) => item.content.id);
      expect(ids).not.toContain('own_p');
      expect(ids).not.toContain('sim_own');
    });

    it('excludes already-seen content (last 7 days impressions)', async () => {
      await seedWarmUser();
      const res = await app.inject({
        method: 'GET',
        url: '/recommendations/feed?limit=20',
        headers: { authorization: `Bearer ${viewerToken}` },
      });
      const ids = res.json().data.map((item: any) => item.content.id);
      expect(ids).not.toContain('seen_post');
    });

    it('excludes blocked authors from feed', async () => {
      await seedWarmUser();
      const res = await app.inject({
        method: 'GET',
        url: '/recommendations/feed?limit=20',
        headers: { authorization: `Bearer ${viewerToken}` },
      });
      const ids = res.json().data.map((item: any) => item.content.id);
      expect(ids).not.toContain('blocked_p');
      expect(ids).not.toContain('sim_blocked');
    });

    it('excludes unfollowed private accounts while keeping followed private accounts', async () => {
      await seedWarmUser();
      const res = await app.inject({
        method: 'GET',
        url: '/recommendations/feed?limit=20',
        headers: { authorization: `Bearer ${viewerToken}` },
      });
      const ids = res.json().data.map((item: any) => item.content.id);
      expect(ids).not.toContain('priv_unfollowed_trend');
      expect(ids).not.toContain('sim_priv_unfollowed');
      expect(ids).toContain('follow_p_priv');
    });

    it('includes followed-authors (Pool A), similar-interest (Pool B), and trending (Pool C)', async () => {
      await seedWarmUser();
      const res = await app.inject({
        method: 'GET',
        url: '/recommendations/feed?limit=20',
        headers: { authorization: `Bearer ${viewerToken}` },
      });
      const data = res.json().data;
      const byId = new Map<string, any>(data.map((d: any) => [d.content.id, d]));
      expect(byId.get('follow_p1')?.reason).toBe('following');
      expect(byId.get('sim_p1')?.reason).toBe('similar_interest');
      expect(byId.get('trend_p1')?.reason).toBe('trending');
    });

    it('returns cached feed on Redis hit without hitting core-backend again', async () => {
      await seedWarmUser();
      const first = await app.inject({
        method: 'GET',
        url: '/recommendations/feed?limit=10',
        headers: { authorization: `Bearer ${viewerToken}` },
      });
      const callsBefore = (mockCore.getTrending as any).mock.calls.length;

      const second = await app.inject({
        method: 'GET',
        url: '/recommendations/feed?limit=10',
        headers: { authorization: `Bearer ${viewerToken}` },
      });
      expect(second.json()).toEqual(first.json());
      expect((mockCore.getTrending as any).mock.calls.length).toBe(callsBefore);
    });

    it('invalidates feed cache when user interaction event arrives', async () => {
      await seedWarmUser();
      await app.inject({
        method: 'GET',
        url: '/recommendations/feed?limit=10',
        headers: { authorization: `Bearer ${viewerToken}` },
      });
      const callsBefore = (mockCore.getTrending as any).mock.calls.length;

      await handleRecommendationEvent(
        'core.post.liked',
        { postId: 'trend_p1', userId: viewerId, at: new Date().toISOString() },
        { db, redis }
      );

      await app.inject({
        method: 'GET',
        url: '/recommendations/feed?limit=10',
        headers: { authorization: `Bearer ${viewerToken}` },
      });
      expect((mockCore.getTrending as any).mock.calls.length).toBeGreaterThan(callsBefore);
    });

    it('supports cursor pagination across feed pages', async () => {
      await seedWarmUser();
      const p1 = (
        await app.inject({
          method: 'GET',
          url: '/recommendations/feed?limit=2',
          headers: { authorization: `Bearer ${viewerToken}` },
        })
      ).json();
      expect(p1.data).toHaveLength(2);
      expect(p1.hasMore).toBe(true);

      const p2 = (
        await app.inject({
          method: 'GET',
          url: `/recommendations/feed?limit=10&before=${encodeURIComponent(p1.cursor)}`,
          headers: { authorization: `Bearer ${viewerToken}` },
        })
      ).json();
      expect(p2.hasMore).toBe(false);
      const p1Ids = new Set(p1.data.map((i: any) => i.content.id));
      expect(p2.data.every((i: any) => !p1Ids.has(i.content.id))).toBe(true);
    });
  });

  describe('User Suggestions', () => {
    it('surfaces friends-of-friends suggestions with mutualFollowers count', async () => {
      await seedUserSuggestionsGraph();
      const res = await app.inject({
        method: 'GET',
        url: '/recommendations/users?limit=10',
        headers: { authorization: `Bearer ${viewerToken}` },
      });
      const fof = res.json().users.find((u: any) => u.userId === 'fof_cand_1');
      expect(fof).toBeTruthy();
      expect(fof.reason).toBe('followed_by_friends');
      expect(fof.mutualFollowers).toBe(1);
    });

    it('surfaces similar-interests and popular suggestions', async () => {
      await seedUserSuggestionsGraph();
      const res = await app.inject({
        method: 'GET',
        url: '/recommendations/users?limit=10',
        headers: { authorization: `Bearer ${viewerToken}` },
      });
      const users = res.json().users;
      expect(users.find((u: any) => u.userId === 'sim_user_1')?.reason).toBe('similar_interests');
      expect(users.find((u: any) => u.userId === 'pop_user_1')?.reason).toBe('popular');
    });

    it('excludes self, already-followed, blocked, and private accounts from user suggestions', async () => {
      await seedUserSuggestionsGraph();
      const res = await app.inject({
        method: 'GET',
        url: '/recommendations/users?limit=10',
        headers: { authorization: `Bearer ${viewerToken}` },
      });
      const ids = res.json().users.map((u: any) => u.userId);
      expect(ids).not.toContain(viewerId);
      expect(ids).not.toContain(followedAuthor);
      expect(ids).not.toContain(blockedAuthor);
      expect(ids).not.toContain(unfollowedPrivateAuthor);
    });

    it('caches user suggestions in Redis', async () => {
      await seedUserSuggestionsGraph();
      await app.inject({
        method: 'GET',
        url: '/recommendations/users?limit=10',
        headers: { authorization: `Bearer ${viewerToken}` },
      });
      const callsBefore = (mockCore.getUsersBatch as any).mock.calls.length;

      const cached = await app.inject({
        method: 'GET',
        url: '/recommendations/users?limit=10',
        headers: { authorization: `Bearer ${viewerToken}` },
      });
      expect(cached.statusCode).toBe(200);
      expect((mockCore.getUsersBatch as any).mock.calls.length).toBe(callsBefore);
    });
  });

  describe('Similar Content', () => {
    it('returns items ranked descending by cosine similarity', async () => {
      await seedSimilarContentEmbeddings();
      const res = await app.inject({
        method: 'GET',
        url: '/recommendations/similar-content?contentType=post&contentId=src_post&limit=5',
        headers: { authorization: `Bearer ${viewerToken}` },
      });
      expect(res.statusCode).toBe(200);
      const ids = res.json().data.map((d: any) => d.content.id);
      expect(ids[0]).toBe('close_post');
      expect(ids).toContain('far_post');
    });

    it('excludes source itself, own content, and private non-followed content', async () => {
      await seedSimilarContentEmbeddings();
      const res = await app.inject({
        method: 'GET',
        url: '/recommendations/similar-content?contentType=post&contentId=src_post&limit=5',
        headers: { authorization: `Bearer ${viewerToken}` },
      });
      const ids = res.json().data.map((d: any) => d.content.id);
      expect(ids).not.toContain('src_post');
      expect(ids).not.toContain('sim_own');
      expect(ids).not.toContain('sim_priv_unfollowed');
    });

    it('returns empty array when source has no embedding', async () => {
      const res = await app.inject({
        method: 'GET',
        url: '/recommendations/similar-content?contentType=post&contentId=no_emb_post&limit=5',
        headers: { authorization: `Bearer ${viewerToken}` },
      });
      expect(res.statusCode).toBe(200);
      expect(res.json()).toEqual({ data: [] });
    });
  });

  describe('Graceful Degradation', () => {
    it('returns 503 recommendations_unavailable when core-backend is unreachable', async () => {
      (mockCore.getFollowingIds as any).mockRejectedValue(
        new RecommendationsUnavailableError()
      );
      const res = await app.inject({
        method: 'GET',
        url: '/recommendations/feed',
        headers: { authorization: `Bearer ${viewerToken}` },
      });
      expect(res.statusCode).toBe(503);
      expect(res.json().error.code).toBe('recommendations_unavailable');
    });

    it('falls back when non-critical internal endpoints fail', async () => {
      await seedWarmUser();
      (mockCore.getRecentImpressions as any).mockRejectedValue(new Error('timeout'));
      (mockCore.getPublicDiscovery as any).mockRejectedValue(new Error('timeout'));

      const res = await app.inject({
        method: 'GET',
        url: '/recommendations/feed?limit=10',
        headers: { authorization: `Bearer ${viewerToken}` },
      });
      expect(res.statusCode).toBe(200);
      expect(res.json().data.length).toBeGreaterThan(0);
    });
  });
});
