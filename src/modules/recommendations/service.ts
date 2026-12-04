import type { Db } from 'mongodb';
import type { Redis } from 'ioredis';
import { env } from '../../config/env.js';
import {
  getContentEmbeddingsCollection,
  getDb,
  getExperimentsCollection,
  getNegativeSignalsCollection,
  getRecommendationCacheLogCollection,
  getUserContentAffinityCollection,
  getUserInteractionsCollection,
  getUserSimilarityCollection,
  type RecContentType,
} from '../../plugins/mongo.js';
import { getRedisClient } from '../../plugins/redis.js';
import { cosineSimilarity } from '../../utils/math.js';
import {
  defaultCoreClient,
  type CoreBackendClient,
  type CorePostItem,
  type CoreReelItem,
} from './core-client.js';
import {
  type RankingWeightsConfig,
  type ScoreBreakdown,
  type ViewerContext,
} from '../ranking/score.js';
import { logExposure } from '../analytics/exposure.js';
import { blend, type FeedCandidateInput } from './feed.js';
import { DEFAULT_MMR_LAMBDA, MMR_LAMBDA_REDIS_KEY, mmrRerank } from '../ranking/mmr.js';
import { loadSessionAffinity } from '../affinity/streaming.js';
import { resolveVariantObject } from '../experiments/bucket.js';

export type FeedReason = 'following' | 'similar_interest' | 'trending' | 'discovery';
export type UserSuggestionReason = 'followed_by_friends' | 'similar_interests' | 'popular';

export interface FeedRecommendationItem {
  contentType: RecContentType;
  content: CorePostItem | CoreReelItem;
  score: number;
  reason: FeedReason;
  scoreBreakdown: ScoreBreakdown;
  reasonLabel: string | null;
}

export interface FeedRecommendationResponse {
  data: FeedRecommendationItem[];
  hasMore: boolean;
  cursor: string | null;
  isColdStart: boolean;
}

export interface FeedRecommendationWithMeta {
  response: FeedRecommendationResponse;
  cacheHit: boolean;
  variant: string;
}

export interface UserRecommendationItem {
  userId: string;
  username: string;
  name: string | null;
  avatarUrl: string | null;
  verified: boolean;
  followerCount: number;
  reason: UserSuggestionReason;
  mutualFollowers: number;
}

export interface SimilarContentItem {
  contentType: RecContentType;
  content: CorePostItem | CoreReelItem;
  similarity: number;
}

export interface RuntimeRecConfig {
  feedBlend: {
    following: number;
    similarity: number;
    trending: number;
    discovery: number;
  };
  coldStartThreshold: number;
  cacheTtlSeconds: number;
}

interface FeedCursorPayload {
  offset: number;
  lastSeenId: string | null;
  pool: 'blended' | 'coldstart';
}

function encodeCursor(payload: FeedCursorPayload): string {
  return Buffer.from(JSON.stringify(payload), 'utf8').toString('base64url');
}

function decodeCursor(cursor?: string): FeedCursorPayload {
  if (!cursor) {
    return { offset: 0, lastSeenId: null, pool: 'blended' };
  }
  try {
    const raw = Buffer.from(cursor, 'base64url').toString('utf8');
    const parsed = JSON.parse(raw) as Partial<FeedCursorPayload>;
    const offset = typeof parsed.offset === 'number' && parsed.offset >= 0 ? parsed.offset : 0;
    return {
      offset,
      lastSeenId: typeof parsed.lastSeenId === 'string' ? parsed.lastSeenId : null,
      pool: parsed.pool === 'coldstart' ? 'coldstart' : 'blended',
    };
  } catch {
    return { offset: 0, lastSeenId: null, pool: 'blended' };
  }
}

function isViewableBy(
  authorId: string,
  isPrivate: boolean,
  viewerId: string,
  followingSet: Set<string>,
  blockedSet: Set<string>
): boolean {
  if (authorId === viewerId) return false;
  if (blockedSet.has(authorId)) return false;
  if (isPrivate && !followingSet.has(authorId)) return false;
  return true;
}

export class RecommendationService {
  private readonly dbOverride?: Db;
  private readonly redisOverride?: Redis;
  private readonly coreClient: CoreBackendClient;

  constructor(deps: { db?: Db; redis?: Redis; coreClient?: CoreBackendClient } = {}) {
    this.dbOverride = deps.db;
    this.redisOverride = deps.redis;
    this.coreClient = deps.coreClient ?? defaultCoreClient;
  }

  public getDependencies(): { db?: Db; redis?: Redis; coreClient: CoreBackendClient } {
    return {
      db: this.dbOverride,
      redis: this.redisOverride,
      coreClient: this.coreClient,
    };
  }

  private db(): Db {
    return this.dbOverride ?? getDb();
  }

  private redis(): Redis | null {
    if (this.redisOverride) return this.redisOverride;
    try {
      return getRedisClient();
    } catch {
      return null;
    }
  }

  public async getRuntimeConfig(): Promise<RuntimeRecConfig> {
    const defaults: RuntimeRecConfig = {
      feedBlend: {
        following: 0.4,
        similarity: 0.3,
        trending: 0.2,
        discovery: 0.1,
      },
      coldStartThreshold: env.COLD_START_THRESHOLD,
      cacheTtlSeconds: env.CACHE_TTL_SECONDS,
    };

    const r = this.redis();
    if (!r) return defaults;

    try {
      const raw = await r.get('config:override');
      if (!raw) return defaults;
      const parsed = JSON.parse(raw) as Partial<RuntimeRecConfig>;
      return {
        feedBlend: {
          following: parsed.feedBlend?.following ?? defaults.feedBlend.following,
          similarity: parsed.feedBlend?.similarity ?? defaults.feedBlend.similarity,
          trending: parsed.feedBlend?.trending ?? defaults.feedBlend.trending,
          discovery: parsed.feedBlend?.discovery ?? defaults.feedBlend.discovery,
        },
        coldStartThreshold: parsed.coldStartThreshold ?? defaults.coldStartThreshold,
        cacheTtlSeconds: parsed.cacheTtlSeconds ?? defaults.cacheTtlSeconds,
      };
    } catch {
      return defaults;
    }
  }

  private async getCacheJson<T>(key: string): Promise<T | null> {
    const r = this.redis();
    if (!r) return null;
    try {
      const raw = await r.get(key);
      if (!raw) return null;
      return JSON.parse(raw) as T;
    } catch {
      return null;
    }
  }

  private async setCacheJson(
    key: string,
    value: unknown,
    ttlSeconds: number,
    userId?: string,
    endpoint?: string
  ): Promise<void> {
    const r = this.redis();
    if (r) {
      try {
        await r.set(key, JSON.stringify(value), 'EX', ttlSeconds);
      } catch {
        // Degrade gracefully when Redis is unavailable
      }
    }
    if (userId && endpoint) {
      void getRecommendationCacheLogCollection(this.db())
        .insertOne({ userId, endpoint, cacheKey: key, servedAt: new Date() })
        .catch(() => {});
    }
  }

  private async recordCacheMetric(hit: boolean): Promise<void> {
    const r = this.redis();
    if (!r) return;
    try {
      await r.incr(hit ? 'metrics:rec:feed:hits' : 'metrics:rec:feed:misses');
    } catch {
      // ignore
    }
  }

  private async resolveActiveFeedExperiment(userId: string): Promise<{
    experimentKey?: string;
    variantKey?: string;
    variantTag: string;
    mmrLambda?: number;
    epsilon?: number;
    blendWeights?: Partial<RankingWeightsConfig>;
    cacheTtlSeconds?: number;
  }> {
    try {
      const running = await getExperimentsCollection(this.db())
        .find({ status: 'running' })
        .sort({ startedAt: 1, createdAt: 1 })
        .toArray();
      if (running.length === 0) {
        return { variantTag: 'v2' };
      }

      const exp = running[0];
      const assigned = resolveVariantObject(userId, exp);
      if (!assigned) {
        return { variantTag: 'v2' };
      }

      const cfg = (assigned.config ?? {}) as Record<string, any>;
      return {
        experimentKey: exp.key,
        variantKey: assigned.key,
        variantTag: `${exp.key}:${assigned.key}`,
        mmrLambda: typeof cfg.mmrLambda === 'number' ? cfg.mmrLambda : undefined,
        epsilon: typeof cfg.epsilon === 'number' ? cfg.epsilon : undefined,
        blendWeights:
          cfg.blendWeights && typeof cfg.blendWeights === 'object'
            ? (cfg.blendWeights as Partial<RankingWeightsConfig>)
            : undefined,
        cacheTtlSeconds: typeof cfg.cacheTtlSeconds === 'number' ? cfg.cacheTtlSeconds : undefined,
      };
    } catch {
      return { variantTag: 'v2' };
    }
  }

  public async getFeedVariantLabel(userId: string): Promise<string> {
    const resolved = await this.resolveActiveFeedExperiment(userId);
    return resolved.variantTag;
  }

  private async getMmrLambda(): Promise<number> {
    const r = this.redis();
    if (!r) return DEFAULT_MMR_LAMBDA;
    try {
      const raw = await r.get(MMR_LAMBDA_REDIS_KEY);
      if (!raw) return DEFAULT_MMR_LAMBDA;
      const parsed = Number(raw);
      if (!Number.isFinite(parsed)) return DEFAULT_MMR_LAMBDA;
      return Math.max(0, Math.min(1, parsed));
    } catch {
      return DEFAULT_MMR_LAMBDA;
    }
  }

  private async loadUserNegativeSignals(userId: string): Promise<{
    contentIds: Set<string>;
    authorIds: Set<string>;
    topics: Set<string>;
  }> {
    const docs = await getNegativeSignalsCollection(this.db())
      .find({ userId })
      .toArray()
      .catch(() => []);

    const contentIds = new Set<string>();
    const authorIds = new Set<string>();
    const topics = new Set<string>();

    for (const d of docs) {
      if (d.targetType === 'content') contentIds.add(d.targetId);
      else if (d.targetType === 'author') authorIds.add(d.targetId);
      else if (d.targetType === 'topic') topics.add(d.targetId.replace(/^#/, '').toLowerCase());
    }

    return { contentIds, authorIds, topics };
  }

  private async loadGlobalNegativeCounts(contentIds: string[]): Promise<Map<string, number>> {
    const counts = new Map<string, number>();
    if (contentIds.length === 0) return counts;
    try {
      const rows = await getNegativeSignalsCollection(this.db())
        .aggregate<{ _id: string; count: number }>([
          {
            $match: {
              targetType: 'content',
              targetId: { $in: contentIds },
              reason: 'show_fewer_like_this',
            },
          },
          { $group: { _id: '$targetId', count: { $sum: 1 } } },
        ])
        .toArray();
      for (const row of rows) {
        counts.set(row._id, row.count);
      }
    } catch {
      // ignore aggregation fallback
    }
    return counts;
  }

  private async buildColdStartTrending(
    userId: string,
    limit: number,
    offset: number,
    followingSet: Set<string>,
    blockedSet: Set<string>,
    mmrLambdaOverride?: number,
    blendWeights?: Partial<RankingWeightsConfig>
  ): Promise<FeedRecommendationResponse> {
    const excludeAuthors = [userId, ...blockedSet];
    const [trending, negatives, baseMmrLambda] = await Promise.all([
      this.coreClient.getTrending(50, excludeAuthors, userId),
      this.loadUserNegativeSignals(userId),
      this.getMmrLambda(),
    ]);
    const mmrLambda = mmrLambdaOverride ?? baseMmrLambda;

    const candidateIds = [
      ...trending.posts.map((p) => p.id || p.postId),
      ...trending.reels.map((r) => r.id || r.reelId),
    ].filter(Boolean);
    const globalNegMap = await this.loadGlobalNegativeCounts(candidateIds);

    const viewerContext: ViewerContext = {
      userId,
      followingSet,
      topAuthors: new Map(),
      maxAuthorWeight: 0,
      negativeSignaledContent: negatives.contentIds,
      negativeSignaledAuthors: negatives.authorIds,
      negativeSignaledTopics: negatives.topics,
    };

    const rawCandidates: FeedCandidateInput[] = [];
    for (const p of trending.posts) {
      if (!isViewableBy(p.authorId, p.isPrivate, userId, followingSet, blockedSet)) continue;
      const id = p.id || p.postId;
      rawCandidates.push({
        contentType: 'post',
        content: {
          ...p,
          id,
          negativeSignalsCount: Math.max(p.negativeSignalsCount ?? 0, globalNegMap.get(id) ?? 0),
        },
        reason: 'trending',
      });
    }
    for (const reel of trending.reels) {
      if (!isViewableBy(reel.authorId, reel.isPrivate, userId, followingSet, blockedSet)) continue;
      const id = reel.id || reel.reelId;
      rawCandidates.push({
        contentType: 'reel',
        content: {
          ...reel,
          id,
          negativeSignalsCount: Math.max(reel.negativeSignalsCount ?? 0, globalNegMap.get(id) ?? 0),
        },
        reason: 'trending',
      });
    }

    const combined = blend(rawCandidates, viewerContext, {
      epsilon: 0,
      mmrLambda,
      blendWeights,
    });
    const page = combined.slice(offset, offset + limit);
    const hasMore = offset + limit < combined.length;
    const lastItem = page.length > 0 ? page[page.length - 1] : null;

    return {
      data: page,
      hasMore,
      cursor: hasMore
        ? encodeCursor({
            offset: offset + page.length,
            lastSeenId: lastItem ? lastItem.content.id : null,
            pool: 'coldstart',
          })
        : null,
      isColdStart: true,
    };
  }

  private async trackFeedExposure(
    userId: string,
    response: FeedRecommendationResponse,
    variant: string = 'v2',
    experimentMeta?: { experimentKey?: string; variantKey?: string }
  ): Promise<void> {
    if (!response.data || response.data.length === 0) return;
    await logExposure(
      this.redis(),
      userId,
      response.data.map((item) => ({
        contentType: item.contentType,
        contentId: item.content.id,
        score: item.score,
      })),
      variant,
      new Date(),
      experimentMeta
    );
  }

  public async getFeed(
    userId: string,
    limit: number = 20,
    cursor?: string
  ): Promise<FeedRecommendationResponse> {
    const { response } = await this.getFeedWithMeta(userId, limit, cursor);
    return response;
  }

  public async getFeedWithMeta(
    userId: string,
    limit: number = 20,
    cursor?: string
  ): Promise<FeedRecommendationWithMeta> {
    const cursorKey = cursor || 'first';
    const expAssignment = await this.resolveActiveFeedExperiment(userId);
    const variantPrefix = expAssignment.experimentKey
      ? `exp:${expAssignment.experimentKey}:${expAssignment.variantKey}:`
      : '';
    const cacheKey = `feed:${userId}:${variantPrefix}${cursorKey}`;
    const coldCacheKey = cursor
      ? `feed:${userId}:${variantPrefix}coldstart:${cursor}`
      : `feed:${userId}:${variantPrefix}coldstart`;

    const cachedPersonalized = await this.getCacheJson<FeedRecommendationResponse>(cacheKey);
    if (cachedPersonalized) {
      await this.recordCacheMetric(true);
      await this.trackFeedExposure(userId, cachedPersonalized, expAssignment.variantTag, {
        experimentKey: expAssignment.experimentKey,
        variantKey: expAssignment.variantKey,
      });
      return {
        response: cachedPersonalized,
        cacheHit: true,
        variant: expAssignment.variantTag,
      };
    }

    const cachedCold = await this.getCacheJson<FeedRecommendationResponse>(coldCacheKey);
    if (cachedCold) {
      await this.recordCacheMetric(true);
      await this.trackFeedExposure(userId, cachedCold, expAssignment.variantTag, {
        experimentKey: expAssignment.experimentKey,
        variantKey: expAssignment.variantKey,
      });
      return {
        response: cachedCold,
        cacheHit: true,
        variant: expAssignment.variantTag,
      };
    }

    await this.recordCacheMetric(false);

    const runtimeCfg = await this.getRuntimeConfig();
    const { offset } = decodeCursor(cursor);
    const database = this.db();
    const since30d = new Date(Date.now() - 30 * 24 * 3_600_000);

    const [interactionCount, affinity] = await Promise.all([
      getUserInteractionsCollection(database).countDocuments({
        userId,
        at: { $gte: since30d },
      }),
      getUserContentAffinityCollection(database).findOne({ userId }),
    ]);

    // Critical privacy & block data from core-backend (throws 503 if core-backend down)
    const [followingIds, blockedIds] = await Promise.all([
      this.coreClient.getFollowingIds(userId, 1000),
      this.coreClient.getBlockedIds(userId, 500),
    ]);

    const followingSet = new Set(followingIds);
    const blockedSet = new Set(blockedIds);

    if (interactionCount < runtimeCfg.coldStartThreshold || !affinity) {
      const coldResponse = await this.buildColdStartTrending(
        userId,
        limit,
        offset,
        followingSet,
        blockedSet,
        expAssignment.mmrLambda,
        expAssignment.blendWeights
      );
      await this.setCacheJson(coldCacheKey, coldResponse, 600, userId, 'feed');
      await this.trackFeedExposure(userId, coldResponse, expAssignment.variantTag, {
        experimentKey: expAssignment.experimentKey,
        variantKey: expAssignment.variantKey,
      });
      return {
        response: coldResponse,
        cacheHit: false,
        variant: expAssignment.variantTag,
      };
    }

    // Fetch impressions gracefully (fallback empty if individual endpoint fails)
    const recentImpressions = await this.coreClient
      .getRecentImpressions(userId, 7)
      .catch(() => ({ postIds: [] as string[], reelIds: [] as string[] }));
    const seenPostSet = new Set(recentImpressions.postIds);
    const seenReelSet = new Set(recentImpressions.reelIds);

    // Pool B pre-query from local content_embeddings
    const embCandidatePromise = (async () => {
      if (!affinity.embedding || affinity.embedding.length === 0 || affinity.embeddingDim <= 0) {
        return [] as Array<{ contentType: RecContentType; contentId: string; sim: number }>;
      }
      const sampled = await getContentEmbeddingsCollection(database)
        .aggregate<{ contentType: RecContentType; contentId: string; embedding: number[] }>([
          { $match: { embeddingDim: affinity.embeddingDim } },
          { $sample: { size: 500 } },
          { $project: { contentType: 1, contentId: 1, embedding: 1 } },
        ])
        .toArray();

      return sampled
        .filter((s) => {
          if (s.contentType === 'post' && seenPostSet.has(s.contentId)) return false;
          if (s.contentType === 'reel' && seenReelSet.has(s.contentId)) return false;
          return true;
        })
        .map((s) => ({
          contentType: s.contentType,
          contentId: s.contentId,
          sim: cosineSimilarity(affinity.embedding, s.embedding),
        }))
        .sort((a, b) => b.sim - a.sim)
        .slice(0, 100);
    })();

    const [poolAResult, poolBRanked, poolCResult, poolDResult] = await Promise.all([
      followingIds.length > 0
        ? this.coreClient
            .getContentByAuthors(followingIds, 14, 100, userId)
            .catch(() => ({ posts: [] as CorePostItem[], reels: [] as CoreReelItem[] }))
        : Promise.resolve({ posts: [] as CorePostItem[], reels: [] as CoreReelItem[] }),
      embCandidatePromise,
      this.coreClient.getTrending(50, [userId, ...blockedIds], userId),
      this.coreClient
        .getPublicDiscovery([userId, ...blockedIds, ...followingIds], 50, userId)
        .catch(() => ({ posts: [] as CorePostItem[], reels: [] as CoreReelItem[] })),
    ]);

    const poolBPostIds = poolBRanked
      .filter((i) => i.contentType === 'post')
      .map((i) => i.contentId);
    const poolBReelIds = poolBRanked
      .filter((i) => i.contentType === 'reel')
      .map((i) => i.contentId);

    const poolBContent =
      poolBPostIds.length > 0 || poolBReelIds.length > 0
        ? await this.coreClient
            .getContentBatch(poolBPostIds, poolBReelIds, userId)
            .catch(() => ({ posts: [] as CorePostItem[], reels: [] as CoreReelItem[] }))
        : { posts: [] as CorePostItem[], reels: [] as CoreReelItem[] };

    const simLookup = new Map<string, number>();
    for (const item of poolBRanked) {
      simLookup.set(`${item.contentType}:${item.contentId}`, item.sim);
    }

    const topAuthors = new Map<string, number>();
    let maxAuthorWeight = 0;
    for (const entry of affinity.topAuthors ?? []) {
      if (entry.authorId && entry.weight > 0) {
        topAuthors.set(entry.authorId, entry.weight);
        if (entry.weight > maxAuthorWeight) maxAuthorWeight = entry.weight;
      }
    }

    const [negatives, mmrLambda, sessionAffinity] = await Promise.all([
      this.loadUserNegativeSignals(userId),
      this.getMmrLambda(),
      loadSessionAffinity(this.redis(), userId),
    ]);

    const viewerContext: ViewerContext = {
      userId,
      followingSet,
      topAuthors,
      maxAuthorWeight,
      negativeSignaledContent: negatives.contentIds,
      negativeSignaledAuthors: negatives.authorIds,
      negativeSignaledTopics: negatives.topics,
      hasActiveSession: sessionAffinity.hasActiveSession,
      sessionAuthors: sessionAffinity.sessionAuthors,
      maxSessionAuthorWeight: sessionAffinity.maxSessionAuthorWeight,
      sessionHashtags: sessionAffinity.sessionHashtags,
      maxSessionHashtagWeight: sessionAffinity.maxSessionHashtagWeight,
    };

    const rawCandidates: FeedCandidateInput[] = [];
    const enqueueCandidate = (
      contentType: RecContentType,
      content: CorePostItem | CoreReelItem,
      reason: FeedReason,
      similarityScore: number = 0
    ) => {
      const id =
        content.id ||
        (contentType === 'post'
          ? (content as CorePostItem).postId
          : (content as CoreReelItem).reelId);
      if (!id) return;
      if (contentType === 'post' && seenPostSet.has(id)) return;
      if (contentType === 'reel' && seenReelSet.has(id)) return;
      if (!isViewableBy(content.authorId, content.isPrivate, userId, followingSet, blockedSet)) {
        return;
      }
      rawCandidates.push({
        contentType,
        content: { ...content, id },
        reason,
        similarityScore,
      });
    };

    for (const p of poolAResult.posts) enqueueCandidate('post', p, 'following');
    for (const r of poolAResult.reels) enqueueCandidate('reel', r, 'following');

    for (const p of poolBContent.posts) {
      const id = p.id || p.postId;
      enqueueCandidate('post', p, 'similar_interest', simLookup.get(`post:${id}`) ?? 0);
    }
    for (const r of poolBContent.reels) {
      const id = r.id || r.reelId;
      enqueueCandidate('reel', r, 'similar_interest', simLookup.get(`reel:${id}`) ?? 0);
    }

    for (const p of poolCResult.posts) enqueueCandidate('post', p, 'trending');
    for (const r of poolCResult.reels) enqueueCandidate('reel', r, 'trending');

    for (const p of poolDResult.posts) enqueueCandidate('post', p, 'discovery');
    for (const r of poolDResult.reels) enqueueCandidate('reel', r, 'discovery');

    const candidateIds = rawCandidates.map((c) => c.content.id);
    const globalNegMap = await this.loadGlobalNegativeCounts(candidateIds);
    for (const cand of rawCandidates) {
      const negCount = globalNegMap.get(cand.content.id) ?? 0;
      if (negCount > 0) {
        cand.content = {
          ...cand.content,
          negativeSignalsCount: Math.max(cand.content.negativeSignalsCount ?? 0, negCount),
        };
      }
    }

    const effectiveMmrLambda = expAssignment.mmrLambda ?? mmrLambda;
    const allCandidates = blend(rawCandidates, viewerContext, {
      mmrLambda: effectiveMmrLambda,
      epsilon: expAssignment.epsilon,
      blendWeights: expAssignment.blendWeights,
    });

    if (allCandidates.length < 5) {
      const coldFallback = await this.buildColdStartTrending(
        userId,
        limit,
        offset,
        followingSet,
        blockedSet,
        expAssignment.mmrLambda,
        expAssignment.blendWeights
      );
      await this.setCacheJson(coldCacheKey, coldFallback, 600, userId, 'feed');
      await this.trackFeedExposure(userId, coldFallback, expAssignment.variantTag, {
        experimentKey: expAssignment.experimentKey,
        variantKey: expAssignment.variantKey,
      });
      return {
        response: coldFallback,
        cacheHit: false,
        variant: expAssignment.variantTag,
      };
    }

    const page = allCandidates.slice(offset, offset + limit);
    const hasMore = offset + limit < allCandidates.length;
    const lastItem = page.length > 0 ? page[page.length - 1] : null;

    const response: FeedRecommendationResponse = {
      data: page,
      hasMore,
      cursor: hasMore
        ? encodeCursor({
            offset: offset + page.length,
            lastSeenId: lastItem ? lastItem.content.id : null,
            pool: 'blended',
          })
        : null,
      isColdStart: false,
    };

    await this.setCacheJson(
      cacheKey,
      response,
      expAssignment.cacheTtlSeconds ?? runtimeCfg.cacheTtlSeconds,
      userId,
      'feed'
    );
    await this.trackFeedExposure(userId, response, expAssignment.variantTag, {
      experimentKey: expAssignment.experimentKey,
      variantKey: expAssignment.variantKey,
    });
    return {
      response,
      cacheHit: false,
      variant: expAssignment.variantTag,
    };
  }

  public async getUserSuggestions(
    userId: string,
    limit: number = 10
  ): Promise<{ users: UserRecommendationItem[] }> {
    const cacheKey = `users:${userId}`;
    const cached = await this.getCacheJson<{ users: UserRecommendationItem[] }>(cacheKey);
    if (cached) {
      return { users: cached.users.slice(0, limit) };
    }

    const runtimeCfg = await this.getRuntimeConfig();
    const database = this.db();

    const [followingIds, blockedIds, simDoc, viewerAffinity] = await Promise.all([
      this.coreClient.getFollowingIds(userId, 1000),
      this.coreClient.getBlockedIds(userId, 500),
      getUserSimilarityCollection(database).findOne({ userId }),
      getUserContentAffinityCollection(database).findOne({ userId }),
    ]);

    const excludeSet = new Set<string>([userId, ...followingIds, ...blockedIds]);

    const scoreMap = new Map<
      string,
      { score: number; reason: UserSuggestionReason; fofCount: number }
    >();

    const upsertScore = (
      candId: string,
      delta: number,
      reason: UserSuggestionReason,
      fofCount: number = 0
    ) => {
      if (excludeSet.has(candId)) return;
      const existing = scoreMap.get(candId);
      if (!existing) {
        scoreMap.set(candId, { score: delta, reason, fofCount });
      } else {
        existing.score += delta;
        existing.fofCount = Math.max(existing.fofCount, fofCount);
        if (reason === 'followed_by_friends' || existing.reason === 'popular') {
          existing.reason = reason;
        }
      }
    };

    // (a) Friends of friends (60% weight)
    const neighborIds = (simDoc?.neighbors ?? []).slice(0, 20).map((n) => n.userId);
    const peersToInspect = Array.from(new Set([...neighborIds, ...followingIds.slice(0, 20)]));

    const mutualCountMap = new Map<string, number>();
    const neighborFollowCounts = new Map<string, number>();
    const neighborSet = new Set(neighborIds);
    const followingSet = new Set(followingIds);

    if (peersToInspect.length > 0) {
      const peerFollowLists = await Promise.all(
        peersToInspect.map((peerId) =>
          this.coreClient
            .getFollowingIds(peerId, 200)
            .then((ids) => ({ peerId, ids }))
            .catch(() => ({ peerId, ids: [] as string[] }))
        )
      );

      for (const { peerId, ids } of peerFollowLists) {
        for (const candId of ids) {
          if (excludeSet.has(candId)) continue;
          if (followingSet.has(peerId)) {
            mutualCountMap.set(candId, (mutualCountMap.get(candId) ?? 0) + 1);
          }
          if (neighborSet.has(peerId)) {
            neighborFollowCounts.set(candId, (neighborFollowCounts.get(candId) ?? 0) + 1);
          }
        }
      }

      for (const [candId, count] of neighborFollowCounts.entries()) {
        if (count >= 2) {
          const mutuals = mutualCountMap.get(candId) ?? 0;
          upsertScore(candId, 0.6 * Math.min(1, count / 5), 'followed_by_friends', mutuals);
        }
      }
    }

    // (b) Similar interests (30% weight)
    if (
      viewerAffinity &&
      viewerAffinity.embeddingDim > 0 &&
      viewerAffinity.embedding.length > 0
    ) {
      const otherAffinities = await getUserContentAffinityCollection(database)
        .find({
          userId: { $nin: Array.from(excludeSet) },
          embeddingDim: viewerAffinity.embeddingDim,
        })
        .limit(300)
        .toArray();

      const scoredSim = otherAffinities
        .map((doc) => ({
          userId: doc.userId,
          sim: cosineSimilarity(viewerAffinity.embedding, doc.embedding),
        }))
        .filter((x) => x.sim > 0)
        .sort((a, b) => b.sim - a.sim)
        .slice(0, 100);

      for (const s of scoredSim) {
        upsertScore(
          s.userId,
          0.3 * s.sim,
          'similar_interests',
          mutualCountMap.get(s.userId) ?? 0
        );
      }
    }

    // (c) Popular users (10% weight)
    const popularRes = await this.coreClient
      .getRecentlyGainedFollowers(7, Array.from(excludeSet), 50)
      .catch(() => ({ users: [] }));

    const maxGained = Math.max(
      1,
      ...popularRes.users.map((u) => u.gainedFollowers ?? u.followerCount ?? 1)
    );
    for (const u of popularRes.users) {
      const norm = (u.gainedFollowers ?? u.followerCount ?? 1) / maxGained;
      upsertScore(u.userId, 0.1 * Math.max(0.1, norm), 'popular', mutualCountMap.get(u.userId) ?? 0);
    }

    const rankedIds = Array.from(scoreMap.entries())
      .sort((a, b) => b[1].score - a[1].score)
      .slice(0, 50)
      .map(([id]) => id);

    if (rankedIds.length === 0) {
      return { users: [] };
    }

    const { users: enrichedUsers } = await this.coreClient.getUsersBatch(rankedIds);
    const enrichedMap = new Map(enrichedUsers.map((u) => [u.userId, u]));

    const finalList: UserRecommendationItem[] = [];
    for (const id of rankedIds) {
      const u = enrichedMap.get(id);
      if (!u || excludeSet.has(id)) continue;
      // Do not surface private accounts in public/explore user suggestions (B2 privacy regression protection)
      if (u.isPrivate) continue;
      const info = scoreMap.get(id)!;
      finalList.push({
        userId: u.userId,
        username: u.username,
        name: u.name,
        avatarUrl: u.avatarUrl,
        verified: u.verified,
        followerCount: u.followerCount,
        reason: info.reason,
        mutualFollowers: mutualCountMap.get(id) ?? info.fofCount,
      });
    }

    await this.setCacheJson(
      cacheKey,
      { users: finalList },
      runtimeCfg.cacheTtlSeconds,
      userId,
      'users'
    );

    return { users: finalList.slice(0, limit) };
  }

  public async getSimilarContent(
    userId: string,
    contentType: RecContentType,
    contentId: string,
    limit: number = 10
  ): Promise<{ data: SimilarContentItem[] }> {
    const cacheKey = `similar:${contentType}:${contentId}:${userId}`;
    const cached = await this.getCacheJson<{ data: SimilarContentItem[] }>(cacheKey);
    if (cached) {
      return { data: cached.data.slice(0, limit) };
    }

    const runtimeCfg = await this.getRuntimeConfig();
    const database = this.db();

    const [followingIds, blockedIds, negativeSignals] = await Promise.all([
      this.coreClient.getFollowingIds(userId, 1000),
      this.coreClient.getBlockedIds(userId, 500),
      this.loadUserNegativeSignals(userId),
    ]);
    const followingSet = new Set(followingIds);
    const blockedSet = new Set(blockedIds);

    // Check source privacy if source belongs to a private or blocked user
    const sourceBatch = await this.coreClient.getContentBatch(
      contentType === 'post' ? [contentId] : [],
      contentType === 'reel' ? [contentId] : [],
      userId
    );
    const sourceItem =
      contentType === 'post' ? sourceBatch.posts[0] : sourceBatch.reels[0];
    if (sourceItem) {
      if (
        blockedSet.has(sourceItem.authorId) ||
        (sourceItem.isPrivate &&
          sourceItem.authorId !== userId &&
          !followingSet.has(sourceItem.authorId))
      ) {
        return { data: [] };
      }
    }

    const sourceEmb = await getContentEmbeddingsCollection(database).findOne({
      contentType,
      contentId,
    });

    if (!sourceEmb || sourceEmb.embeddingDim === 0 || sourceEmb.embedding.length === 0) {
      return { data: [] };
    }

    const sampled = await getContentEmbeddingsCollection(database)
      .aggregate<{ contentType: RecContentType; contentId: string; embedding: number[] }>([
        {
          $match: {
            contentType,
            embeddingDim: sourceEmb.embeddingDim,
            contentId: { $ne: contentId },
          },
        },
        { $sample: { size: 200 } },
        { $project: { contentType: 1, contentId: 1, embedding: 1 } },
      ])
      .toArray();

    if (sampled.length === 0) {
      return { data: [] };
    }

    const scored = sampled
      .map((s) => ({
        contentId: s.contentId,
        similarity: cosineSimilarity(sourceEmb.embedding, s.embedding),
      }))
      .sort((a, b) => b.similarity - a.similarity)
      .slice(0, Math.max(20, limit * 2));

    const simMap = new Map(scored.map((s) => [s.contentId, s.similarity]));
    const batch = await this.coreClient.getContentBatch(
      contentType === 'post' ? scored.map((s) => s.contentId) : [],
      contentType === 'reel' ? scored.map((s) => s.contentId) : [],
      userId
    );

    const items = contentType === 'post' ? batch.posts : batch.reels;
    const filtered: SimilarContentItem[] = [];

    for (const item of items) {
      const id =
        item.id ||
        (contentType === 'post'
          ? (item as CorePostItem).postId
          : (item as CoreReelItem).reelId);
      if (!id || id === contentId) continue;
      if (!isViewableBy(item.authorId, item.isPrivate, userId, followingSet, blockedSet)) {
        continue;
      }
      if (negativeSignals.contentIds.has(id) || negativeSignals.authorIds.has(item.authorId)) {
        continue;
      }
      const tags = (item.hashtags ?? []).map((t) => t.replace(/^#/, '').toLowerCase());
      if (tags.some((t) => negativeSignals.topics.has(t))) {
        continue;
      }
      filtered.push({
        contentType,
        content: { ...item, id },
        similarity: Number((simMap.get(id) ?? 0).toFixed(4)),
      });
    }

    const mmrLambda = await this.getMmrLambda();
    const diversified =
      filtered.length > 1
        ? mmrRerank(
            filtered.map((item) => ({
              orig: item,
              score: item.similarity,
              contentType: item.contentType,
              authorId: item.content.authorId,
              hashtags: item.content.hashtags ?? [],
              createdAt: item.content.createdAt,
            })),
            mmrLambda,
            filtered.length,
            { normalizeScores: false }
          ).map((entry) => entry.orig)
        : filtered;

    await this.setCacheJson(
      cacheKey,
      { data: diversified },
      runtimeCfg.cacheTtlSeconds,
      userId,
      'similar-content'
    );

    return { data: diversified.slice(0, limit) };
  }
}

export const defaultRecommendationService = new RecommendationService();
