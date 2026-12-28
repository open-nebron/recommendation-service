import type { Db } from 'mongodb';
import type { Redis } from 'ioredis';
import {
  getContentEmbeddingsCollection,
  getContentMetadataCollection,
  getNegativeSignalsCollection,
  getUserContentAffinityCollection,
  getUserInteractionsCollection,
} from '../../plugins/mongo.js';
import { cosineSimilarity } from '../../utils/math.js';
import { mmrRerank } from '../ranking/mmr.js';
import { loadSessionAffinity, updateStreamingAffinity } from '../affinity/streaming.js';
import {
  buildSessionRerankContext,
  computeSessionBoostForReel,
  loadSessionReelSequence,
  pushSessionReelEvent,
} from './session-reranker.js';
import type { CoreBackendClient, CoreReelItem } from './core-client.js';

export const REEL_WATCH_EVENTS_COL = 'reel_watch_events';
export const REEL_STATS_COL = 'reel_ml_stats';
export const REEL_SEEN_KEY_PREFIX = 'rec:reels:seen:';
export const REEL_WEIGHTS_REDIS_KEY = 'rec:reels:weights';
export const REEL_SEEN_TTL_SECONDS = 7 * 24 * 60 * 60; // 7 days

export type ReelEventType = 'watch' | 'skip_fast' | 'rewatch' | 'not_interested';

export interface ReelWatchEventInput {
  reelId: string;
  authorId?: string;
  hashtags?: string[];
  eventType?: ReelEventType;
  watchTimeSec: number;
  durationSec: number;
  loops?: number;
  source?: string;
}

export interface ReelWeightsConfig {
  completion: number;
  rewatch: number;
  skipPenalty: number;
  velocity: number;
  affinity: number;
  similarity: number;
  recency: number;
  exploration: number;
}

export const DEFAULT_REEL_WEIGHTS: ReelWeightsConfig = {
  completion: 0.28,
  rewatch: 0.14,
  skipPenalty: 0.18,
  velocity: 0.16,
  affinity: 0.18,
  similarity: 0.12,
  recency: 0.08,
  exploration: 0.04,
};

export interface ReelMlStatsDoc {
  reelId: string;
  impressions: number;
  totalWatchSec: number;
  totalDurationSec: number;
  completions: number;
  rewatches: number;
  fastSkips: number;
  notInterested: number;
  avgCompletionRate: number;
  updatedAt: Date;
}

export interface RankedReelItem {
  contentType: 'reel';
  content: CoreReelItem;
  score: number;
  reason: 'following' | 'similar_interest' | 'trending' | 'discovery' | 'unseen';
  reasonLabel: string;
  scoreBreakdown: {
    completion: number;
    rewatch: number;
    skipPenalty: number;
    velocity: number;
    affinity: number;
    similarity: number;
    recency: number;
    unseenBoost: number;
    sessionBoost: number;
    semanticMomentum: number;
    exploration: number;
  };
}

export interface ReelsFeedResponse {
  data: RankedReelItem[];
  hasMore: boolean;
  cursor: string | null;
  modelVersion: string;
  isColdStart: boolean;
  sessionEventsCount: number;
}

function clamp01(v: number): number {
  return Math.max(0, Math.min(1, v));
}

async function loadReelWeights(redis: Redis | null): Promise<{
  weights: ReelWeightsConfig;
  version: string;
}> {
  if (!redis) return { weights: DEFAULT_REEL_WEIGHTS, version: 'heuristic-v1' };
  try {
    const raw = await redis.get(REEL_WEIGHTS_REDIS_KEY);
    if (!raw) return { weights: DEFAULT_REEL_WEIGHTS, version: 'heuristic-v1' };
    const parsed = JSON.parse(raw) as Partial<ReelWeightsConfig> & { version?: string };
    return {
      weights: {
        completion: typeof parsed.completion === 'number' ? parsed.completion : DEFAULT_REEL_WEIGHTS.completion,
        rewatch: typeof parsed.rewatch === 'number' ? parsed.rewatch : DEFAULT_REEL_WEIGHTS.rewatch,
        skipPenalty: typeof parsed.skipPenalty === 'number' ? parsed.skipPenalty : DEFAULT_REEL_WEIGHTS.skipPenalty,
        velocity: typeof parsed.velocity === 'number' ? parsed.velocity : DEFAULT_REEL_WEIGHTS.velocity,
        affinity: typeof parsed.affinity === 'number' ? parsed.affinity : DEFAULT_REEL_WEIGHTS.affinity,
        similarity: typeof parsed.similarity === 'number' ? parsed.similarity : DEFAULT_REEL_WEIGHTS.similarity,
        recency: typeof parsed.recency === 'number' ? parsed.recency : DEFAULT_REEL_WEIGHTS.recency,
        exploration: typeof parsed.exploration === 'number' ? parsed.exploration : DEFAULT_REEL_WEIGHTS.exploration,
      },
      version: parsed.version || 'learned-v1',
    };
  } catch {
    return { weights: DEFAULT_REEL_WEIGHTS, version: 'heuristic-v1' };
  }
}

/**
 * Ingest real-time Reels watch telemetry (watch_time, completion_rate, rewatch, skip_fast).
 */
export async function recordReelEvent(params: {
  userId: string;
  input: ReelWatchEventInput;
  db: Db;
  redis: Redis | null;
}): Promise<{ recorded: true; eventType: ReelEventType; completionRate: number; sessionSequenceLength: number }> {
  const { userId, input, db, redis } = params;
  const now = new Date();
  const watchTimeSec = Math.max(0, Math.min(300, Number(input.watchTimeSec) || 0));
  const durationSec = Math.max(1, Math.min(300, Number(input.durationSec) || 15));
  const loops = Math.max(0, Math.floor(Number(input.loops) || 0));
  const completionRate = clamp01(watchTimeSec / durationSec);

  const eventType: ReelEventType =
    input.eventType ??
    (loops >= 1
      ? 'rewatch'
      : watchTimeSec < 2.0 && completionRate < 0.25
        ? 'skip_fast'
        : 'watch');

  const isComplete = completionRate >= 0.75 || loops >= 1;
  const isRewatch = loops >= 1 || eventType === 'rewatch';
  const isFastSkip = eventType === 'skip_fast' || (watchTimeSec < 2.0 && completionRate < 0.25);

  // 1. Append raw training example for offline LightGBM/logistic ranker trainer
  await db.collection(REEL_WATCH_EVENTS_COL).insertOne({
    userId,
    reelId: input.reelId,
    authorId: input.authorId ?? null,
    hashtags: (input.hashtags ?? []).map((h) => h.replace(/^#/, '').toLowerCase()),
    eventType,
    watchTimeSec,
    durationSec,
    completionRate,
    loops,
    isComplete,
    isRewatch,
    isFastSkip,
    source: input.source ?? 'reels',
    at: now,
  });

  // 2. Roll up per-reel ML aggregates
  await db.collection(REEL_STATS_COL).updateOne(
    { reelId: input.reelId },
    {
      $inc: {
        impressions: 1,
        totalWatchSec: watchTimeSec,
        totalDurationSec: durationSec,
        completions: isComplete ? 1 : 0,
        rewatches: isRewatch ? 1 : 0,
        fastSkips: isFastSkip ? 1 : 0,
        notInterested: eventType === 'not_interested' ? 1 : 0,
      },
      $set: { updatedAt: now },
    },
    { upsert: true }
  );

  // Update smoothed avgCompletionRate
  const statDoc = await db.collection<ReelMlStatsDoc>(REEL_STATS_COL).findOne({ reelId: input.reelId });
  if (statDoc && statDoc.totalDurationSec > 0) {
    const avg = clamp01(statDoc.totalWatchSec / statDoc.totalDurationSec);
    await db.collection(REEL_STATS_COL).updateOne(
      { reelId: input.reelId },
      { $set: { avgCompletionRate: avg } }
    );
  }

  // 3. Mark seen in Redis so future Reels fetches prioritize unseen videos
  if (redis) {
    const seenKey = `${REEL_SEEN_KEY_PREFIX}${userId}`;
    await redis
      .pipeline()
      .sadd(seenKey, input.reelId)
      .expire(seenKey, REEL_SEEN_TTL_SECONDS)
      .exec()
      .catch(() => {});
  }

  // 4. Feed strong positive/negative signals into user_interactions & real-time affinity
  if (isComplete || isRewatch) {
    const weight = isRewatch ? 1.2 : 0.7;
    await getUserInteractionsCollection(db)
      .insertOne({
        userId,
        contentType: 'reel',
        contentId: input.reelId,
        interactionType: 'view_long',
        weight,
        at: now,
      })
      .catch(() => {});

    await updateStreamingAffinity(
      {
        userId,
        contentType: 'reel',
        contentId: input.reelId,
        interactionType: 'view_long',
        deltaWeight: weight,
        authorId: input.authorId,
        hashtags: input.hashtags,
      },
      db,
      redis
    );
  } else if (isFastSkip) {
    await updateStreamingAffinity(
      {
        userId,
        contentType: 'reel',
        contentId: input.reelId,
        interactionType: 'view_long',
        deltaWeight: -0.25,
        authorId: input.authorId,
        hashtags: input.hashtags,
      },
      db,
      redis
    );
  }

  if (eventType === 'not_interested') {
    await getNegativeSignalsCollection(db)
      .updateOne(
        { userId, targetType: 'content', targetId: input.reelId },
        { $set: { userId, targetType: 'content', targetId: input.reelId, reason: 'not_interested', at: now } },
        { upsert: true }
      )
      .catch(() => {});
  }

  // 5. Append to rolling 20-swipe session sequence for instant 2–3 swipe re-ranking
  const sessionSequenceLength = await pushSessionReelEvent(redis, userId, {
    reelId: input.reelId,
    authorId: input.authorId ?? null,
    hashtags: (input.hashtags ?? []).map((h) => h.replace(/^#/, '').toLowerCase()).filter(Boolean),
    eventType,
    completionRate,
    durationSec,
    isComplete,
    isRewatch,
    isFastSkip,
    at: now.getTime(),
  });

  return { recorded: true, eventType, completionRate, sessionSequenceLength };
}

/**
 * Dedicated Reels recommendation feed combining watch-completion, rewatch rate,
 * skip penalty, velocity, long-term + 30-min session affinity, Xenova embeddings,
 * unseen boost, and MMR creator/topic diversity.
 */
export async function getReelsFeed(params: {
  userId: string;
  limit: number;
  cursor?: string;
  db: Db;
  redis: Redis | null;
  coreClient: CoreBackendClient;
}): Promise<ReelsFeedResponse> {
  const { userId, limit, cursor, db, redis, coreClient } = params;
  const nowMs = Date.now();
  const offset = cursor ? Math.max(0, parseInt(Buffer.from(cursor, 'base64url').toString('utf8'), 10) || 0) : 0;

  const [
    followingIds,
    blockedIds,
    affinityDoc,
    negDocs,
    sessionState,
    sessionSeq,
    seenIdsRaw,
    weightsCfg,
    trendingRes,
  ] = await Promise.all([
    coreClient.getFollowingIds(userId, 200).catch(() => [] as string[]),
    coreClient.getBlockedIds(userId, 200).catch(() => [] as string[]),
    getUserContentAffinityCollection(db).findOne({ userId }).catch(() => null),
    getNegativeSignalsCollection(db).find({ userId }).toArray().catch(() => []),
    loadSessionAffinity(redis, userId),
    loadSessionReelSequence(redis, userId),
    redis ? redis.smembers(`${REEL_SEEN_KEY_PREFIX}${userId}`).catch(() => [] as string[]) : Promise.resolve([] as string[]),
    loadReelWeights(redis),
    coreClient.getTrending(50, [], userId).catch(() => ({ posts: [], reels: [] })),
  ]);

  const followingSet = new Set(followingIds);
  const blockedSet = new Set(blockedIds);
  const seenSet = new Set(seenIdsRaw);
  const negContentSet = new Set(negDocs.filter((n) => n.targetType === 'content').map((n) => n.targetId));
  const negAuthorSet = new Set(negDocs.filter((n) => n.targetType === 'author').map((n) => n.targetId));

  // Also pull recent reels from followed creators so following content enters the blend
  const followedReelsRes =
    followingIds.length > 0
      ? await coreClient.getContentByAuthors(followingIds.slice(0, 50), 30, 30, userId).catch(() => ({ posts: [], reels: [] }))
      : { posts: [], reels: [] };

  // Deduplicate candidate reels
  const reelMap = new Map<string, CoreReelItem>();
  for (const r of [...(trendingRes.reels ?? []), ...(followedReelsRes.reels ?? [])]) {
    const id = r.id || r.reelId;
    if (!id) continue;
    if (blockedSet.has(r.authorId) || negAuthorSet.has(r.authorId) || negContentSet.has(id)) continue;
    reelMap.set(id, { ...r, id, reelId: id });
  }

  const candidates = Array.from(reelMap.values());
  if (candidates.length === 0) {
    return {
      data: [],
      hasMore: false,
      cursor: null,
      modelVersion: weightsCfg.version,
      isColdStart: true,
      sessionEventsCount: sessionSeq.length,
    };
  }

  const reelIds = candidates.map((r) => r.id);
  const allEmbIds = Array.from(new Set([...reelIds, ...sessionSeq.map((ev) => ev.reelId)]));
  const [statDocs, embDocs, metaTagDocs] = await Promise.all([
    db.collection<ReelMlStatsDoc>(REEL_STATS_COL).find({ reelId: { $in: reelIds } }).toArray().catch(() => []),
    getContentEmbeddingsCollection(db)
      .find({ contentType: 'reel', contentId: { $in: allEmbIds }, embeddingDim: { $gt: 0 } })
      .toArray()
      .catch(() => []),
    getContentMetadataCollection(db)
      .find(
        { contentType: 'reel', contentId: { $in: allEmbIds } },
        { projection: { contentId: 1, hashtags: 1, mediaTags: 1 } }
      )
      .toArray()
      .catch(() => []),
  ]);

  const statMap = new Map(statDocs.map((s) => [s.reelId, s]));
  const embMap = new Map(embDocs.map((e) => [e.contentId, e.embedding]));
  const tagMap = new Map<string, string[]>();
  for (const m of metaTagDocs) {
    const merged = [
      ...(Array.isArray(m.hashtags) ? m.hashtags : []),
      ...(Array.isArray(m.mediaTags) ? m.mediaTags : []),
    ]
      .map((t) => String(t).trim().toLowerCase())
      .filter(Boolean);
    if (merged.length > 0) tagMap.set(m.contentId, merged);
  }
  const sessionCtx = buildSessionRerankContext(sessionSeq, embMap, tagMap);

  const topAuthors = new Map<string, number>();
  let maxAuthorWeight = 0;
  for (const a of affinityDoc?.topAuthors ?? []) {
    topAuthors.set(a.authorId, a.weight);
    if (a.weight > maxAuthorWeight) maxAuthorWeight = a.weight;
  }
  const userEmb = affinityDoc?.embedding ?? [];

  const isColdStart =
    !affinityDoc && !sessionState.hasActiveSession && sessionSeq.length === 0 && seenSet.size === 0;
  const w = weightsCfg.weights;

  const scored = candidates.map((reel) => {
    const stat = statMap.get(reel.id);
    const createdMs = new Date(reel.createdAt).getTime();
    const ageHours = Number.isNaN(createdMs) ? 120 : Math.max(0, (nowMs - createdMs) / 3_600_000);

    // Bayesian smoothed watch metrics (avoids noisy small-sample swings)
    const imps = stat?.impressions ?? 0;
    const completion = (imps * (stat?.avgCompletionRate ?? 0.5) + 5 * 0.55) / (imps + 5);
    const rewatch = ((stat?.rewatches ?? 0) + 0.5) / (imps + 8);
    const skipPenalty = ((stat?.fastSkips ?? 0) + 0.5) / (imps + 8);

    // Velocity (shares & saves heavily weighted for Reels)
    const weightedEng =
      Math.max(0, reel.likeCount ?? 0) +
      2 * Math.max(0, reel.commentCount ?? 0) +
      3 * Math.max(0, reel.saveCount ?? 0) +
      4 * Math.max(0, reel.shareCount ?? 0);
    const velocity = Math.min(1, Math.log1p(weightedEng / Math.max(1, ageHours)) / Math.log1p(500));

    // Author + 30-min session affinity
    const isFollowed = followingSet.has(reel.authorId);
    const authorW = topAuthors.get(reel.authorId) ?? 0;
    let affinity = (isFollowed ? 0.55 : 0.15) + (maxAuthorWeight > 0 ? (authorW / maxAuthorWeight) * 0.45 : 0);
    if (sessionState.hasActiveSession) {
      const sW = sessionState.sessionAuthors.get(reel.authorId) ?? 0;
      const sSignal = sessionState.maxSessionAuthorWeight > 0 ? sW / sessionState.maxSessionAuthorWeight : 0;
      affinity = clamp01(0.75 * affinity + 0.25 * sSignal);
    } else {
      affinity = clamp01(affinity);
    }

    // Embedding similarity (if user & reel both have 384-dim Xenova vectors)
    const rEmb = embMap.get(reel.id);
    const similarity =
      userEmb.length > 0 && rEmb && rEmb.length === userEmb.length
        ? clamp01((cosineSimilarity(userEmb, rEmb) + 1) / 2)
        : 0;

    // Recency decay
    const recency = ageHours < 2 ? 1.0 : ageHours < 24 ? 0.75 : ageHours < 168 ? 0.45 : 0.2;

    // Unseen boost so fresh Reels always surface above already-watched ones
    const unseenBoost = seenSet.has(reel.id) ? 0 : 0.22;

    // Live 20-swipe session sequence re-ranking (adapts noticeably in 2–3 swipes)
    const candidateTags = Array.from(
      new Set([
        ...(reel.hashtags ?? []).map((h) => h.replace(/^#/, '').toLowerCase()),
        ...(tagMap.get(reel.id) ?? []),
      ])
    );
    const sessionScore = computeSessionBoostForReel(sessionCtx, {
      reelId: reel.id,
      authorId: reel.authorId,
      tags: candidateTags,
      durationSec: reel.duration,
      embedding: rEmb,
    });

    // Deterministic slight exploration jitter per hour
    const hash = Array.from(`${userId}:${reel.id}:${Math.floor(nowMs / 3_600_000)}`).reduce(
      (acc, ch) => (acc * 31 + ch.charCodeAt(0)) % 1000,
      7
    );
    const exploration = hash / 1000;

    const score =
      w.completion * completion +
      w.rewatch * rewatch -
      w.skipPenalty * skipPenalty +
      w.velocity * velocity +
      w.affinity * affinity +
      w.similarity * similarity +
      w.recency * recency +
      unseenBoost +
      sessionScore.sessionBoost +
      w.exploration * exploration;

    const reason: RankedReelItem['reason'] =
      sessionScore.sessionBoost >= 0.1
        ? 'similar_interest'
        : isFollowed
          ? 'following'
          : similarity >= 0.65
            ? 'similar_interest'
            : !seenSet.has(reel.id)
              ? 'unseen'
              : velocity >= 0.4
                ? 'trending'
                : 'discovery';

    const reasonLabel =
      sessionScore.sessionBoost >= 0.1
        ? 'Matches what you just watched'
        : reason === 'following'
          ? 'From someone you follow'
          : reason === 'similar_interest'
            ? 'Matches your vibe'
            : reason === 'trending'
              ? 'Trending now'
              : 'Picked for you';

    return {
      contentType: 'reel' as const,
      content: reel,
      authorId: reel.authorId,
      hashtags: reel.hashtags ?? [],
      createdAt: reel.createdAt,
      score,
      reason,
      reasonLabel,
      scoreBreakdown: {
        completion,
        rewatch,
        skipPenalty,
        velocity,
        affinity,
        similarity,
        recency,
        unseenBoost,
        sessionBoost: sessionScore.sessionBoost,
        semanticMomentum: sessionScore.semanticMomentum,
        exploration,
      },
    };
  });

  // MMR diversity rerank so the same creator doesn't appear back-to-back
  const reranked = mmrRerank(scored, 0.65, scored.length);
  const page = reranked.slice(offset, offset + limit);
  const hasMore = offset + limit < reranked.length;

  return {
    data: page.map(({ authorId: _a, hashtags: _h, createdAt: _c, ...rest }) => rest),
    hasMore,
    cursor: hasMore ? Buffer.from(String(offset + limit), 'utf8').toString('base64url') : null,
    modelVersion: weightsCfg.version,
    isColdStart,
    sessionEventsCount: sessionSeq.length,
  };
}
