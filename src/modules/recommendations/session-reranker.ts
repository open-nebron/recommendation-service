import type { Redis } from 'ioredis';
import { cosineSimilarity } from '../../utils/math.js';

export const SESSION_REELS_SEQ_PREFIX = 'session:reels:seq:';
export const SESSION_REELS_SEQ_MAX = 20;
export const SESSION_REELS_SEQ_TTL_SECONDS = 2 * 60 * 60; // 2 hours
export const SESSION_DECAY_FACTOR = 0.8;

export interface SessionReelEvent {
  reelId: string;
  authorId: string | null;
  hashtags: string[];
  eventType: 'watch' | 'skip_fast' | 'rewatch' | 'not_interested';
  completionRate: number;
  durationSec: number;
  isComplete: boolean;
  isRewatch: boolean;
  isFastSkip: boolean;
  at: number; // epoch ms
}

export interface SessionRerankContext {
  events: SessionReelEvent[];
  posCentroid: number[];
  negCentroid: number[];
  posWeightSum: number;
  negWeightSum: number;
  authorPos: Map<string, number>;
  authorNeg: Map<string, number>;
  tagPos: Map<string, number>;
  tagNeg: Map<string, number>;
  recentReelDecay: Map<string, number>;
  preferredDurationSec: number | null;
}

export interface SessionRerankScore {
  sessionBoost: number;
  semanticMomentum: number;
  authorMomentum: number;
  tagMomentum: number;
  repeatPenalty: number;
  durationNudge: number;
}

function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v));
}

export function sessionReelsSeqKey(userId: string): string {
  return `${SESSION_REELS_SEQ_PREFIX}${userId}`;
}

export async function pushSessionReelEvent(
  redis: Redis | null | undefined,
  userId: string,
  event: SessionReelEvent
): Promise<number> {
  if (!redis || !userId || !event.reelId) return 0;
  try {
    const key = sessionReelsSeqKey(userId);
    const payload = JSON.stringify({
      reelId: event.reelId,
      authorId: event.authorId ?? null,
      hashtags: event.hashtags.slice(0, 20),
      eventType: event.eventType,
      completionRate: Number(clamp(event.completionRate, 0, 1).toFixed(4)),
      durationSec: Number(clamp(event.durationSec, 1, 300).toFixed(1)),
      isComplete: Boolean(event.isComplete),
      isRewatch: Boolean(event.isRewatch),
      isFastSkip: Boolean(event.isFastSkip),
      at: event.at,
    });
    const res = await redis
      .pipeline()
      .lpush(key, payload)
      .ltrim(key, 0, SESSION_REELS_SEQ_MAX - 1)
      .expire(key, SESSION_REELS_SEQ_TTL_SECONDS)
      .exec();
    const len = Number(res?.[0]?.[1] ?? 1);
    return Number.isFinite(len) ? Math.min(len, SESSION_REELS_SEQ_MAX) : 1;
  } catch {
    return 0;
  }
}

export async function loadSessionReelSequence(
  redis: Redis | null | undefined,
  userId: string
): Promise<SessionReelEvent[]> {
  if (!redis || !userId) return [];
  try {
    const raw = await redis.lrange(sessionReelsSeqKey(userId), 0, SESSION_REELS_SEQ_MAX - 1);
    if (!raw || raw.length === 0) return [];
    const out: SessionReelEvent[] = [];
    for (const item of raw) {
      try {
        const parsed = JSON.parse(item) as Partial<SessionReelEvent>;
        if (!parsed.reelId || typeof parsed.reelId !== 'string') continue;
        out.push({
          reelId: parsed.reelId,
          authorId: typeof parsed.authorId === 'string' ? parsed.authorId : null,
          hashtags: Array.isArray(parsed.hashtags)
            ? parsed.hashtags.map((h) => String(h).trim().toLowerCase()).filter(Boolean)
            : [],
          eventType:
            parsed.eventType === 'skip_fast' ||
            parsed.eventType === 'rewatch' ||
            parsed.eventType === 'not_interested'
              ? parsed.eventType
              : 'watch',
          completionRate: clamp(Number(parsed.completionRate ?? 0), 0, 1),
          durationSec: clamp(Number(parsed.durationSec ?? 15), 1, 300),
          isComplete: Boolean(parsed.isComplete),
          isRewatch: Boolean(parsed.isRewatch),
          isFastSkip: Boolean(parsed.isFastSkip),
          at: typeof parsed.at === 'number' ? parsed.at : Date.now(),
        });
      } catch {
        // skip malformed entry
      }
    }
    return out;
  } catch {
    return [];
  }
}

function addWeightedVector(acc: number[], vec: number[], weight: number): number[] {
  if (weight <= 0 || vec.length === 0) return acc;
  if (acc.length === 0) {
    return vec.map((v) => v * weight);
  }
  if (acc.length !== vec.length) return acc;
  for (let i = 0; i < acc.length; i += 1) {
    acc[i] += vec[i] * weight;
  }
  return acc;
}

function normalizeVector(vec: number[]): number[] {
  if (vec.length === 0) return vec;
  let sumSq = 0;
  for (let i = 0; i < vec.length; i += 1) sumSq += vec[i] * vec[i];
  const norm = Math.sqrt(sumSq);
  if (norm < 1e-8) return [];
  return vec.map((v) => v / norm);
}

/**
 * Builds an exponentially recency-decayed session context from the last 20 swipes.
 * Positive/negative embedding centroids let the ranker pivot noticeably within 2–3 swipes.
 */
export function buildSessionRerankContext(
  events: SessionReelEvent[],
  embMap: Map<string, number[]>,
  tagMap?: Map<string, string[]>
): SessionRerankContext {
  let posAcc: number[] = [];
  let negAcc: number[] = [];
  let posWeightSum = 0;
  let negWeightSum = 0;
  const authorPos = new Map<string, number>();
  const authorNeg = new Map<string, number>();
  const tagPos = new Map<string, number>();
  const tagNeg = new Map<string, number>();
  const recentReelDecay = new Map<string, number>();

  let durWeightedSum = 0;
  let durWeightTotal = 0;

  for (let i = 0; i < events.length; i += 1) {
    const ev = events[i];
    const decay = Math.pow(SESSION_DECAY_FACTOR, i);
    const prevDecay = recentReelDecay.get(ev.reelId) ?? 0;
    if (decay > prevDecay) recentReelDecay.set(ev.reelId, decay);

    const emb = embMap.get(ev.reelId);
    const combinedTags = new Set<string>(ev.hashtags);
    const extraTags = tagMap?.get(ev.reelId);
    if (extraTags) {
      for (const t of extraTags) {
        const clean = t.trim().toLowerCase();
        if (clean) combinedTags.add(clean);
      }
    }

    const isPositive = ev.isRewatch || ev.isComplete || ev.completionRate >= 0.55;
    const isNegative =
      ev.eventType === 'not_interested' ||
      ev.isFastSkip ||
      (!isPositive && ev.completionRate < 0.28);

    if (isPositive) {
      const strength = decay * (ev.isRewatch ? 1.6 : ev.isComplete ? 1.15 : Math.max(0.5, ev.completionRate));
      posWeightSum += strength;
      if (emb && emb.length > 0) {
        posAcc = addWeightedVector(posAcc, emb, strength);
      }
      if (ev.authorId) {
        authorPos.set(ev.authorId, (authorPos.get(ev.authorId) ?? 0) + strength);
      }
      for (const tag of combinedTags) {
        tagPos.set(tag, (tagPos.get(tag) ?? 0) + strength);
      }
      durWeightedSum += ev.durationSec * strength;
      durWeightTotal += strength;
    } else if (isNegative) {
      const strength =
        decay *
        (ev.eventType === 'not_interested' ? 1.9 : ev.isFastSkip ? 1.15 : 0.65);
      negWeightSum += strength;
      if (emb && emb.length > 0) {
        negAcc = addWeightedVector(negAcc, emb, strength);
      }
      if (ev.authorId) {
        authorNeg.set(ev.authorId, (authorNeg.get(ev.authorId) ?? 0) + strength);
      }
      for (const tag of combinedTags) {
        tagNeg.set(tag, (tagNeg.get(tag) ?? 0) + strength);
      }
    }
  }

  return {
    events,
    posCentroid: normalizeVector(posAcc),
    negCentroid: normalizeVector(negAcc),
    posWeightSum,
    negWeightSum,
    authorPos,
    authorNeg,
    tagPos,
    tagNeg,
    recentReelDecay,
    preferredDurationSec: durWeightTotal >= 0.5 ? durWeightedSum / durWeightTotal : null,
  };
}

/**
 * Scores a single candidate reel against the user's live session sequence.
 * Designed to stay bounded so it pivots fast without permanently suppressing a small catalog.
 */
export function computeSessionBoostForReel(
  ctx: SessionRerankContext,
  candidate: {
    reelId: string;
    authorId: string;
    tags: string[];
    durationSec?: number;
    embedding?: number[];
  }
): SessionRerankScore {
  if (ctx.events.length === 0) {
    return {
      sessionBoost: 0,
      semanticMomentum: 0,
      authorMomentum: 0,
      tagMomentum: 0,
      repeatPenalty: 0,
      durationNudge: 0,
    };
  }

  // 1. Semantic momentum (cosine similarity to positive vs negative recent-swipe centroids)
  let semanticMomentum = 0;
  if (candidate.embedding && candidate.embedding.length > 0) {
    const posSim =
      ctx.posCentroid.length === candidate.embedding.length
        ? Math.max(0, cosineSimilarity(ctx.posCentroid, candidate.embedding))
        : 0;
    const negSim =
      ctx.negCentroid.length === candidate.embedding.length
        ? Math.max(0, cosineSimilarity(ctx.negCentroid, candidate.embedding))
        : 0;
    // Scale up slightly when user has just 1–3 swipes so adaptation feels immediate
    const rawDiff = posSim - 0.9 * negSim;
    semanticMomentum = clamp(rawDiff * 0.34, -0.24, 0.28);
  }

  // 2. Author momentum (reward liked creators, immediately cool down fast-skipped creators)
  const aPos = ctx.authorPos.get(candidate.authorId) ?? 0;
  const aNeg = ctx.authorNeg.get(candidate.authorId) ?? 0;
  const authorMomentum = clamp(aPos * 0.055 - aNeg * 0.09, -0.18, 0.10);

  // 3. Tag / media-tag momentum
  let tScore = 0;
  for (const rawTag of candidate.tags) {
    const t = rawTag.trim().toLowerCase();
    if (!t) continue;
    tScore += (ctx.tagPos.get(t) ?? 0) * 0.028 - (ctx.tagNeg.get(t) ?? 0) * 0.032;
  }
  const tagMomentum = clamp(tScore, -0.12, 0.12);

  // 4. Duration preference nudge
  let durationNudge = 0;
  if (ctx.preferredDurationSec !== null && typeof candidate.durationSec === 'number' && candidate.durationSec > 0) {
    const relDiff = Math.abs(candidate.durationSec - ctx.preferredDurationSec) / Math.max(15, ctx.preferredDurationSec);
    durationNudge = clamp(0.045 - relDiff * 0.06, -0.04, 0.045);
  }

  // 5. Recent-session repeat fatigue (strongest for the last 1–5 swipes)
  const seenDecay = ctx.recentReelDecay.get(candidate.reelId) ?? 0;
  const repeatPenalty = seenDecay > 0 ? clamp(0.14 + seenDecay * 0.14, 0.14, 0.28) : 0;

  const sessionBoost = clamp(
    semanticMomentum + authorMomentum + tagMomentum + durationNudge - repeatPenalty,
    -0.48,
    0.42
  );

  return {
    sessionBoost: Number(sessionBoost.toFixed(4)),
    semanticMomentum: Number(semanticMomentum.toFixed(4)),
    authorMomentum: Number(authorMomentum.toFixed(4)),
    tagMomentum: Number(tagMomentum.toFixed(4)),
    repeatPenalty: Number(repeatPenalty.toFixed(4)),
    durationNudge: Number(durationNudge.toFixed(4)),
  };
}
