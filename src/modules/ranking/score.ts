import type { CorePostItem, CoreReelItem } from '../recommendations/core-client.js';

export type RankableContent = (CorePostItem | CoreReelItem) & {
  activeReportCount?: number;
  negativeSignalsCount?: number;
  sensitive?: boolean;
  uniqueCommenterCount?: number;
};

export interface ViewerContext {
  userId: string;
  followingSet: Set<string>;
  topAuthors: Map<string, number>;
  maxAuthorWeight: number;
  interactedAuthors?: Set<string>;
  negativeSignaledAuthors?: Set<string>;
  negativeSignaledContent?: Set<string>;
  negativeSignaledTopics?: Set<string>;
  hasActiveSession?: boolean;
  sessionAuthors?: Map<string, number>;
  maxSessionAuthorWeight?: number;
  sessionHashtags?: Map<string, number>;
  maxSessionHashtagWeight?: number;
}

export interface ScoreBreakdown {
  velocity: number;
  quality: number;
  affinity: number;
  recency: number;
  exploration: number;
}

export interface ScoredContentResult {
  score: number;
  scoreBreakdown: ScoreBreakdown;
}

export const RANKING_WEIGHTS = {
  velocity: 0.32,
  quality: 0.23,
  affinity: 0.25,
  recency: 0.15,
  exploration: 0.05,
} as const;

export const DEFAULT_EXPLORATION_EPSILON = 0.08;

function clamp01(value: number): number {
  return Math.max(0, Math.min(1, value));
}

/**
 * Engagement per hour since posting, log-normalized to [0, 1].
 */
export function velocityScore(content: RankableContent, nowMs: number = Date.now()): number {
  const createdMs = new Date(content.createdAt).getTime();
  const elapsedHours = Number.isNaN(createdMs)
    ? 24
    : Math.max(0, (nowMs - createdMs) / 3_600_000);
  const ageHours = Math.max(1, elapsedHours);

  const weightedEngagement =
    Math.max(0, content.likeCount ?? 0) +
    2 * Math.max(0, content.commentCount ?? 0) +
    3 * Math.max(0, content.shareCount ?? 0) +
    2 * Math.max(0, content.saveCount ?? 0);

  const rawVelocity = weightedEngagement / ageHours;
  return Math.min(1.0, Math.log1p(rawVelocity) / Math.log1p(1000));
}

/**
 * Heuristic content quality and safety score clamped to [0, 1].
 */
export function qualityScore(content: RankableContent): number {
  let q = 1.0;

  if ((content.activeReportCount ?? 0) > 0) q -= 0.3;
  if ((content.negativeSignalsCount ?? 0) >= 5) q -= 0.2;
  if (content.sensitive === true) q -= 0.2;

  const postBody = (content as CorePostItem).body;
  const reelCaption = (content as CoreReelItem).caption;
  const textLen =
    typeof postBody === 'string'
      ? postBody.trim().length
      : typeof reelCaption === 'string'
        ? reelCaption.trim().length
        : 0;
  const hasMedia = Boolean(
    (content as CorePostItem).imageUrl || (content as CoreReelItem).videoUrl
  );

  if (textLen < 10 && !hasMedia) q -= 0.1;
  if (content.author?.verified) q += 0.1;
  if ((content.uniqueCommenterCount ?? 0) >= 3) q += 0.05;

  return clamp01(q);
}

/**
 * Piecewise linear recency decay curve tuned to feed freshness.
 */
export function recencyScore(content: RankableContent, nowMs: number = Date.now()): number {
  const createdMs = new Date(content.createdAt).getTime();
  const ageHours = Number.isNaN(createdMs)
    ? 200
    : Math.max(0, (nowMs - createdMs) / 3_600_000);

  if (ageHours < 1) return 1.0;
  if (ageHours < 6) return 1.0 - (ageHours - 1) * 0.08;
  if (ageHours < 24) return 0.6 - (ageHours - 6) * 0.02;
  if (ageHours < 168) return 0.24 - (ageHours - 24) * 0.001;
  return 0.05;
}

/**
 * Computes session-based short-term interest signal in [0, 1] from active 30-min Redis state.
 */
export function sessionAffinityScore(content: RankableContent, viewerContext: ViewerContext): number {
  if (!viewerContext.hasActiveSession) return 0;

  const sessionAuthorWeight = viewerContext.sessionAuthors?.get(content.authorId) ?? 0;
  const maxAuthor = viewerContext.maxSessionAuthorWeight ?? 0;
  const authorSignal =
    sessionAuthorWeight > 0 && maxAuthor > 0 ? sessionAuthorWeight / maxAuthor : 0;

  let bestTagWeight = 0;
  if (content.hashtags && content.hashtags.length > 0 && viewerContext.sessionHashtags) {
    for (const rawTag of content.hashtags) {
      const w = viewerContext.sessionHashtags.get(rawTag.replace(/^#/, '').toLowerCase()) ?? 0;
      if (w > bestTagWeight) bestTagWeight = w;
    }
  }
  const maxTag = viewerContext.maxSessionHashtagWeight ?? 0;
  const tagSignal = bestTagWeight > 0 && maxTag > 0 ? bestTagWeight / maxTag : 0;

  if (authorSignal > 0 && tagSignal > 0) {
    return clamp01(0.7 * authorSignal + 0.3 * tagSignal);
  }
  if (authorSignal > 0) return clamp01(authorSignal);
  if (tagSignal > 0) return clamp01(tagSignal);
  return 0;
}

/**
 * Author affinity for this viewer blending long-term affinity with 30-min session interest.
 */
export function affinityScore(content: RankableContent, viewerContext: ViewerContext): number {
  if (viewerContext.negativeSignaledAuthors?.has(content.authorId)) {
    return 0;
  }

  const isFollowed = viewerContext.followingSet.has(content.authorId);
  const weight = viewerContext.topAuthors.get(content.authorId) ?? 0;
  const maxWeight = viewerContext.maxAuthorWeight;
  const hasInteracted =
    weight > 0 || Boolean(viewerContext.interactedAuthors?.has(content.authorId));

  let longTerm = 0;
  if (isFollowed) {
    longTerm += 0.6;
  }
  if (weight > 0 && maxWeight > 0) {
    longTerm += (weight / maxWeight) * 0.4;
  }
  if (!isFollowed && !hasInteracted) {
    longTerm += 0.2;
  }
  longTerm = clamp01(longTerm);

  if (!viewerContext.hasActiveSession) {
    return longTerm;
  }

  const session = sessionAffinityScore(content, viewerContext);
  return clamp01(0.75 * longTerm + 0.25 * session);
}

export type RankingWeightsConfig = {
  velocity: number;
  quality: number;
  affinity: number;
  recency: number;
  exploration: number;
};

/**
 * Multi-signal Ranking v2 scorer combining velocity, quality, affinity, recency, and exploration.
 */
export function computeRankingScore(
  content: RankableContent,
  viewerContext: ViewerContext,
  explorationBonus: number = 0,
  nowMs: number = Date.now(),
  weightsOverride?: Partial<RankingWeightsConfig>
): ScoredContentResult {
  const velocity = velocityScore(content, nowMs);
  const quality = qualityScore(content);
  const affinity = affinityScore(content, viewerContext);
  const recency = recencyScore(content, nowMs);
  const exploration = clamp01(explorationBonus);

  const weights: RankingWeightsConfig = {
    velocity: weightsOverride?.velocity ?? RANKING_WEIGHTS.velocity,
    quality: weightsOverride?.quality ?? RANKING_WEIGHTS.quality,
    affinity: weightsOverride?.affinity ?? RANKING_WEIGHTS.affinity,
    recency: weightsOverride?.recency ?? RANKING_WEIGHTS.recency,
    exploration: weightsOverride?.exploration ?? RANKING_WEIGHTS.exploration,
  };

  const score =
    weights.velocity * velocity +
    weights.quality * quality +
    weights.affinity * affinity +
    weights.recency * recency +
    weights.exploration * exploration;

  return {
    score,
    scoreBreakdown: {
      velocity,
      quality,
      affinity,
      recency,
      exploration,
    },
  };
}
