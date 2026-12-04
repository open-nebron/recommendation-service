import crypto from 'node:crypto';
import type { RecContentType } from '../../plugins/mongo.js';
import type { CorePostItem, CoreReelItem } from './core-client.js';
import {
  computeRankingScore,
  DEFAULT_EXPLORATION_EPSILON,
  type RankingWeightsConfig,
  type ScoreBreakdown,
  type ViewerContext,
} from '../ranking/score.js';
import { DEFAULT_MMR_LAMBDA, mmrRerank } from '../ranking/mmr.js';
import { generateReason } from '../ranking/reason.js';

export type FeedReason = 'following' | 'similar_interest' | 'trending' | 'discovery';

export interface FeedCandidateInput {
  contentType: RecContentType;
  content: CorePostItem | CoreReelItem;
  reason: FeedReason;
  similarityScore?: number;
}

export interface BlendedFeedItem {
  contentType: RecContentType;
  content: CorePostItem | CoreReelItem;
  score: number;
  reason: FeedReason;
  scoreBreakdown: ScoreBreakdown;
  reasonLabel: string | null;
}

export interface BlendFeedOptions {
  epsilon?: number;
  mmrLambda?: number;
  applyMmr?: boolean;
  limit?: number;
  randomFn?: () => number;
  nowMs?: number;
  blendWeights?: Partial<RankingWeightsConfig>;
}

const REASON_PRIORITY: Record<FeedReason, number> = {
  following: 4,
  similar_interest: 3,
  trending: 2,
  discovery: 1,
};

function hasBlockedTopic(
  hashtags: string[] | undefined,
  blockedTopics: Set<string> | undefined
): boolean {
  if (!blockedTopics || blockedTopics.size === 0 || !hashtags || hashtags.length === 0) {
    return false;
  }
  return hashtags.some((t) => blockedTopics.has(t.replace(/^#/, '').toLowerCase()));
}

function deterministicExploreSample(
  userId: string,
  contentType: RecContentType,
  contentId: string,
  nowMs: number
): number {
  const bucket = Math.floor(nowMs / 3_600_000);
  const digest = crypto
    .createHash('sha256')
    .update(`${userId}:${contentType}:${contentId}:${bucket}`)
    .digest();
  const num = digest.readUInt32BE(0);
  return (num % 10000) / 10000;
}

/**
 * Deduplicates candidates, filters negative signals, applies Ranking v2 scoring,
 * populates human-readable reason labels, and reranks with MMR for diversity.
 */
export function blend(
  candidates: FeedCandidateInput[],
  viewerContext: ViewerContext,
  options: BlendFeedOptions = {}
): BlendedFeedItem[] {
  const epsilon = options.epsilon ?? DEFAULT_EXPLORATION_EPSILON;
  const mmrLambda = options.mmrLambda ?? DEFAULT_MMR_LAMBDA;
  const applyMmr = options.applyMmr ?? true;
  const nowMs = options.nowMs ?? Date.now();

  const deduped = new Map<string, FeedCandidateInput>();
  for (const candidate of candidates) {
    const id =
      candidate.content.id ||
      (candidate.contentType === 'post'
        ? (candidate.content as CorePostItem).postId
        : (candidate.content as CoreReelItem).reelId);
    if (!id) continue;

    if (viewerContext.negativeSignaledContent?.has(id)) continue;
    if (viewerContext.negativeSignaledAuthors?.has(candidate.content.authorId)) continue;
    if (hasBlockedTopic(candidate.content.hashtags, viewerContext.negativeSignaledTopics)) {
      continue;
    }

    const key = `${candidate.contentType}:${id}`;
    const existing = deduped.get(key);
    const normalizedContent = { ...candidate.content, id };
    if (!existing) {
      deduped.set(key, {
        ...candidate,
        content: normalizedContent,
      });
    } else if (REASON_PRIORITY[candidate.reason] > REASON_PRIORITY[existing.reason]) {
      deduped.set(key, {
        ...candidate,
        content: normalizedContent,
        similarityScore: Math.max(candidate.similarityScore ?? 0, existing.similarityScore ?? 0),
      });
    }
  }

  const intermediate: Array<{
    contentType: RecContentType;
    content: CorePostItem | CoreReelItem;
    score: number;
    reason: FeedReason;
    scoreBreakdown: ScoreBreakdown;
    similarityScore: number;
    authorId: string;
    hashtags: string[];
    createdAt: string;
  }> = [];

  for (const item of deduped.values()) {
    const sample = options.randomFn
      ? options.randomFn()
      : deterministicExploreSample(viewerContext.userId, item.contentType, item.content.id, nowMs);
    const explore = epsilon > 0 && sample < epsilon ? 1.0 : 0;
    const { score, scoreBreakdown } = computeRankingScore(
      item.content,
      viewerContext,
      explore,
      nowMs,
      options.blendWeights
    );
    intermediate.push({
      contentType: item.contentType,
      content: item.content,
      score,
      reason: item.reason,
      scoreBreakdown,
      similarityScore: item.similarityScore ?? 0,
      authorId: item.content.authorId,
      hashtags: item.content.hashtags ?? [],
      createdAt: item.content.createdAt,
    });
  }

  if (intermediate.length === 0) {
    return [];
  }

  const byVelocityAsc = [...intermediate]
    .map((x, idx) => ({ idx, v: x.scoreBreakdown.velocity }))
    .sort((a, b) => a.v - b.v);
  const velocityPercentiles = new Array<number>(intermediate.length).fill(0);
  const denom = Math.max(1, byVelocityAsc.length - 1);
  for (let rank = 0; rank < byVelocityAsc.length; rank += 1) {
    const entry = byVelocityAsc[rank];
    velocityPercentiles[entry.idx] =
      byVelocityAsc.length === 1
        ? intermediate[entry.idx].scoreBreakdown.velocity
        : entry.v > 0
          ? rank / denom
          : 0;
  }

  const labeled = intermediate.map((entry, idx) => {
    const createdMs = new Date(entry.createdAt).getTime();
    const ageHours = Number.isNaN(createdMs)
      ? 24
      : Math.max(0, (nowMs - createdMs) / 3_600_000);
    const reasonLabel = generateReason({
      reason: entry.reason,
      isFollowedAuthor: viewerContext.followingSet.has(entry.authorId),
      scoreBreakdown: entry.scoreBreakdown,
      similarityScore: entry.similarityScore,
      velocityPercentile: velocityPercentiles[idx],
      ageHours,
    });

    return {
      ...entry,
      reasonLabel,
    };
  });

  const rerankLimit = options.limit ?? labeled.length;
  const reranked = applyMmr
    ? mmrRerank(labeled, mmrLambda, rerankLimit)
    : [...labeled].sort((a, b) => b.score - a.score).slice(0, rerankLimit);

  return reranked.map((item) => ({
    contentType: item.contentType,
    content: item.content,
    score: item.score,
    reason: item.reason,
    scoreBreakdown: item.scoreBreakdown,
    reasonLabel: item.reasonLabel,
  }));
}
