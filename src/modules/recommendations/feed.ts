import type { RecContentType } from '../../plugins/mongo.js';
import type { CorePostItem, CoreReelItem } from './core-client.js';
import {
  computeRankingScore,
  DEFAULT_EXPLORATION_EPSILON,
  type ScoreBreakdown,
  type ViewerContext,
} from '../ranking/score.js';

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
  randomFn?: () => number;
  nowMs?: number;
}

const REASON_PRIORITY: Record<FeedReason, number> = {
  following: 4,
  similar_interest: 3,
  trending: 2,
  discovery: 1,
};

/**
 * Deduplicates candidates (preserving highest-priority pool reason), applies Ranking v2
 * multi-signal scoring + epsilon-greedy exploration, and sorts descending by score.
 */
export function blend(
  candidates: FeedCandidateInput[],
  viewerContext: ViewerContext,
  options: BlendFeedOptions = {}
): BlendedFeedItem[] {
  const epsilon = options.epsilon ?? DEFAULT_EXPLORATION_EPSILON;
  const randomFn = options.randomFn ?? Math.random;
  const nowMs = options.nowMs ?? Date.now();

  const deduped = new Map<string, FeedCandidateInput>();
  for (const candidate of candidates) {
    const id =
      candidate.content.id ||
      (candidate.contentType === 'post'
        ? (candidate.content as CorePostItem).postId
        : (candidate.content as CoreReelItem).reelId);
    if (!id) continue;

    if (viewerContext.negativeSignaledAuthors?.has(candidate.content.authorId)) {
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

  const scoredItems: BlendedFeedItem[] = [];
  for (const item of deduped.values()) {
    const explore = epsilon > 0 && randomFn() < epsilon ? 1.0 : 0;
    const { score, scoreBreakdown } = computeRankingScore(
      item.content,
      viewerContext,
      explore,
      nowMs
    );
    scoredItems.push({
      contentType: item.contentType,
      content: item.content,
      score,
      reason: item.reason,
      scoreBreakdown,
      reasonLabel: null,
    });
  }

  scoredItems.sort((a, b) => b.score - a.score);
  return scoredItems;
}
