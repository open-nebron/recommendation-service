import type { RecContentType } from '../../plugins/mongo.js';

export const DEFAULT_MMR_LAMBDA = 0.65;
export const MMR_LAMBDA_REDIS_KEY = 'rec:mmr:lambda';

export interface MmrCandidate {
  score: number;
  contentType: RecContentType;
  authorId: string;
  hashtags: string[];
  createdAt: string;
}

interface PreparedCandidate<T extends MmrCandidate> {
  item: T;
  normScore: number;
  tagSet: Set<string>;
  createdMs: number;
}

const ONE_HOUR_MS = 3_600_000;

function contentSimilarity<T extends MmrCandidate>(
  a: PreparedCandidate<T>,
  b: PreparedCandidate<T>
): number {
  if (a.item.authorId && b.item.authorId && a.item.authorId === b.item.authorId) {
    return 1.0;
  }

  if (a.tagSet.size > 0 && b.tagSet.size > 0) {
    for (const tag of a.tagSet) {
      if (b.tagSet.has(tag)) {
        return 0.5;
      }
    }
  }

  if (
    a.item.contentType === b.item.contentType &&
    !Number.isNaN(a.createdMs) &&
    !Number.isNaN(b.createdMs) &&
    Math.abs(a.createdMs - b.createdMs) <= ONE_HOUR_MS
  ) {
    return 0.3;
  }

  return 0;
}

/**
 * Maximal Marginal Relevance (MMR) reranker that balances relevance score
 * against redundancy with already-selected items.
 */
export function mmrRerank<T extends MmrCandidate>(
  candidates: T[],
  lambda: number = DEFAULT_MMR_LAMBDA,
  limit: number = candidates.length,
  options: { normalizeScores?: boolean } = {}
): T[] {
  if (candidates.length <= 1 || limit <= 0) {
    return candidates.slice(0, Math.max(0, limit));
  }

  const clampedLambda = Math.max(0, Math.min(1, lambda));
  const targetCount = Math.min(limit, candidates.length);
  const normalizeScores = options.normalizeScores !== false;

  let minScore = Infinity;
  let maxScore = -Infinity;
  for (const c of candidates) {
    if (c.score < minScore) minScore = c.score;
    if (c.score > maxScore) maxScore = c.score;
  }
  const scoreRange = maxScore - minScore;

  const remaining: PreparedCandidate<T>[] = [...candidates]
    .sort((a, b) => b.score - a.score)
    .map((item) => ({
      item,
      normScore: normalizeScores
        ? scoreRange <= 1e-12
          ? 1.0
          : (item.score - minScore) / scoreRange
        : Math.max(0, Math.min(1, item.score)),
      tagSet: new Set((item.hashtags ?? []).map((h) => h.toLowerCase())),
      createdMs: new Date(item.createdAt).getTime(),
    }));

  const selected: PreparedCandidate<T>[] = [];

  // Pick top-1 by pure relevance
  const first = remaining.shift()!;
  selected.push(first);

  // Track max similarity of each candidate to any already-selected item incrementally: O(N * limit)
  const pool = remaining;
  const maxSim = new Float64Array(pool.length);
  for (let i = 0; i < pool.length; i += 1) {
    maxSim[i] = contentSimilarity(pool[i], first);
  }
  const used = new Uint8Array(pool.length);

  while (selected.length < targetCount) {
    let bestIdx = -1;
    let bestMmr = -Infinity;

    for (let i = 0; i < pool.length; i += 1) {
      if (used[i]) continue;
      const mmrValue = clampedLambda * pool[i].normScore - (1 - clampedLambda) * maxSim[i];
      if (mmrValue > bestMmr) {
        bestMmr = mmrValue;
        bestIdx = i;
      }
    }

    if (bestIdx === -1) break;
    used[bestIdx] = 1;
    const picked = pool[bestIdx];
    selected.push(picked);

    for (let i = 0; i < pool.length; i += 1) {
      if (used[i] || maxSim[i] >= 1.0) continue;
      const sim = contentSimilarity(pool[i], picked);
      if (sim > maxSim[i]) {
        maxSim[i] = sim;
      }
    }
  }

  return selected.map((s) => s.item);
}
