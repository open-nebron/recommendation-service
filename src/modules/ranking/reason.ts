import type { FeedReason } from '../recommendations/feed.js';
import type { ScoreBreakdown } from './score.js';

export interface ReasonContext {
  reason: FeedReason;
  isFollowedAuthor: boolean;
  scoreBreakdown: ScoreBreakdown;
  similarityScore?: number;
  velocityPercentile?: number;
  ageHours: number;
}

/**
 * Generates a human-readable "Why am I seeing this" label based on dominant ranking signals.
 */
export function generateReason(ctx: ReasonContext): string {
  if (ctx.isFollowedAuthor || ctx.reason === 'following') {
    return 'From someone you follow';
  }

  const velocityPct = ctx.velocityPercentile ?? ctx.scoreBreakdown.velocity;
  if (velocityPct > 0.9) {
    return 'Trending now';
  }

  if ((ctx.similarityScore ?? 0) > 0.7 || ctx.reason === 'similar_interest') {
    return 'Because you liked similar content';
  }

  if (!ctx.isFollowedAuthor && ctx.scoreBreakdown.affinity >= 0.45) {
    return 'From creators you engage with';
  }

  if (ctx.ageHours < 2) {
    return 'New from the last few hours';
  }

  if (ctx.scoreBreakdown.exploration > 0) {
    return 'New to you';
  }

  if (ctx.reason === 'trending') {
    return 'Trending now';
  }

  return 'Popular in your network';
}
