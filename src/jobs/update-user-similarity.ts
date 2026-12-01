import type { Db } from 'mongodb';
import { env } from '../config/env.js';
import {
  getDb,
  getUserContentAffinityCollection,
  getUserSimilarityCollection,
} from '../plugins/mongo.js';
import { cosineSimilarity } from '../utils/math.js';

export interface UpdateUserSimilarityResult {
  usersUpdated: number;
}

const DEFAULT_INTERVAL_MS = 12 * 60 * 60 * 1000;
let timer: NodeJS.Timeout | null = null;

function sampleOthers<T>(items: T[], limit: number): T[] {
  if (items.length <= limit) return items;
  const copy = [...items];
  for (let i = copy.length - 1; i > 0; i -= 1) {
    const j = Math.floor(Math.random() * (i + 1));
    [copy[i], copy[j]] = [copy[j], copy[i]];
  }
  return copy.slice(0, limit);
}

export async function runUpdateUserSimilarityJob(
  options: { db?: Db; sampleSize?: number; topN?: number } = {}
): Promise<UpdateUserSimilarityResult> {
  const db = options.db ?? getDb();
  const sampleSize = options.sampleSize ?? 500;
  const topN = options.topN ?? 50;

  const affinityDocs = await getUserContentAffinityCollection(db)
    .find({ embeddingDim: { $gt: 0 } })
    .toArray();

  let usersUpdated = 0;
  const similarityCol = getUserSimilarityCollection(db);

  for (const user of affinityDocs) {
    if (!user.embedding || user.embedding.length === 0) continue;

    const candidates = affinityDocs.filter(
      (other) =>
        other.userId !== user.userId &&
        other.embeddingDim === user.embeddingDim &&
        other.embedding.length === user.embedding.length
    );

    const sampled = sampleOthers(candidates, sampleSize);

    const neighbors = sampled
      .map((other) => ({
        userId: other.userId,
        similarity: cosineSimilarity(user.embedding, other.embedding),
      }))
      .sort((a, b) => b.similarity - a.similarity || a.userId.localeCompare(b.userId))
      .slice(0, topN);

    await similarityCol.updateOne(
      { userId: user.userId },
      {
        $set: {
          neighbors,
          updatedAt: new Date(),
        },
      },
      { upsert: true }
    );
    usersUpdated += 1;
  }

  console.log(`[Job/UpdateUserSimilarity] recomputed similarity for ${usersUpdated} users`);
  return { usersUpdated };
}

export function startUpdateUserSimilarityScheduler(intervalMs: number = DEFAULT_INTERVAL_MS): void {
  if (timer) return;
  if (env.NODE_ENV === 'test') return;

  timer = setInterval(() => {
    void runUpdateUserSimilarityJob().catch((err) => {
      console.error('[Job/UpdateUserSimilarity] Scheduled run failed:', err);
    });
  }, intervalMs);
  timer.unref();
}

export function stopUpdateUserSimilarityScheduler(): void {
  if (timer) {
    clearInterval(timer);
    timer = null;
  }
}
