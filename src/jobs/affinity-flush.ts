import type { Db } from 'mongodb';
import type { Redis } from 'ioredis';
import { env } from '../config/env.js';
import { getDb, getUserContentAffinityCollection } from '../plugins/mongo.js';
import { getRedisClient } from '../plugins/redis.js';
import {
  affinityEmbeddingsKey,
  affinityStreamKey,
  affinityWindowKey,
} from '../modules/affinity/streaming.js';

export interface AffinityFlushResult {
  usersFlushed: number;
}

const DEFAULT_FLUSH_INTERVAL_MS = 5 * 60 * 1000; // 5 minutes
let flushTimer: NodeJS.Timeout | null = null;

interface StreamedEmbeddingEntry {
  weight: number;
  dim: number;
  embedding: number[];
}

async function scanKeys(redis: Redis, pattern: string): Promise<string[]> {
  const keys: string[] = [];
  let cursor = '0';
  do {
    const [nextCursor, batch] = await redis.scan(cursor, 'MATCH', pattern, 'COUNT', 200);
    cursor = nextCursor;
    keys.push(...batch);
  } while (cursor !== '0');
  return keys;
}

/**
 * Reads Redis streaming affinity buffers (`aff:stream:{userId}` + `aff:embeddings:{userId}`)
 * for active users and flushes updated `user_content_affinity` profiles to MongoDB.
 */
export async function runAffinityFlushJob(
  options: { db?: Db; redis?: Redis | null; targetUserIds?: string[] } = {}
): Promise<AffinityFlushResult> {
  const db = options.db ?? getDb();
  let redis: Redis | null = options.redis ?? null;
  if (redis === undefined || (!options.redis && options.redis !== null)) {
    try {
      redis = getRedisClient();
    } catch {
      redis = null;
    }
  }
  if (!redis) {
    return { usersFlushed: 0 };
  }

  let userIds = options.targetUserIds;
  if (!userIds) {
    const windowKeys = await scanKeys(redis, affinityWindowKey('*'));
    userIds = windowKeys
      .map((k) => k.slice('affinity:window:'.length))
      .filter(Boolean);
  }

  const affinityCol = getUserContentAffinityCollection(db);
  let usersFlushed = 0;

  for (const userId of userIds) {
    const hasWindow = await redis.exists(affinityWindowKey(userId));
    if (!hasWindow) continue;

    const [hash, rawEmbList] = await Promise.all([
      redis.hgetall(affinityStreamKey(userId)),
      redis.lrange(affinityEmbeddingsKey(userId), 0, 199),
    ]);

    if (Object.keys(hash).length === 0 && rawEmbList.length === 0) {
      continue;
    }

    const topContentTypes = {
      post: Math.max(0, Number(hash['affinity:type:post'] ?? 0) || 0),
      reel: Math.max(0, Number(hash['affinity:type:reel'] ?? 0) || 0),
    };

    const hashtagEntries: Array<{ tag: string; weight: number }> = [];
    const authorEntries: Array<{ authorId: string; weight: number }> = [];

    for (const [field, rawVal] of Object.entries(hash)) {
      const weight = Number(rawVal);
      if (!Number.isFinite(weight) || weight <= 0) continue;

      if (field.startsWith('affinity:hashtag:')) {
        const tag = field.slice('affinity:hashtag:'.length).toLowerCase();
        if (tag) hashtagEntries.push({ tag, weight });
      } else if (field.startsWith('affinity:author:')) {
        const authorId = field.slice('affinity:author:'.length);
        if (authorId) authorEntries.push({ authorId, weight });
      }
    }

    const topHashtags = hashtagEntries.sort((a, b) => b.weight - a.weight).slice(0, 20);
    const topAuthors = authorEntries.sort((a, b) => b.weight - a.weight).slice(0, 20);

    let targetDim = 0;
    let sumWeights = 0;
    let accum: number[] = [];

    for (const rawEntry of rawEmbList) {
      try {
        const entry = JSON.parse(rawEntry) as Partial<StreamedEmbeddingEntry>;
        const w = Number(entry.weight ?? 0);
        const dim = Number(entry.dim ?? 0);
        const emb = entry.embedding;
        if (!Number.isFinite(w) || w <= 0 || dim <= 0 || !Array.isArray(emb) || emb.length !== dim) {
          continue;
        }
        if (targetDim === 0) {
          targetDim = dim;
          accum = new Array(targetDim).fill(0);
        }
        if (dim === targetDim) {
          for (let i = 0; i < targetDim; i += 1) {
            accum[i] += w * emb[i];
          }
          sumWeights += w;
        }
      } catch {
        // ignore malformed entry
      }
    }

    const avgEmbedding =
      targetDim > 0 && sumWeights > 0 ? accum.map((val) => val / sumWeights) : [];
    const finalDim = avgEmbedding.length;

    await affinityCol.updateOne(
      { userId },
      {
        $set: {
          topContentTypes,
          topHashtags,
          topAuthors,
          embedding: avgEmbedding,
          embeddingDim: finalDim,
          updatedAt: new Date(),
        },
      },
      { upsert: true }
    );
    usersFlushed += 1;
  }

  return { usersFlushed };
}

export function startAffinityFlushScheduler(intervalMs: number = DEFAULT_FLUSH_INTERVAL_MS): void {
  if (flushTimer) return;
  if (env.NODE_ENV === 'test') return;

  flushTimer = setInterval(() => {
    void runAffinityFlushJob().catch((err) => {
      console.error('[Job/AffinityFlush] Scheduled run failed:', err);
    });
  }, intervalMs);
  flushTimer.unref();
}

export function stopAffinityFlushScheduler(): void {
  if (flushTimer) {
    clearInterval(flushTimer);
    flushTimer = null;
  }
}
