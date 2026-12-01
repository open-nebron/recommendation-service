import type { Db } from 'mongodb';
import { env } from '../config/env.js';
import {
  getContentEmbeddingsCollection,
  getContentMetadataCollection,
  getDb,
  getUserContentAffinityCollection,
  getUserInteractionsCollection,
} from '../plugins/mongo.js';

export interface UpdateUserAffinityResult {
  usersUpdated: number;
}

const DEFAULT_INTERVAL_MS = 6 * 60 * 60 * 1000;
let timer: NodeJS.Timeout | null = null;

export async function runUpdateUserAffinityJob(
  options: { db?: Db; lookbackDays?: number } = {}
): Promise<UpdateUserAffinityResult> {
  const db = options.db ?? getDb();
  const lookbackDays = options.lookbackDays ?? 30;
  const since = new Date(Date.now() - lookbackDays * 24 * 60 * 60 * 1000);

  const interactionsCol = getUserInteractionsCollection(db);
  const embeddingsCol = getContentEmbeddingsCollection(db);
  const metadataCol = getContentMetadataCollection(db);
  const affinityCol = getUserContentAffinityCollection(db);

  const activeUserIds = await interactionsCol.distinct('userId', { at: { $gte: since } });
  let usersUpdated = 0;

  for (const userId of activeUserIds) {
    const userInteractions = await interactionsCol
      .find({ userId, at: { $gte: since } })
      .sort({ at: -1 })
      .limit(500)
      .toArray();

    if (userInteractions.length === 0) continue;

    const uniqueKeys = new Map<string, { contentType: 'post' | 'reel'; contentId: string }>();
    for (const ix of userInteractions) {
      uniqueKeys.set(`${ix.contentType}:${ix.contentId}`, {
        contentType: ix.contentType,
        contentId: ix.contentId,
      });
    }
    const keyFilters = Array.from(uniqueKeys.values());

    const [embeddingDocs, metaDocs] = await Promise.all([
      embeddingsCol.find({ $or: keyFilters, embeddingDim: { $gt: 0 } }).toArray(),
      metadataCol.find({ $or: keyFilters }).toArray(),
    ]);

    const embMap = new Map<string, { embedding: number[]; dim: number }>();
    for (const doc of embeddingDocs) {
      if (doc.embedding.length > 0) {
        embMap.set(`${doc.contentType}:${doc.contentId}`, {
          embedding: doc.embedding,
          dim: doc.embeddingDim,
        });
      }
    }

    const metaMap = new Map<string, { authorId?: string; hashtags?: string[] }>();
    for (const doc of metaDocs) {
      metaMap.set(`${doc.contentType}:${doc.contentId}`, {
        authorId: doc.authorId,
        hashtags: doc.hashtags,
      });
    }

    const topContentTypes = { post: 0, reel: 0 };
    const hashtagWeights = new Map<string, number>();
    const authorWeights = new Map<string, number>();

    let targetDim = 0;
    let sumWeights = 0;
    let accum: number[] = [];

    for (const ix of userInteractions) {
      const key = `${ix.contentType}:${ix.contentId}`;
      const w = ix.weight;

      if (ix.contentType === 'post') {
        topContentTypes.post += w;
      } else {
        topContentTypes.reel += w;
      }

      const meta = metaMap.get(key);
      if (meta) {
        if (meta.authorId) {
          authorWeights.set(meta.authorId, (authorWeights.get(meta.authorId) ?? 0) + w);
        }
        for (const tag of meta.hashtags ?? []) {
          const normTag = tag.toLowerCase();
          hashtagWeights.set(normTag, (hashtagWeights.get(normTag) ?? 0) + w);
        }
      }

      const emb = embMap.get(key);
      if (emb && emb.dim > 0 && emb.embedding.length === emb.dim) {
        if (targetDim === 0) {
          targetDim = emb.dim;
          accum = new Array(targetDim).fill(0);
        }
        if (emb.dim === targetDim) {
          for (let i = 0; i < targetDim; i += 1) {
            accum[i] += w * emb.embedding[i];
          }
          sumWeights += w;
        }
      }
    }

    const avgEmbedding =
      targetDim > 0 && sumWeights > 0 ? accum.map((val) => val / sumWeights) : [];
    const finalDim = avgEmbedding.length;

    const topHashtags = Array.from(hashtagWeights.entries())
      .map(([tag, weight]) => ({ tag, weight }))
      .sort((a, b) => b.weight - a.weight)
      .slice(0, 20);

    const topAuthors = Array.from(authorWeights.entries())
      .map(([authorId, weight]) => ({ authorId, weight }))
      .sort((a, b) => b.weight - a.weight)
      .slice(0, 20);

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
    usersUpdated += 1;
  }

  console.log(`[Job/UpdateUserAffinity] recomputed affinity for ${usersUpdated} users`);
  return { usersUpdated };
}

export function startUpdateUserAffinityScheduler(intervalMs: number = DEFAULT_INTERVAL_MS): void {
  if (timer) return;
  if (env.NODE_ENV === 'test') return;

  timer = setInterval(() => {
    void runUpdateUserAffinityJob().catch((err) => {
      console.error('[Job/UpdateUserAffinity] Scheduled run failed:', err);
    });
  }, intervalMs);
  timer.unref();
}

export function stopUpdateUserAffinityScheduler(): void {
  if (timer) {
    clearInterval(timer);
    timer = null;
  }
}
