import type { Db } from 'mongodb';
import { env } from '../config/env.js';
import {
  getContentEmbeddingsCollection,
  getContentMetadataCollection,
  getDb,
  type ContentMetadataDocument,
} from '../plugins/mongo.js';
import {
  batchComputeEmbeddings,
  constructSourceText,
  type ComputeEmbeddingOptions,
} from '../modules/embeddings/index.js';

export interface ComputeEmbeddingsResult {
  computed: number;
  skipped: number;
}

const DEFAULT_INTERVAL_MS = 15 * 60 * 1000;
let timer: NodeJS.Timeout | null = null;

export async function runComputeEmbeddingsJob(
  options: {
    db?: Db;
    lookbackHours?: number;
    batchSize?: number;
    embeddingOptions?: ComputeEmbeddingOptions;
  } = {}
): Promise<ComputeEmbeddingsResult> {
  const db = options.db ?? getDb();
  const lookbackHours = options.lookbackHours ?? 1;
  const batchSize = options.batchSize ?? 20;
  const since = new Date(Date.now() - lookbackHours * 60 * 60 * 1000);

  const recentItems = await getContentMetadataCollection(db)
    .find({ createdAt: { $gte: since } })
    .sort({ createdAt: -1 })
    .limit(1000)
    .toArray();

  if (recentItems.length === 0) {
    console.log('[Job/ComputeEmbeddings] computed 0 embeddings, skipped 0 empty-text');
    return { computed: 0, skipped: 0 };
  }

  const existing = await getContentEmbeddingsCollection(db)
    .find(
      {
        embeddingDim: { $gt: 0 },
        $or: recentItems.map((item) => ({
          contentType: item.contentType,
          contentId: item.contentId,
        })),
      },
      { projection: { contentType: 1, contentId: 1 } }
    )
    .toArray();

  const existingSet = new Set(existing.map((e) => `${e.contentType}:${e.contentId}`));
  const pendingItems: ContentMetadataDocument[] = recentItems.filter(
    (item) => !existingSet.has(`${item.contentType}:${item.contentId}`)
  );

  let computed = 0;
  let skipped = 0;

  for (let offset = 0; offset < pendingItems.length; offset += batchSize) {
    const batch = pendingItems.slice(offset, offset + batchSize);
    const texts = batch.map((item) =>
      constructSourceText({
        contentType: item.contentType,
        title: item.title,
        caption: item.caption,
        body: item.body,
        transcript: item.transcript,
        mediaTags: item.mediaTags,
        hashtags: item.hashtags,
      })
    );

    const results = await batchComputeEmbeddings(texts, {
      ...options.embeddingOptions,
      db,
    });

    const now = new Date();
    for (let i = 0; i < batch.length; i += 1) {
      const item = batch[i];
      const emb = results[i];

      if (!emb || emb.dim === 0 || emb.embedding.length === 0) {
        await getContentEmbeddingsCollection(db).updateOne(
          { contentType: item.contentType, contentId: item.contentId },
          {
            $set: {
              embedding: [],
              embeddingDim: 0,
              embeddingProvider: 'none',
              hash: '',
              updatedAt: now,
            },
          },
          { upsert: true }
        );
        skipped += 1;
      } else {
        await getContentEmbeddingsCollection(db).updateOne(
          { contentType: item.contentType, contentId: item.contentId },
          {
            $set: {
              embedding: emb.embedding,
              embeddingDim: emb.dim,
              embeddingProvider: emb.provider,
              hash: emb.hash,
              updatedAt: now,
            },
          },
          { upsert: true }
        );
        computed += 1;
      }
    }
  }

  console.log(`[Job/ComputeEmbeddings] computed ${computed} embeddings, skipped ${skipped} empty-text`);
  return { computed, skipped };
}

export function startComputeEmbeddingsScheduler(intervalMs: number = DEFAULT_INTERVAL_MS): void {
  if (timer) return;
  if (env.NODE_ENV === 'test') return;

  timer = setInterval(() => {
    void runComputeEmbeddingsJob().catch((err) => {
      console.error('[Job/ComputeEmbeddings] Scheduled run failed:', err);
    });
  }, intervalMs);
  timer.unref();
}

export function stopComputeEmbeddingsScheduler(): void {
  if (timer) {
    clearInterval(timer);
    timer = null;
  }
}
