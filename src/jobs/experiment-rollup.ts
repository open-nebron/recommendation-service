import type { Db } from 'mongodb';
import type { Redis } from 'ioredis';
import { env } from '../config/env.js';
import {
  getDb,
  getExperimentExposuresCollection,
  getExperimentMetricsCollection,
  getUserInteractionsCollection,
  type InteractionType,
} from '../plugins/mongo.js';
import { getRedisClient } from '../plugins/redis.js';
import { REC_EXPOSURES_STREAM, type ExposureLogPayload } from '../modules/analytics/exposure.js';

export const EXPOSURES_ROLLUP_CURSOR_KEY = 'rec:exposures:rollup:cursor';
const DEFAULT_ROLLUP_INTERVAL_MS = 60 * 60 * 1000; // Hourly
let rollupTimer: NodeJS.Timeout | null = null;

export interface ExperimentRollupResult {
  streamEntriesRead: number;
  exposuresInserted: number;
  metricBucketsUpdated: number;
}

function parseVariantIdentifier(rawVariant: string): { experimentKey: string; variantKey: string } {
  const idx = rawVariant.indexOf(':');
  if (idx > 0 && idx < rawVariant.length - 1) {
    return {
      experimentKey: rawVariant.slice(0, idx),
      variantKey: rawVariant.slice(idx + 1),
    };
  }
  return {
    experimentKey: 'default',
    variantKey: rawVariant || 'v2',
  };
}

function mapInteractionKey(t: InteractionType): 'like' | 'comment' | 'share' | 'save' | 'viewLong' {
  if (t === 'view_long') return 'viewLong';
  return t;
}

/**
 * Consumes new entries from Redis stream `rec:exposures`, persists to `experiment_exposures`,
 * joins with `user_interactions`, and upserts daily aggregates in `experiment_metrics`.
 */
export async function runExperimentRollupJob(
  options: {
    db?: Db;
    redis?: Redis | null;
    lookbackDays?: number;
    streamKey?: string;
    cursorKey?: string;
  } = {}
): Promise<ExperimentRollupResult> {
  const db = options.db ?? getDb();
  const streamKey = options.streamKey ?? REC_EXPOSURES_STREAM;
  const cursorKey = options.cursorKey ?? EXPOSURES_ROLLUP_CURSOR_KEY;
  let redis: Redis | null = options.redis ?? null;
  if (redis === undefined) {
    try {
      redis = getRedisClient();
    } catch {
      redis = null;
    }
  }

  const exposuresCol = getExperimentExposuresCollection(db);
  const metricsCol = getExperimentMetricsCollection(db);
  const interactionsCol = getUserInteractionsCollection(db);

  let streamEntriesRead = 0;
  let exposuresInserted = 0;

  if (redis) {
    const lastId = (await redis.get(cursorKey)) ?? '';
    const startRange = lastId ? `(${lastId}` : '-';
    const rawEntries = await redis.xrange(streamKey, startRange, '+', 'COUNT', 1000).catch(() => []);

    const docsToInsert: Array<{
      experimentKey: string;
      variantKey: string;
      userId: string;
      contentType: 'post' | 'reel';
      contentId: string;
      at: Date;
    }> = [];

    let newestId = lastId;
    for (const [entryId, rawFields] of rawEntries) {
      newestId = entryId;
      streamEntriesRead += 1;

      const fieldMap: Record<string, string> = {};
      for (let i = 0; i < rawFields.length; i += 2) {
        fieldMap[rawFields[i]] = rawFields[i + 1];
      }

      if (!fieldMap.payload) continue;
      try {
        const parsed = JSON.parse(fieldMap.payload) as ExposureLogPayload & {
          experimentKey?: string;
          variantKey?: string;
        };
        const resolved = parsed.experimentKey && parsed.variantKey
          ? { experimentKey: parsed.experimentKey, variantKey: parsed.variantKey }
          : parseVariantIdentifier(parsed.variant || fieldMap.variant || 'v2');
        const atDate = parsed.at ? new Date(parsed.at) : new Date();

        for (const item of parsed.items ?? []) {
          if (!parsed.userId || !item.contentId || !item.contentType) continue;
          docsToInsert.push({
            experimentKey: resolved.experimentKey,
            variantKey: resolved.variantKey,
            userId: parsed.userId,
            contentType: item.contentType,
            contentId: item.contentId,
            at: Number.isNaN(atDate.getTime()) ? new Date() : atDate,
          });
        }
      } catch {
        // Ignore malformed payload entry
      }
    }

    if (docsToInsert.length > 0) {
      const insertRes = await exposuresCol.insertMany(docsToInsert);
      exposuresInserted = insertRes.insertedCount;
    }

    if (newestId && newestId !== lastId) {
      await redis.set(cursorKey, newestId);
    }
  }

  // Recompute daily experiment_metrics across recent window from experiment_exposures + user_interactions
  const lookbackDays = options.lookbackDays ?? 30;
  const sinceDate = new Date(Date.now() - lookbackDays * 86_400_000);

  const recentExposures = await exposuresCol
    .find({ at: { $gte: sinceDate } })
    .toArray();

  if (recentExposures.length === 0) {
    return { streamEntriesRead, exposuresInserted, metricBucketsUpdated: 0 };
  }

  const userIds = Array.from(new Set(recentExposures.map((e) => e.userId)));
  const contentIds = Array.from(new Set(recentExposures.map((e) => e.contentId)));

  const interactions = await interactionsCol
    .find({
      userId: { $in: userIds },
      contentId: { $in: contentIds },
      at: { $gte: sinceDate },
    })
    .toArray();

  // Map `userId:contentType:contentId` -> array of interactions
  const interactionMap = new Map<string, Array<{ interactionType: InteractionType; at: Date }>>();
  for (const ix of interactions) {
    const key = `${ix.userId}:${ix.contentType}:${ix.contentId}`;
    const arr = interactionMap.get(key) ?? [];
    arr.push({ interactionType: ix.interactionType, at: ix.at instanceof Date ? ix.at : new Date(ix.at) });
    interactionMap.set(key, arr);
  }

  interface BucketAgg {
    experimentKey: string;
    variantKey: string;
    date: string;
    exposures: number;
    engagements: { like: number; comment: number; share: number; save: number; viewLong: number };
    engagedUsers: Set<string>;
  }

  const buckets = new Map<string, BucketAgg>();
  const countedJoinKeys = new Set<string>();

  for (const exp of recentExposures) {
    const atDate = exp.at instanceof Date ? exp.at : new Date(exp.at);
    const dateStr = atDate.toISOString().slice(0, 10);
    const bKey = `${exp.experimentKey}|${exp.variantKey}|${dateStr}`;

    let bucket = buckets.get(bKey);
    if (!bucket) {
      bucket = {
        experimentKey: exp.experimentKey,
        variantKey: exp.variantKey,
        date: dateStr,
        exposures: 0,
        engagements: { like: 0, comment: 0, share: 0, save: 0, viewLong: 0 },
        engagedUsers: new Set<string>(),
      };
      buckets.set(bKey, bucket);
    }

    bucket.exposures += 1;

    const ixList = interactionMap.get(`${exp.userId}:${exp.contentType}:${exp.contentId}`);
    if (ixList) {
      for (const ix of ixList) {
        if (ix.at.getTime() >= atDate.getTime()) {
          const dedupeJoin = `${bKey}|${exp.userId}|${exp.contentType}|${exp.contentId}|${ix.interactionType}`;
          if (!countedJoinKeys.has(dedupeJoin)) {
            countedJoinKeys.add(dedupeJoin);
            bucket.engagements[mapInteractionKey(ix.interactionType)] += 1;
            bucket.engagedUsers.add(exp.userId);
          }
        }
      }
    }
  }

  let metricBucketsUpdated = 0;
  for (const bucket of buckets.values()) {
    const totalEngagements =
      bucket.engagements.like +
      bucket.engagements.comment +
      bucket.engagements.share +
      bucket.engagements.save +
      bucket.engagements.viewLong;
    const ctr = bucket.exposures > 0 ? Number((totalEngagements / bucket.exposures).toFixed(6)) : 0;

    await metricsCol.updateOne(
      {
        experimentKey: bucket.experimentKey,
        variantKey: bucket.variantKey,
        date: bucket.date,
      },
      {
        $set: {
          exposures: bucket.exposures,
          engagements: bucket.engagements,
          uniqueEngaged: bucket.engagedUsers.size,
          ctr,
        },
      },
      { upsert: true }
    );
    metricBucketsUpdated += 1;
  }

  return {
    streamEntriesRead,
    exposuresInserted,
    metricBucketsUpdated,
  };
}

export function startExperimentRollupScheduler(
  intervalMs: number = DEFAULT_ROLLUP_INTERVAL_MS
): void {
  if (rollupTimer) return;
  if (env.NODE_ENV === 'test') return;

  rollupTimer = setInterval(() => {
    void runExperimentRollupJob().catch((err) => {
      console.error('[Job/ExperimentRollup] Scheduled run failed:', err);
    });
  }, intervalMs);
  rollupTimer.unref();
}

export function stopExperimentRollupScheduler(): void {
  if (rollupTimer) {
    clearInterval(rollupTimer);
    rollupTimer = null;
  }
}
