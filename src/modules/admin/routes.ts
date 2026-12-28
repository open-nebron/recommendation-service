import type { FastifyInstance, FastifyPluginAsync, FastifyReply, FastifyRequest } from 'fastify';
import { z } from 'zod';
import { env } from '../../config/env.js';
import { assertInternalToken } from '../../plugins/jwt.js';
import {
  getContentEmbeddingsCollection,
  getDb,
  getUserContentAffinityCollection,
  getUserInteractionsCollection,
  getUserSimilarityCollection,
} from '../../plugins/mongo.js';
import { deleteKeysByPattern, getRedisClient } from '../../plugins/redis.js';
import { AppError, BadRequestError } from '../../utils/errors.js';
import { batchComputeEmbeddings, constructSourceText, getEmbeddingsHealthStatus } from '../embeddings/index.js';
import { tagReelMedia } from '../embeddings/media-tagger.js';
import { defaultRecommendationService, RecommendationService } from '../recommendations/service.js';
import { runComputeEmbeddingsJob } from '../../jobs/compute-embeddings.js';
import { runUpdateUserAffinityJob } from '../../jobs/update-user-affinity.js';
import { runAffinityFlushJob } from '../../jobs/affinity-flush.js';
import { runUpdateUserSimilarityJob } from '../../jobs/update-user-similarity.js';
import { runExperimentRollupJob } from '../../jobs/experiment-rollup.js';
import {
  DEFAULT_REEL_WEIGHTS,
  REEL_STATS_COL,
  REEL_WATCH_EVENTS_COL,
  REEL_WEIGHTS_REDIS_KEY,
} from '../recommendations/reels.js';
import { getContentMetadataCollection, getNegativeSignalsCollection } from '../../plugins/mongo.js';

function createRateLimiter(keyPrefix: string, limit: number, windowSeconds: number = 60) {
  return async (request: FastifyRequest, reply: FastifyReply) => {
    try {
      const redis = getRedisClient();
      const bucket = Math.floor(Date.now() / 1000 / windowSeconds);
      const id = (request.headers['x-internal-token'] as string | undefined) || request.ip || 'admin';
      const key = `ratelimit:${keyPrefix}:${id}:${bucket}`;
      const count = await redis.incr(key);
      if (count === 1) {
        await redis.expire(key, windowSeconds * 2);
      }
      reply.header('X-RateLimit-Limit', limit);
      reply.header('X-RateLimit-Remaining', Math.max(0, limit - count));
      if (count > limit) {
        throw new AppError(429, 'rate_limit_exceeded', `Rate limit exceeded (${limit}/min)`);
      }
    } catch (err) {
      if (err instanceof AppError) throw err;
    }
  };
}

const patchConfigSchema = z.object({
  feedBlend: z
    .object({
      following: z.number().min(0).max(1),
      similarity: z.number().min(0).max(1),
      trending: z.number().min(0).max(1),
      discovery: z.number().min(0).max(1),
    })
    .optional(),
  coldStartThreshold: z.coerce.number().int().min(1).max(1000).optional(),
  cacheTtlSeconds: z.coerce.number().int().min(10).max(86400).optional(),
});

const cacheInvalidateSchema = z.object({
  scope: z.enum(['feed', 'users', 'similar', 'all']),
  userId: z.string().min(1).optional(),
});

const jobRunSchema = z.object({
  job: z.enum(['affinity', 'affinity_flush', 'similarity', 'embeddings', 'experiment_rollup']),
});

const previewQuerySchema = z.object({
  userId: z.string().min(1),
  limit: z.coerce.number().int().min(1).max(50).default(20),
});

export function createAdminRoutes(
  service: RecommendationService = defaultRecommendationService
): FastifyPluginAsync {
  const patchLimit = createRateLimiter('rec_admin_patch_config', 10, 60);
  const cacheLimit = createRateLimiter('rec_admin_cache_invalidate', 30, 60);
  const jobLimit = createRateLimiter('rec_admin_jobs_run', 5, 60);

  return async (app: FastifyInstance) => {
    app.addHook('preHandler', async (request) => {
      assertInternalToken(request);
    });

    app.get(
      '/admin/config',
      {
        schema: {
          description: 'Get current recommendation tuning parameters and batch job timestamps',
          tags: ['Admin'],
          security: [{ internalToken: [] }],
        },
      },
      async () => {
        const db = getDb();
        const [runtimeCfg, latestAffinity, latestSimilarity] = await Promise.all([
          service.getRuntimeConfig(),
          getUserContentAffinityCollection(db)
            .find({}, { projection: { updatedAt: 1 } })
            .sort({ updatedAt: -1 })
            .limit(1)
            .toArray(),
          getUserSimilarityCollection(db)
            .find({}, { projection: { updatedAt: 1 } })
            .sort({ updatedAt: -1 })
            .limit(1)
            .toArray(),
        ]);

        const embStatus = getEmbeddingsHealthStatus();

        return {
          feedBlend: runtimeCfg.feedBlend,
          coldStartThreshold: runtimeCfg.coldStartThreshold,
          cacheTtlSeconds: runtimeCfg.cacheTtlSeconds,
          embeddingsProvider: embStatus.provider,
          embeddingsModel: embStatus.model,
          lastAffinityUpdateAt: latestAffinity[0]?.updatedAt?.toISOString() ?? null,
          lastSimilarityUpdateAt: latestSimilarity[0]?.updatedAt?.toISOString() ?? null,
        };
      }
    );

    app.patch(
      '/admin/config',
      {
        preHandler: [patchLimit],
        schema: {
          description: 'Update runtime recommendation tuning overrides in Redis',
          tags: ['Admin'],
          security: [{ internalToken: [] }],
        },
      },
      async (request) => {
        const body = patchConfigSchema.parse(request.body ?? {});
        if (body.feedBlend) {
          const sum =
            body.feedBlend.following +
            body.feedBlend.similarity +
            body.feedBlend.trending +
            body.feedBlend.discovery;
          if (Math.abs(sum - 1.0) > 0.01) {
            throw new BadRequestError(
              `feedBlend weights must sum to 1.0 (received ${sum.toFixed(4)})`,
              'invalid_feed_blend'
            );
          }
        }

        const current = await service.getRuntimeConfig();
        const next = {
          feedBlend: body.feedBlend ?? current.feedBlend,
          coldStartThreshold: body.coldStartThreshold ?? current.coldStartThreshold,
          cacheTtlSeconds: body.cacheTtlSeconds ?? current.cacheTtlSeconds,
        };

        const redis = getRedisClient();
        await redis.set('config:override', JSON.stringify(next));
        await deleteKeysByPattern(redis, 'feed:*');

        return next;
      }
    );

    app.post(
      '/admin/cache/invalidate',
      {
        preHandler: [cacheLimit],
        schema: {
          description: 'Invalidate recommendation Redis caches by scope',
          tags: ['Admin'],
          security: [{ internalToken: [] }],
        },
      },
      async (request) => {
        const body = cacheInvalidateSchema.parse(request.body ?? {});
        const redis = getRedisClient();
        let deleted = 0;

        if (body.scope === 'feed' || body.scope === 'all') {
          deleted += await deleteKeysByPattern(
            redis,
            body.userId ? `feed:${body.userId}:*` : 'feed:*'
          );
        }
        if (body.scope === 'users' || body.scope === 'all') {
          deleted += await deleteKeysByPattern(
            redis,
            body.userId ? `users:${body.userId}*` : 'users:*'
          );
        }
        if (body.scope === 'similar' || body.scope === 'all') {
          deleted += await deleteKeysByPattern(
            redis,
            body.userId ? `similar:*:*:${body.userId}` : 'similar:*'
          );
        }

        return { ok: true, scope: body.scope, deletedKeys: deleted };
      }
    );

    app.post(
      '/admin/jobs/run',
      {
        preHandler: [jobLimit],
        schema: {
          description: 'Trigger a recommendation batch job asynchronously',
          tags: ['Admin'],
          security: [{ internalToken: [] }],
        },
      },
      async (request) => {
        const body = jobRunSchema.parse(request.body ?? {});
        if (body.job === 'affinity') {
          void runUpdateUserAffinityJob().catch((err) => {
            console.error('[AdminJob] affinity failed:', err);
          });
        } else if (body.job === 'affinity_flush') {
          void runAffinityFlushJob().catch((err) => {
            console.error('[AdminJob] affinity_flush failed:', err);
          });
        } else if (body.job === 'similarity') {
          void runUpdateUserSimilarityJob().catch((err) => {
            console.error('[AdminJob] similarity failed:', err);
          });
        } else if (body.job === 'experiment_rollup') {
          void runExperimentRollupJob().catch((err) => {
            console.error('[AdminJob] experiment_rollup failed:', err);
          });
        } else {
          void runComputeEmbeddingsJob().catch((err) => {
            console.error('[AdminJob] embeddings failed:', err);
          });
        }

        return { started: true, job: body.job };
      }
    );

    app.get(
      '/admin/stats',
      {
        schema: {
          description: 'Get recommendation index stats, batch age metrics, and feed cache hit rate',
          tags: ['Admin'],
          security: [{ internalToken: [] }],
        },
      },
      async () => {
        const db = getDb();
        const embCol = getContentEmbeddingsCollection(db);
        const ixCol = getUserInteractionsCollection(db);
        const affCol = getUserContentAffinityCollection(db);
        const simCol = getUserSimilarityCollection(db);

        const [
          totalEmbeddings,
          openaiCount,
          xenovaCount,
          totalInteractions,
          usersWithAffinity,
          usersWithSimilarity,
          affinityDocs,
        ] = await Promise.all([
          embCol.countDocuments({ embeddingDim: { $gt: 0 } }),
          embCol.countDocuments({ embeddingProvider: 'openai', embeddingDim: { $gt: 0 } }),
          embCol.countDocuments({ embeddingProvider: 'xenova', embeddingDim: { $gt: 0 } }),
          ixCol.countDocuments({}),
          affCol.countDocuments({}),
          simCol.countDocuments({}),
          affCol.find({}, { projection: { updatedAt: 1 } }).limit(500).toArray(),
        ]);

        const nowMs = Date.now();
        let avgAffinityComputeAgeHours = 0;
        if (affinityDocs.length > 0) {
          const totalAgeHours = affinityDocs.reduce((acc, doc) => {
            const ms = doc.updatedAt ? new Date(doc.updatedAt).getTime() : nowMs;
            return acc + Math.max(0, (nowMs - ms) / 3_600_000);
          }, 0);
          avgAffinityComputeAgeHours = Number((totalAgeHours / affinityDocs.length).toFixed(2));
        }

        let feedCacheHitRate = 0;
        try {
          const redis = getRedisClient();
          const [hitsRaw, missesRaw] = await Promise.all([
            redis.get('metrics:rec:feed:hits'),
            redis.get('metrics:rec:feed:misses'),
          ]);
          const hits = Number(hitsRaw || 0);
          const misses = Number(missesRaw || 0);
          if (hits + misses > 0) {
            feedCacheHitRate = Number((hits / (hits + misses)).toFixed(4));
          }
        } catch {
          feedCacheHitRate = 0;
        }

        return {
          totalEmbeddings,
          embeddingsByProvider: {
            openai: openaiCount,
            xenova: xenovaCount,
          },
          totalInteractions,
          usersWithAffinity,
          usersWithSimilarity,
          avgAffinityComputeAgeHours,
          feedCacheHitRate,
        };
      }
    );

    app.get(
      '/admin/recommendations/preview',
      {
        schema: {
          description: 'Debug endpoint returning raw recommendation feed response for any userId',
          tags: ['Admin'],
          security: [{ internalToken: [] }],
        },
      },
      async (request) => {
        const query = previewQuerySchema.parse(request.query ?? {});
        return service.getFeed(query.userId, query.limit);
      }
    );

    app.get(
      '/admin/reels-ml',
      {
        schema: {
          description: 'Detailed Reels ML analytics: watch-time series, completion histogram, signal weights, embedding coverage, and per-reel scores',
          tags: ['Admin'],
          security: [{ internalToken: [] }],
        },
      },
      async (request) => {
        const query = z
          .object({
            days: z.coerce.number().int().min(7).max(90).default(14),
          })
          .parse(request.query ?? {});

        const db = getDb();
        let redis: ReturnType<typeof getRedisClient> | null = null;
        try {
          redis = getRedisClient();
        } catch {
          redis = null;
        }

        const dates: string[] = [];
        const now = new Date();
        for (let i = query.days - 1; i >= 0; i -= 1) {
          const d = new Date(Date.UTC(now.getUTCFullYear(), now.getUTCMonth(), now.getUTCDate() - i));
          dates.push(d.toISOString().slice(0, 10));
        }
        const since = new Date(`${dates[0]}T00:00:00.000Z`);

        const [
          rawEvents,
          statDocs,
          metaDocs,
          embDocs,
          ixDocs,
          negReelCount,
          weightsRaw,
          totalInteractionsAll,
          usersWithAffinity,
          usersWithSimilarity,
        ] = await Promise.all([
          db
            .collection(REEL_WATCH_EVENTS_COL)
            .find({ at: { $gte: since } })
            .sort({ at: -1 })
            .limit(5000)
            .toArray()
            .catch(() => []),
          db.collection(REEL_STATS_COL).find({}).toArray().catch(() => []),
          getContentMetadataCollection(db).find({ contentType: 'reel' }).toArray().catch(() => []),
          getContentEmbeddingsCollection(db).find({ contentType: 'reel' }).toArray().catch(() => []),
          getUserInteractionsCollection(db)
            .aggregate([
              { $match: { contentType: 'reel' } },
              { $group: { _id: '$interactionType', count: { $sum: 1 } } },
            ])
            .toArray()
            .catch(() => []),
          getNegativeSignalsCollection(db)
            .countDocuments({ targetType: 'content' })
            .catch(() => 0),
          redis ? redis.get(REEL_WEIGHTS_REDIS_KEY).catch(() => null) : Promise.resolve(null),
          getUserInteractionsCollection(db).countDocuments({}).catch(() => 0),
          getUserContentAffinityCollection(db).countDocuments({}).catch(() => 0),
          getUserSimilarityCollection(db).countDocuments({}).catch(() => 0),
        ]);

        // Load active model weights
        let activeWeights: Record<string, number> = { ...DEFAULT_REEL_WEIGHTS };
        let modelVersion = 'heuristic-v1';
        let modelMeta: { accuracyPct?: number; samples?: number } = {};
        if (weightsRaw) {
          try {
            const parsed = JSON.parse(weightsRaw) as Record<string, unknown>;
            modelVersion = typeof parsed.version === 'string' ? parsed.version : 'learned-v1';
            if (typeof parsed.accuracyPct === 'number') modelMeta.accuracyPct = parsed.accuracyPct;
            if (typeof parsed.samples === 'number') modelMeta.samples = parsed.samples;
            activeWeights = {
              completion: Number(parsed.completion ?? DEFAULT_REEL_WEIGHTS.completion),
              rewatch: Number(parsed.rewatch ?? DEFAULT_REEL_WEIGHTS.rewatch),
              skipPenalty: Number(parsed.skipPenalty ?? DEFAULT_REEL_WEIGHTS.skipPenalty),
              velocity: Number(parsed.velocity ?? DEFAULT_REEL_WEIGHTS.velocity),
              affinity: Number(parsed.affinity ?? DEFAULT_REEL_WEIGHTS.affinity),
              similarity: Number(parsed.similarity ?? DEFAULT_REEL_WEIGHTS.similarity),
              recency: Number(parsed.recency ?? DEFAULT_REEL_WEIGHTS.recency),
              exploration: Number(parsed.exploration ?? DEFAULT_REEL_WEIGHTS.exploration),
            };
          } catch {
            // keep defaults
          }
        }

        // Daily time-series
        const dayMap = new Map<
          string,
          {
            date: string;
            label: string;
            impressions: number;
            completions: number;
            rewatches: number;
            fastSkips: number;
            watchSecSum: number;
            completionSum: number;
          }
        >();
        for (const d of dates) {
          dayMap.set(d, {
            date: d,
            label: d.slice(5),
            impressions: 0,
            completions: 0,
            rewatches: 0,
            fastSkips: 0,
            watchSecSum: 0,
            completionSum: 0,
          });
        }

        // Completion rate histogram (5 buckets)
        const histogram = [
          { bucket: '0–20%', count: 0 },
          { bucket: '20–40%', count: 0 },
          { bucket: '40–60%', count: 0 },
          { bucket: '60–80%', count: 0 },
          { bucket: '80–100%+', count: 0 },
        ];

        let totalWatchSec = 0;
        let totalCompletionSum = 0;
        let totalCompletions = 0;
        let totalRewatches = 0;
        let totalFastSkips = 0;
        let totalNotInterested = 0;

        for (const ev of rawEvents) {
          const dt = ev.at instanceof Date ? ev.at : new Date(ev.at);
          const key = Number.isNaN(dt.getTime()) ? dates[dates.length - 1] : dt.toISOString().slice(0, 10);
          const b = dayMap.get(key);
          const cr = Math.max(0, Math.min(1, Number(ev.completionRate ?? 0)));
          const ws = Math.max(0, Number(ev.watchTimeSec ?? 0));

          if (b) {
            b.impressions += 1;
            b.completions += ev.isComplete ? 1 : 0;
            b.rewatches += ev.isRewatch ? 1 : 0;
            b.fastSkips += ev.isFastSkip ? 1 : 0;
            b.watchSecSum += ws;
            b.completionSum += cr;
          }

          totalWatchSec += ws;
          totalCompletionSum += cr;
          if (ev.isComplete) totalCompletions += 1;
          if (ev.isRewatch) totalRewatches += 1;
          if (ev.isFastSkip) totalFastSkips += 1;
          if (ev.eventType === 'not_interested') totalNotInterested += 1;

          const pct = cr * 100;
          if (pct < 20) histogram[0].count += 1;
          else if (pct < 40) histogram[1].count += 1;
          else if (pct < 60) histogram[2].count += 1;
          else if (pct < 80) histogram[3].count += 1;
          else histogram[4].count += 1;
        }

        const dailySeries = dates.map((d) => {
          const row = dayMap.get(d)!;
          return {
            date: row.date,
            label: row.label,
            impressions: row.impressions,
            completions: row.completions,
            rewatches: row.rewatches,
            fastSkips: row.fastSkips,
            avgWatchSec: row.impressions > 0 ? Number((row.watchSecSum / row.impressions).toFixed(2)) : 0,
            avgCompletionPct: row.impressions > 0 ? Number(((row.completionSum / row.impressions) * 100).toFixed(1)) : 0,
          };
        });

        // Embeddings breakdown
        const embMap = new Map(embDocs.map((e) => [e.contentId, e]));
        const totalReels = Math.max(metaDocs.length, embDocs.length);
        const embeddedReels = embDocs.filter((e) => (e.embeddingDim ?? 0) > 0).length;
        const unembeddedReels = Math.max(0, totalReels - embeddedReels);
        const taggedReels = metaDocs.filter((m) => Boolean(m.mediaProfile?.tagVersion)).length;
        const transcriptsCount = metaDocs.filter((m) => Boolean(m.transcript && m.transcript.trim().length > 0)).length;
        const statMap = new Map(statDocs.map((s) => [s.reelId, s]));

        // Per-reel table
        const reelIds = Array.from(
          new Set([
            ...metaDocs.map((m) => m.contentId),
            ...embDocs.map((e) => e.contentId),
            ...statDocs.map((s) => s.reelId),
          ])
        );
        const metaMap = new Map(metaDocs.map((m) => [m.contentId, m]));

        const reelsTable = reelIds
          .map((reelId) => {
            const meta = metaMap.get(reelId);
            const emb = embMap.get(reelId);
            const st = statMap.get(reelId);
            const imps = Number(st?.impressions ?? 0);
            const completions = Number(st?.completions ?? 0);
            const rewatches = Number(st?.rewatches ?? 0);
            const fastSkips = Number(st?.fastSkips ?? 0);
            const avgCompletion = imps > 0 ? Number(st?.avgCompletionRate ?? 0) : 0;

            const smoothedCompletion = (imps * (avgCompletion || 0.5) + 5 * 0.55) / (imps + 5);
            const smoothedRewatch = (rewatches + 0.5) / (imps + 8);
            const smoothedSkip = (fastSkips + 0.5) / (imps + 8);
            const mlScore = Number(
              (
                activeWeights.completion * smoothedCompletion +
                activeWeights.rewatch * smoothedRewatch -
                activeWeights.skipPenalty * smoothedSkip
              ).toFixed(4)
            );

            return {
              reelId,
              caption: meta?.caption || '(No caption)',
              authorId: meta?.authorId || '',
              embedded: Boolean(emb && (emb.embeddingDim ?? 0) > 0),
              embeddingProvider: emb?.embeddingProvider ?? 'none',
              embeddingDim: emb?.embeddingDim ?? 0,
              mediaTagged: Boolean(meta?.mediaProfile?.tagVersion),
              transcript: meta?.transcript || null,
              mediaTags: meta?.mediaTags ?? [],
              hasAudio: meta?.mediaProfile?.hasAudio ?? null,
              impressions: imps,
              completions,
              rewatches,
              fastSkips,
              notInterested: Number(st?.notInterested ?? 0),
              avgCompletionPct: Number((avgCompletion * 100).toFixed(1)),
              mlScore,
              updatedAt: st?.updatedAt ?? emb?.updatedAt ?? meta?.updatedAt ?? null,
            };
          })
          .sort((a, b) => b.impressions - a.impressions || b.mlScore - a.mlScore);

        const interactionsBreakdown = ixDocs.map((row) => ({
          type: String(row._id || 'unknown'),
          count: Number(row.count || 0),
        }));

        const embHealth = getEmbeddingsHealthStatus();
        const eventCount = rawEvents.length;

        // Also include all-time event count from reel_ml_stats
        const allTimeImps = statDocs.reduce((acc, s) => acc + Number(s.impressions ?? 0), 0);
        const allTimeCompletions = statDocs.reduce((acc, s) => acc + Number(s.completions ?? 0), 0);
        const allTimeRewatches = statDocs.reduce((acc, s) => acc + Number(s.rewatches ?? 0), 0);
        const allTimeFastSkips = statDocs.reduce((acc, s) => acc + Number(s.fastSkips ?? 0), 0);

        return {
          days: query.days,
          model: {
            version: modelVersion,
            isLearned: Boolean(weightsRaw),
            embeddingProvider: embHealth.provider,
            embeddingModel: embHealth.model,
            accuracyPct: modelMeta.accuracyPct ?? null,
            trainedSamples: modelMeta.samples ?? null,
            readyForTraining: allTimeImps >= 50,
            minSamplesForTraining: 50,
          },
          summary: {
            totalReels,
            embeddedReels,
            unembeddedReels,
            embeddingCoveragePct: totalReels > 0 ? Number(((embeddedReels / totalReels) * 100).toFixed(1)) : 0,
            taggedReels,
            transcriptsCount,
            mediaCoveragePct: totalReels > 0 ? Number(((taggedReels / totalReels) * 100).toFixed(1)) : 0,
            watchEventsInRange: eventCount,
            allTimeImpressions: allTimeImps,
            avgWatchSec: eventCount > 0 ? Number((totalWatchSec / eventCount).toFixed(2)) : 0,
            avgCompletionPct:
              eventCount > 0
                ? Number(((totalCompletionSum / eventCount) * 100).toFixed(1))
                : allTimeImps > 0
                  ? Number(((allTimeCompletions / allTimeImps) * 100).toFixed(1))
                  : 0,
            completionRatePct:
              allTimeImps > 0 ? Number(((allTimeCompletions / allTimeImps) * 100).toFixed(1)) : 0,
            rewatchRatePct:
              allTimeImps > 0 ? Number(((allTimeRewatches / allTimeImps) * 100).toFixed(1)) : 0,
            fastSkipRatePct:
              allTimeImps > 0 ? Number(((allTimeFastSkips / allTimeImps) * 100).toFixed(1)) : 0,
            notInterestedCount: totalNotInterested + negReelCount,
            totalInteractions: totalInteractionsAll,
            usersWithAffinity,
            usersWithSimilarity,
          },
          weights: Object.entries(activeWeights).map(([signal, weight]) => ({
            signal,
            weight: Number(weight.toFixed(4)),
            isPenalty: signal === 'skipPenalty',
          })),
          dailySeries,
          completionHistogram: histogram,
          interactionsBreakdown,
          embeddingBreakdown: [
            { name: 'Embedded (384d)', value: embeddedReels },
            { name: 'Unembedded (0d)', value: unembeddedReels },
          ],
          reelsTable,
          checkedAt: new Date().toISOString(),
        };
      }
    );

    app.post(
      '/admin/reels-ml/backfill-embeddings',
      {
        preHandler: [jobLimit],
        schema: {
          description: 'Re-run Xenova embeddings job over full lookback window to embed unembedded reels',
          tags: ['Admin'],
          security: [{ internalToken: [] }],
        },
      },
      async () => {
        const res = await runComputeEmbeddingsJob({ lookbackHours: 24 * 365, batchSize: 20 });
        return { ok: true, ...res };
      }
    );

    app.post(
      '/admin/reels-ml/tag-media',
      {
        preHandler: [jobLimit],
        schema: {
          description:
            'Run local Whisper transcription + ffmpeg frame/audio tagging on reels and rebuild enriched Xenova embeddings',
          tags: ['Admin'],
          security: [{ internalToken: [] }],
        },
      },
      async (request) => {
        const body = z
          .object({
            force: z.boolean().default(false),
            limit: z.coerce.number().int().min(1).max(50).default(20),
          })
          .parse(request.body ?? {});

        const db = getDb();
        const deps = service.getDependencies();
        const trending = await deps.coreClient.getTrending(50, []).catch(() => ({ posts: [], reels: [] }));
        const metaCol = getContentMetadataCollection(db);
        const embCol = getContentEmbeddingsCollection(db);

        const existingMeta = await metaCol.find({ contentType: 'reel' }).toArray().catch(() => []);
        const metaMap = new Map(existingMeta.map((m) => [m.contentId, m]));

        const results: Array<{
          reelId: string;
          status: 'tagged' | 'skipped' | 'failed';
          transcript?: string;
          mediaTags?: string[];
          embeddingDim?: number;
        }> = [];

        let taggedCount = 0;
        for (const reel of (trending.reels ?? []).slice(0, body.limit)) {
          const reelId = reel.id || reel.reelId;
          if (!reelId || !reel.videoUrl) {
            results.push({ reelId: reelId || 'unknown', status: 'skipped' });
            continue;
          }
          const existing = metaMap.get(reelId);
          if (!body.force && existing?.mediaProfile?.tagVersion) {
            results.push({
              reelId,
              status: 'skipped',
              transcript: existing.transcript || undefined,
              mediaTags: existing.mediaTags,
            });
            continue;
          }

          const tagged = await tagReelMedia({
            videoUrl: reel.videoUrl,
            durationHintSec: reel.duration,
            caption: reel.caption ?? existing?.caption ?? '',
          });
          if (!tagged) {
            results.push({ reelId, status: 'failed' });
            continue;
          }

          const now = new Date();
          const caption = reel.caption ?? existing?.caption ?? '';
          const hashtags = Array.isArray(reel.hashtags) && reel.hashtags.length > 0
            ? reel.hashtags
            : (existing?.hashtags ?? []);

          await metaCol.updateOne(
            { contentType: 'reel', contentId: reelId },
            {
              $set: {
                authorId: reel.authorId || existing?.authorId || '',
                caption,
                hashtags,
                videoUrl: reel.videoUrl,
                transcript: tagged.transcript,
                mediaTags: tagged.mediaTags,
                mediaProfile: tagged.mediaProfile,
                updatedAt: now,
              },
              $setOnInsert: {
                contentType: 'reel',
                contentId: reelId,
                createdAt: reel.createdAt ? new Date(reel.createdAt) : now,
              },
            },
            { upsert: true }
          );

          const sourceText = constructSourceText({
            contentType: 'reel',
            caption,
            hashtags,
            transcript: tagged.transcript,
            mediaTags: tagged.mediaTags,
          });
          const [emb] = await batchComputeEmbeddings([sourceText], { db });
          if (emb && emb.dim > 0) {
            await embCol.updateOne(
              { contentType: 'reel', contentId: reelId },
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
          }

          taggedCount += 1;
          results.push({
            reelId,
            status: 'tagged',
            transcript: tagged.transcript || undefined,
            mediaTags: tagged.mediaTags,
            embeddingDim: emb?.dim ?? 0,
          });
        }

        return {
          ok: true,
          processed: results.length,
          taggedCount,
          results,
        };
      }
    );
  };
}

export const adminRoutes = createAdminRoutes();
