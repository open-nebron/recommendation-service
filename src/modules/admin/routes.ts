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
import { getEmbeddingsHealthStatus } from '../embeddings/index.js';
import { defaultRecommendationService, RecommendationService } from '../recommendations/service.js';
import { runComputeEmbeddingsJob } from '../../jobs/compute-embeddings.js';
import { runUpdateUserAffinityJob } from '../../jobs/update-user-affinity.js';
import { runAffinityFlushJob } from '../../jobs/affinity-flush.js';
import { runUpdateUserSimilarityJob } from '../../jobs/update-user-similarity.js';
import { runExperimentRollupJob } from '../../jobs/experiment-rollup.js';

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
  };
}

export const adminRoutes = createAdminRoutes();
