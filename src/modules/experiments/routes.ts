import type { FastifyInstance, FastifyPluginAsync } from 'fastify';
import type { Db } from 'mongodb';
import type { Redis } from 'ioredis';
import { z } from 'zod';
import { assertInternalToken } from '../../plugins/jwt.js';
import {
  getDb,
  getExperimentMetricsCollection,
  getExperimentsCollection,
  type ExperimentDocument,
  type ExperimentStatus,
  type ExperimentVariant,
} from '../../plugins/mongo.js';
import { deleteKeysByPattern, getRedisClient } from '../../plugins/redis.js';
import { AppError, BadRequestError, NotFoundError } from '../../utils/errors.js';

const variantSchema = z.object({
  key: z.string().trim().min(1).max(64),
  weight: z.number().min(0).max(100),
  config: z.record(z.string(), z.unknown()).default({}),
});

const createExperimentSchema = z.object({
  key: z
    .string()
    .trim()
    .min(2)
    .max(80)
    .regex(/^[a-zA-Z0-9_-]+$/, 'Experiment key must be alphanumeric with hyphens or underscores'),
  name: z.string().trim().min(1).max(160),
  description: z.string().trim().max(500).default(''),
  variants: z.array(variantSchema).min(2).max(10),
  status: z.enum(['draft', 'running']).default('draft'),
});

const updateExperimentSchema = z.object({
  status: z.enum(['running', 'stopped']).optional(),
});

const metricsQuerySchema = z.object({
  period: z.enum(['7d', '30d']).default('7d'),
});

export interface ExperimentVariantMetricsSummary {
  key: string;
  exposures: number;
  uniqueEngaged: number;
  engagementRate: number;
  breakdown: {
    like: number;
    comment: number;
    share: number;
    save: number;
    viewLong: number;
  };
  daily: Array<{
    date: string;
    exposures: number;
    engagementRate: number;
  }>;
}

export interface ExperimentMetricsResponse {
  experiment: {
    key: string;
    name: string;
    description: string;
    status: ExperimentStatus;
    variants: ExperimentVariant[];
    startedAt: string | null;
    stoppedAt: string | null;
    createdAt: string;
  };
  variants: ExperimentVariantMetricsSummary[];
  winner: string | null;
  confidence: 'high' | 'medium' | 'low';
}

export interface ExperimentServiceDeps {
  db?: Db;
  redis?: Redis | null;
}

function serializeExperiment(doc: ExperimentDocument) {
  return {
    key: doc.key,
    name: doc.name,
    description: doc.description,
    variants: doc.variants,
    status: doc.status,
    startedAt: doc.startedAt ? new Date(doc.startedAt).toISOString() : null,
    stoppedAt: doc.stoppedAt ? new Date(doc.stoppedAt).toISOString() : null,
    createdAt: doc.createdAt ? new Date(doc.createdAt).toISOString() : new Date().toISOString(),
  };
}

export class ExperimentService {
  private readonly dbOverride?: Db;
  private readonly redisOverride?: Redis | null;

  constructor(deps: ExperimentServiceDeps = {}) {
    this.dbOverride = deps.db;
    this.redisOverride = deps.redis;
  }

  private db(): Db {
    return this.dbOverride ?? getDb();
  }

  private redis(): Redis | null {
    if (this.redisOverride !== undefined) return this.redisOverride;
    try {
      return getRedisClient();
    } catch {
      return null;
    }
  }

  private async invalidateAllFeedCaches(): Promise<void> {
    const r = this.redis();
    if (!r) return;
    await deleteKeysByPattern(r, 'feed:*').catch(() => {});
  }

  async createExperiment(input: {
    key: string;
    name: string;
    description?: string;
    variants: ExperimentVariant[];
    status?: 'draft' | 'running';
  }) {
    const totalWeight = input.variants.reduce((sum, v) => sum + v.weight, 0);
    if (Math.abs(totalWeight - 100) > 0.001) {
      throw new BadRequestError('Variant weights must sum to 100');
    }

    const keys = input.variants.map((v) => v.key);
    if (new Set(keys).size !== keys.length) {
      throw new BadRequestError('Variant keys must be unique');
    }

    const col = getExperimentsCollection(this.db());
    const existing = await col.findOne({ key: input.key });
    if (existing) {
      throw new AppError(409, 'duplicate_experiment_key', `Experiment with key '${input.key}' already exists`);
    }

    const now = new Date();
    const status = input.status ?? 'draft';
    const doc: ExperimentDocument = {
      key: input.key,
      name: input.name,
      description: input.description ?? '',
      variants: input.variants,
      status,
      startedAt: status === 'running' ? now : null,
      stoppedAt: null,
      createdAt: now,
    };

    try {
      await col.insertOne(doc);
    } catch (err: any) {
      if (err?.code === 11000) {
        throw new AppError(409, 'duplicate_experiment_key', `Experiment with key '${input.key}' already exists`);
      }
      throw err;
    }

    if (status === 'running') {
      await this.invalidateAllFeedCaches();
    }

    return serializeExperiment(doc);
  }

  async listExperiments() {
    const docs = await getExperimentsCollection(this.db())
      .find({})
      .sort({ createdAt: -1 })
      .toArray();
    return docs.map(serializeExperiment);
  }

  async getExperiment(key: string) {
    const doc = await getExperimentsCollection(this.db()).findOne({ key });
    if (!doc) {
      throw new NotFoundError(`Experiment '${key}' not found`, 'experiment_not_found');
    }
    return serializeExperiment(doc);
  }

  async updateExperiment(key: string, input: { status?: 'running' | 'stopped' }) {
    const col = getExperimentsCollection(this.db());
    const existing = await col.findOne({ key });
    if (!existing) {
      throw new NotFoundError(`Experiment '${key}' not found`, 'experiment_not_found');
    }

    if (!input.status) {
      return serializeExperiment(existing);
    }

    if (existing.status === 'stopped' && input.status === 'running') {
      throw new AppError(400, 'invalid_status_transition', 'Cannot restart a stopped experiment');
    }

    const now = new Date();
    const $set: Partial<ExperimentDocument> = { status: input.status };
    if (input.status === 'running' && !existing.startedAt) {
      $set.startedAt = now;
    }
    if (input.status === 'stopped' && !existing.stoppedAt) {
      $set.stoppedAt = now;
    }

    await col.updateOne({ key }, { $set });
    const updated = await col.findOne({ key });
    await this.invalidateAllFeedCaches();
    return serializeExperiment(updated!);
  }

  async getExperimentMetrics(key: string, period: '7d' | '30d' = '7d'): Promise<ExperimentMetricsResponse> {
    const exp = await getExperimentsCollection(this.db()).findOne({ key });
    if (!exp) {
      throw new NotFoundError(`Experiment '${key}' not found`, 'experiment_not_found');
    }

    const days = period === '30d' ? 30 : 7;
    const sinceDateStr = new Date(Date.now() - days * 86_400_000).toISOString().slice(0, 10);

    const rows = await getExperimentMetricsCollection(this.db())
      .find({ experimentKey: key, date: { $gte: sinceDateStr } })
      .sort({ date: 1 })
      .toArray();

    const summaries: ExperimentVariantMetricsSummary[] = exp.variants.map((variant) => {
      const vRows = rows.filter((r) => r.variantKey === variant.key);
      let exposures = 0;
      let uniqueEngaged = 0;
      const breakdown = { like: 0, comment: 0, share: 0, save: 0, viewLong: 0 };
      const daily: Array<{ date: string; exposures: number; engagementRate: number }> = [];

      for (const r of vRows) {
        exposures += r.exposures ?? 0;
        uniqueEngaged += r.uniqueEngaged ?? 0;
        breakdown.like += r.engagements?.like ?? 0;
        breakdown.comment += r.engagements?.comment ?? 0;
        breakdown.share += r.engagements?.share ?? 0;
        breakdown.save += r.engagements?.save ?? 0;
        breakdown.viewLong += r.engagements?.viewLong ?? 0;
        const rowEngTotal =
          (r.engagements?.like ?? 0) +
          (r.engagements?.comment ?? 0) +
          (r.engagements?.share ?? 0) +
          (r.engagements?.save ?? 0) +
          (r.engagements?.viewLong ?? 0);
        daily.push({
          date: r.date,
          exposures: r.exposures ?? 0,
          engagementRate: (r.exposures ?? 0) > 0 ? Number((rowEngTotal / r.exposures).toFixed(4)) : 0,
        });
      }

      const totalEngagements =
        breakdown.like + breakdown.comment + breakdown.share + breakdown.save + breakdown.viewLong;
      const engagementRate = exposures > 0 ? Number((totalEngagements / exposures).toFixed(4)) : 0;

      return {
        key: variant.key,
        exposures,
        uniqueEngaged,
        engagementRate,
        breakdown,
        daily,
      };
    });

    const minExposures =
      summaries.length >= 2 ? Math.min(...summaries.map((s) => s.exposures)) : 0;
    const confidence: 'high' | 'medium' | 'low' =
      minExposures >= 1000 ? 'high' : minExposures >= 100 ? 'medium' : 'low';

    let winner: string | null = null;
    if (summaries.length >= 2) {
      const sorted = [...summaries].sort((a, b) => b.engagementRate - a.engagementRate);
      if (sorted[0].exposures > 0 && sorted[0].engagementRate - sorted[1].engagementRate >= 0.001) {
        winner = sorted[0].key;
      }
    }

    return {
      experiment: serializeExperiment(exp),
      variants: summaries,
      winner,
      confidence,
    };
  }
}

export function createExperimentRoutes(deps: ExperimentServiceDeps = {}): FastifyPluginAsync {
  const service = new ExperimentService(deps);

  return async (app: FastifyInstance) => {
    app.addHook('preHandler', async (request) => {
      assertInternalToken(request);
    });

    app.post(
      '/admin/experiments',
      {
        schema: {
          description: 'Create an A/B recommendation experiment (variant weights must sum to 100)',
          tags: ['Admin', 'Experiments'],
          security: [{ internalToken: [] }],
        },
      },
      async (request, reply) => {
        const body = createExperimentSchema.parse(request.body ?? {});
        const created = await service.createExperiment(body);
        return reply.status(201).send(created);
      }
    );

    app.get(
      '/admin/experiments',
      {
        schema: {
          description: 'List all recommendation A/B experiments',
          tags: ['Admin', 'Experiments'],
          security: [{ internalToken: [] }],
        },
      },
      async () => {
        const data = await service.listExperiments();
        return { data };
      }
    );

    app.get(
      '/admin/experiments/:key',
      {
        schema: {
          description: 'Get details for a single recommendation A/B experiment',
          tags: ['Admin', 'Experiments'],
          security: [{ internalToken: [] }],
        },
      },
      async (request) => {
        const { key } = request.params as { key: string };
        return service.getExperiment(key);
      }
    );

    app.patch(
      '/admin/experiments/:key',
      {
        schema: {
          description: 'Start or stop a recommendation A/B experiment',
          tags: ['Admin', 'Experiments'],
          security: [{ internalToken: [] }],
        },
      },
      async (request) => {
        const { key } = request.params as { key: string };
        const body = updateExperimentSchema.parse(request.body ?? {});
        return service.updateExperiment(key, body);
      }
    );

    app.get(
      '/admin/experiments/:key/metrics',
      {
        schema: {
          description: 'Get engagement and CTR metrics per variant for an experiment',
          tags: ['Admin', 'Experiments'],
          security: [{ internalToken: [] }],
        },
      },
      async (request) => {
        const { key } = request.params as { key: string };
        const query = metricsQuerySchema.parse(request.query ?? {});
        return service.getExperimentMetrics(key, query.period);
      }
    );
  };
}
