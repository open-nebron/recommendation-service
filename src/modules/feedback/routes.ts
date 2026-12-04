import type { FastifyInstance, FastifyPluginAsync } from 'fastify';
import type { Db } from 'mongodb';
import type { Redis } from 'ioredis';
import { z } from 'zod';
import { authenticateJwt } from '../../plugins/jwt.js';
import {
  getDb,
  getNegativeSignalsCollection,
  type NegativeSignalReason,
  type NegativeSignalTargetType,
} from '../../plugins/mongo.js';
import { deleteKeysByPattern, getRedisClient } from '../../plugins/redis.js';
import { createRedisRateLimiter } from '../../plugins/rate-limit.js';
import type { CoreBackendClient } from '../recommendations/core-client.js';
import { defaultCoreClient } from '../recommendations/core-client.js';

const submitFeedbackSchema = z.object({
  targetType: z.enum(['content', 'author', 'topic']),
  targetId: z.string().trim().min(1).max(200),
  reason: z.enum(['not_interested', 'show_fewer_like_this', 'mute_author']),
});

const deleteFeedbackParamsSchema = z.object({
  targetType: z.enum(['content', 'author', 'topic']),
  targetId: z.string().trim().min(1).max(200),
});

export interface FeedbackItemDTO {
  targetType: NegativeSignalTargetType;
  targetId: string;
  reason: NegativeSignalReason;
  at: string;
  author?: {
    userId: string;
    username: string;
    name: string | null;
    avatarUrl: string | null;
  } | null;
}

export interface FeedbackServiceDeps {
  db?: Db;
  redis?: Redis;
  coreClient?: CoreBackendClient;
}

export class FeedbackService {
  private readonly dbOverride?: Db;
  private readonly redisOverride?: Redis;
  private readonly coreClient: CoreBackendClient;

  constructor(deps: FeedbackServiceDeps = {}) {
    this.dbOverride = deps.db;
    this.redisOverride = deps.redis;
    this.coreClient = deps.coreClient ?? defaultCoreClient;
  }

  private db(): Db {
    return this.dbOverride ?? getDb();
  }

  private redis(): Redis | null {
    if (this.redisOverride) return this.redisOverride;
    try {
      return getRedisClient();
    } catch {
      return null;
    }
  }

  private async invalidateUserCache(userId: string): Promise<void> {
    const r = this.redis();
    if (!r) return;
    await Promise.all([
      deleteKeysByPattern(r, `feed:${userId}:*`),
      deleteKeysByPattern(r, `users:${userId}*`),
      deleteKeysByPattern(r, `similar:*:*:${userId}`),
    ]);
  }

  private async publishFeedbackEvent(payload: {
    userId: string;
    targetType: NegativeSignalTargetType;
    targetId: string;
    reason: NegativeSignalReason;
    at: string;
  }): Promise<void> {
    const r = this.redis();
    if (!r) return;
    try {
      const eventEnvelope = JSON.stringify({
        type: 'core.rec.feedback',
        data: payload,
        timestamp: payload.at,
      });
      await r.xadd(
        'nebron.events',
        'MAXLEN',
        '~',
        '100000',
        '*',
        'type',
        'core.rec.feedback',
        'payload',
        eventEnvelope
      );
    } catch {
      // Non-fatal
    }
  }

  async submitFeedback(
    userId: string,
    input: {
      targetType: NegativeSignalTargetType;
      targetId: string;
      reason: Exclude<NegativeSignalReason, 'report'>;
    }
  ): Promise<void> {
    const normalizedTargetId =
      input.targetType === 'topic' ? input.targetId.replace(/^#/, '').toLowerCase() : input.targetId;
    const now = new Date();

    await getNegativeSignalsCollection(this.db()).updateOne(
      {
        userId,
        targetType: input.targetType,
        targetId: normalizedTargetId,
      },
      {
        $set: {
          reason: input.reason,
          at: now,
        },
        $setOnInsert: {
          userId,
          targetType: input.targetType,
          targetId: normalizedTargetId,
        },
      },
      { upsert: true }
    );

    await this.invalidateUserCache(userId);
    await this.publishFeedbackEvent({
      userId,
      targetType: input.targetType,
      targetId: normalizedTargetId,
      reason: input.reason,
      at: now.toISOString(),
    });
  }

  async removeFeedback(
    userId: string,
    targetType: NegativeSignalTargetType,
    targetId: string
  ): Promise<void> {
    const normalizedTargetId =
      targetType === 'topic' ? targetId.replace(/^#/, '').toLowerCase() : targetId;

    await getNegativeSignalsCollection(this.db()).deleteOne({
      userId,
      targetType,
      targetId: normalizedTargetId,
    });

    await this.invalidateUserCache(userId);
  }

  async removeAllFeedback(userId: string): Promise<void> {
    await getNegativeSignalsCollection(this.db()).deleteMany({ userId });
    await this.invalidateUserCache(userId);
  }

  async listFeedback(userId: string): Promise<FeedbackItemDTO[]> {
    const docs = await getNegativeSignalsCollection(this.db())
      .find({ userId })
      .sort({ at: -1 })
      .limit(200)
      .toArray();

    const authorIds = Array.from(
      new Set(docs.filter((d) => d.targetType === 'author').map((d) => d.targetId))
    );

    const authorMap = new Map<
      string,
      { userId: string; username: string; name: string | null; avatarUrl: string | null }
    >();

    if (authorIds.length > 0) {
      try {
        const res = await this.coreClient.getUsersBatch(authorIds);
        for (const u of res.users) {
          authorMap.set(u.userId, {
            userId: u.userId,
            username: u.username,
            name: u.name,
            avatarUrl: u.avatarUrl,
          });
        }
      } catch {
        // Degrade gracefully when profile enrichment is unavailable
      }
    }

    return docs.map((d) => ({
      targetType: d.targetType,
      targetId: d.targetId,
      reason: d.reason,
      at: d.at instanceof Date ? d.at.toISOString() : String(d.at),
      ...(d.targetType === 'author' ? { author: authorMap.get(d.targetId) ?? null } : {}),
    }));
  }
}

export function createFeedbackRoutes(deps: FeedbackServiceDeps = {}): FastifyPluginAsync {
  const service = new FeedbackService(deps);
  const feedbackRateLimiter = createRedisRateLimiter({
    limit: 30,
    windowSeconds: 60,
    keyPrefix: 'ratelimit:rec_feedback',
    keyGenerator: (req) => req.user?.userId || req.ip || 'anonymous',
    redisOverride: deps.redis,
  });

  return async (app: FastifyInstance) => {
    app.addHook('preHandler', authenticateJwt);
    app.addHook('preHandler', feedbackRateLimiter);

    app.post(
      '/recommendations/feedback',
      {
        schema: {
          description: 'Submit negative feedback (not interested, show fewer, or mute author)',
          tags: ['Recommendations'],
          security: [{ bearerAuth: [] }],
        },
      },
      async (request, reply) => {
        const body = submitFeedbackSchema.parse(request.body ?? {});
        await service.submitFeedback(request.user!.userId, body);
        return reply.status(204).send();
      }
    );

    app.delete(
      '/recommendations/feedback/:targetType/:targetId',
      {
        schema: {
          description: 'Remove a negative feedback signal (undo hide / unmute author)',
          tags: ['Recommendations'],
          security: [{ bearerAuth: [] }],
        },
      },
      async (request, reply) => {
        const params = deleteFeedbackParamsSchema.parse(request.params ?? {});
        await service.removeFeedback(request.user!.userId, params.targetType, params.targetId);
        return reply.status(204).send();
      }
    );

    app.delete(
      '/recommendations/feedback',
      {
        schema: {
          description: 'Reset all negative feedback signals for the current user',
          tags: ['Recommendations'],
          security: [{ bearerAuth: [] }],
        },
      },
      async (request, reply) => {
        await service.removeAllFeedback(request.user!.userId);
        return reply.status(204).send();
      }
    );

    app.get(
      '/recommendations/feedback',
      {
        schema: {
          description: 'List active negative feedback signals for the current user',
          tags: ['Recommendations'],
          security: [{ bearerAuth: [] }],
        },
      },
      async (request) => {
        const data = await service.listFeedback(request.user!.userId);
        return { data };
      }
    );
  };
}
