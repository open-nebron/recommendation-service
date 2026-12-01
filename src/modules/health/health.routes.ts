import type { FastifyInstance, FastifyPluginAsync } from 'fastify';
import { env } from '../../config/env.js';
import { isMongoHealthy } from '../../plugins/mongo.js';
import { isRedisHealthy } from '../../plugins/redis.js';
import { jwksService } from '../../plugins/jwt.js';
import { getEmbeddingsHealthStatus } from '../embeddings/index.js';

export interface HealthRouteDeps {
  checkCoreApi?: () => Promise<boolean>;
  getEmbeddingsStatus?: () => { provider: 'openai' | 'xenova' | 'degraded'; model: string };
}

async function defaultCheckCoreApi(): Promise<boolean> {
  try {
    const res = await fetch(`${env.CORE_URL}/health`, {
      signal: AbortSignal.timeout(1500),
    });
    return res.ok;
  } catch {
    return false;
  }
}

export function createHealthRoutes(deps: HealthRouteDeps = {}): FastifyPluginAsync {
  const checkCoreApi = deps.checkCoreApi ?? defaultCheckCoreApi;
  const getEmbeddingsStatus = deps.getEmbeddingsStatus ?? (() => getEmbeddingsHealthStatus());

  return async (app: FastifyInstance) => {
    app.get(
      '/health',
      {
        schema: {
          description: 'Service health, dependency readiness, and active embeddings provider',
          tags: ['Health'],
          response: {
            200: {
              type: 'object',
              properties: {
                status: { type: 'string', enum: ['ok', 'degraded'] },
                mongo: { type: 'string', enum: ['ok', 'down'] },
                redis: { type: 'string', enum: ['ok', 'down'] },
                jwks: { type: 'string', enum: ['ok', 'stale'] },
                coreApi: { type: 'string', enum: ['ok', 'degraded'] },
                embeddingsProvider: { type: 'string', enum: ['openai', 'xenova', 'degraded'] },
                embeddingsModel: { type: 'string' },
                version: { type: 'string' },
              },
              required: [
                'status',
                'mongo',
                'redis',
                'jwks',
                'coreApi',
                'embeddingsProvider',
                'embeddingsModel',
                'version',
              ],
            },
            503: {
              type: 'object',
              properties: {
                status: { type: 'string', enum: ['ok', 'degraded'] },
                mongo: { type: 'string', enum: ['ok', 'down'] },
                redis: { type: 'string', enum: ['ok', 'down'] },
                jwks: { type: 'string', enum: ['ok', 'stale'] },
                coreApi: { type: 'string', enum: ['ok', 'degraded'] },
                embeddingsProvider: { type: 'string', enum: ['openai', 'xenova', 'degraded'] },
                embeddingsModel: { type: 'string' },
                version: { type: 'string' },
              },
            },
          },
        },
      },
      async (_request, reply) => {
        const [mongoOk, redisOk, coreApiOk] = await Promise.all([
          isMongoHealthy(),
          isRedisHealthy(),
          checkCoreApi(),
        ]);
        const jwksOk = jwksService.isHealthy();
        const emb = getEmbeddingsStatus();

        const isFullyOk =
          mongoOk && redisOk && coreApiOk && jwksOk && emb.provider !== 'degraded';

        const statusCode = mongoOk ? 200 : 503;

        return reply.status(statusCode).send({
          status: isFullyOk ? 'ok' : 'degraded',
          mongo: mongoOk ? 'ok' : 'down',
          redis: redisOk ? 'ok' : 'down',
          jwks: jwksOk ? 'ok' : 'stale',
          coreApi: coreApiOk ? 'ok' : 'degraded',
          embeddingsProvider: emb.provider,
          embeddingsModel: emb.model,
          version: '1.0.0',
        });
      }
    );
  };
}

export const healthRoutes = createHealthRoutes();
