import type { FastifyReply, FastifyRequest } from 'fastify';
import type { Redis } from 'ioredis';
import { getRedisClient } from './redis.js';
import { AppError } from '../utils/errors.js';

export class RateLimitError extends AppError {
  constructor(message: string) {
    super(429, 'rate_limit_exceeded', message);
  }
}

export interface RateLimitOptions {
  limit: number;
  windowSeconds: number;
  keyPrefix: string;
  keyGenerator?: (request: FastifyRequest) => string;
  redisOverride?: Redis | null;
}

export function createRedisRateLimiter(options: RateLimitOptions) {
  const { limit, windowSeconds, keyPrefix, keyGenerator, redisOverride } = options;

  return async function rateLimitHook(request: FastifyRequest, reply: FastifyReply) {
    let redis: Redis | null = null;
    if (redisOverride !== undefined) {
      redis = redisOverride;
    } else {
      try {
        redis = getRedisClient();
      } catch {
        redis = null;
      }
    }
    if (!redis) return;

    const identifier = keyGenerator
      ? keyGenerator(request)
      : request.user?.userId || request.ip || 'anonymous';

    const nowSeconds = Math.floor(Date.now() / 1000);
    const currentWindow = Math.floor(nowSeconds / windowSeconds);
    const resetEpoch = (currentWindow + 1) * windowSeconds;
    const retryAfterSeconds = Math.max(1, resetEpoch - nowSeconds);
    const redisKey = `${keyPrefix}:${identifier}:${currentWindow}`;

    try {
      const pipeline = redis.pipeline();
      pipeline.incr(redisKey);
      pipeline.expire(redisKey, windowSeconds * 2);
      const results = await pipeline.exec();

      const count = (results?.[0]?.[1] as number) || 1;
      const remaining = Math.max(0, limit - count);

      reply.header('X-RateLimit-Limit', limit);
      reply.header('X-RateLimit-Remaining', remaining);
      reply.header('X-RateLimit-Reset', resetEpoch);

      if (count > limit) {
        reply.header('Retry-After', retryAfterSeconds);
        throw new RateLimitError(
          `Rate limit exceeded. Maximum ${limit} requests per ${windowSeconds === 60 ? 'minute' : `${windowSeconds}s`}. Try again in ${retryAfterSeconds}s.`
        );
      }
    } catch (err) {
      if (err instanceof RateLimitError) {
        throw err;
      }
      request.log.warn({ err }, 'Rate limiter Redis error, failing open');
    }
  };
}
