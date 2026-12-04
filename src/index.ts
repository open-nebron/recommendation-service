import { env } from './config/env.js';
import { connectMongo, closeMongo } from './plugins/mongo.js';
import { getRedisClient, closeRedis } from './plugins/redis.js';
import { jwksService } from './plugins/jwt.js';
import { recommendationEventConsumer } from './modules/consumer/event-consumer.js';
import {
  startComputeEmbeddingsScheduler,
  stopComputeEmbeddingsScheduler,
} from './jobs/compute-embeddings.js';
import {
  startUpdateUserAffinityScheduler,
  stopUpdateUserAffinityScheduler,
} from './jobs/update-user-affinity.js';
import {
  startAffinityFlushScheduler,
  stopAffinityFlushScheduler,
} from './jobs/affinity-flush.js';
import {
  startUpdateUserSimilarityScheduler,
  stopUpdateUserSimilarityScheduler,
} from './jobs/update-user-similarity.js';
import {
  startExperimentRollupScheduler,
  stopExperimentRollupScheduler,
} from './jobs/experiment-rollup.js';
import { buildApp } from './app.js';

async function bootstrap() {
  console.log('[RecommendationService] Starting Nebron Recommendation Service...');

  try {
    console.log(`[RecommendationService] Connecting to MongoDB at ${env.MONGO_URL}...`);
    await connectMongo();
    console.log('[RecommendationService] Connected to MongoDB (nebron_recs)');
  } catch (err: any) {
    console.error('[RecommendationService] Failed to connect to MongoDB:', err?.message);
    process.exit(1);
  }

  try {
    console.log(`[RecommendationService] Connecting to Redis at ${env.REDIS_URL}...`);
    const redis = getRedisClient();
    await redis.ping();
    console.log('[RecommendationService] Connected to Redis');
  } catch (err: any) {
    console.warn('[RecommendationService] Redis connection warning (degraded mode):', err?.message);
  }

  try {
    console.log(`[RecommendationService] Initializing JWKS cache from ${env.AUTH_JWKS_URL}...`);
    await jwksService.init();
    console.log('[RecommendationService] JWKS cache initialized');
  } catch (err: any) {
    console.warn('[RecommendationService] JWKS initial load warning (will retry):', err?.message);
  }

  try {
    console.log(`[RecommendationService] Starting event consumer on stream '${env.EVENTS_STREAM}'...`);
    await recommendationEventConsumer.start();
    console.log('[RecommendationService] Event consumer started');
  } catch (err: any) {
    console.warn('[RecommendationService] Event consumer warning:', err?.message);
  }

  const app = await buildApp();

  try {
    await app.listen({ port: env.PORT, host: '0.0.0.0' });
    startComputeEmbeddingsScheduler();
    startUpdateUserAffinityScheduler();
    startAffinityFlushScheduler();
    startUpdateUserSimilarityScheduler();
    startExperimentRollupScheduler();
    console.log(`[RecommendationService] Listening on http://0.0.0.0:${env.PORT}`);
    console.log(`[RecommendationService] OpenAPI Documentation available at http://0.0.0.0:${env.PORT}/docs`);
  } catch (err) {
    app.log.error(err);
    process.exit(1);
  }

  const signals: NodeJS.Signals[] = ['SIGINT', 'SIGTERM'];
  for (const signal of signals) {
    process.on(signal, async () => {
      console.log(`[RecommendationService] Received ${signal}, shutting down gracefully...`);
      try {
        stopComputeEmbeddingsScheduler();
        stopUpdateUserAffinityScheduler();
        stopAffinityFlushScheduler();
        stopUpdateUserSimilarityScheduler();
        stopExperimentRollupScheduler();
        await app.close();
        await recommendationEventConsumer.stop();
        jwksService.stopBackgroundRefresh();
        await closeMongo();
        await closeRedis();
        process.exit(0);
      } catch (err) {
        console.error('[RecommendationService] Shutdown error:', err);
        process.exit(1);
      }
    });
  }
}

bootstrap().catch((err) => {
  console.error('Fatal bootstrap error:', err);
  process.exit(1);
});
