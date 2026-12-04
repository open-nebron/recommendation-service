import fastify, { type FastifyInstance } from 'fastify';
import cors from '@fastify/cors';
import helmet from '@fastify/helmet';
import { getAllowedOrigins } from './config/env.js';
import { buildLoggerOptions } from './plugins/logging.js';
import { registerDocs } from './plugins/docs.js';
import { fastifyErrorHandler } from './utils/errors.js';
import { createHealthRoutes, type HealthRouteDeps } from './modules/health/health.routes.js';
import {
  createRecommendationRoutes,
} from './modules/recommendations/routes.js';
import { createAdminRoutes } from './modules/admin/routes.js';
import { createFeedbackRoutes } from './modules/feedback/routes.js';
import { createExperimentRoutes } from './modules/experiments/routes.js';
import type { RecommendationService } from './modules/recommendations/service.js';

export interface BuildAppOptions {
  healthDeps?: HealthRouteDeps;
  recommendationService?: RecommendationService;
}

export async function buildApp(options: BuildAppOptions = {}): Promise<FastifyInstance> {
  const app = fastify({
    logger: buildLoggerOptions(),
    bodyLimit: 32768,
    trustProxy: true,
  });

  await app.register(helmet, {
    contentSecurityPolicy: false,
  });

  await app.register(cors, {
    origin: (origin, cb) => {
      if (!origin) {
        cb(null, true);
        return;
      }
      const allowedOrigins = getAllowedOrigins();
      if (allowedOrigins.includes(origin) || allowedOrigins.includes('*')) {
        cb(null, true);
        return;
      }
      cb(new Error('Not allowed by CORS'), false);
    },
    credentials: true,
  });

  await registerDocs(app);

  app.setErrorHandler(fastifyErrorHandler);
  app.setNotFoundHandler((_request, reply) => {
    reply.status(404).send({
      error: {
        code: 'not_found',
        message: 'Route not found',
      },
    });
  });

  await app.register(createHealthRoutes(options.healthDeps));
  await app.register(createRecommendationRoutes(options.recommendationService));
  await app.register(
    createFeedbackRoutes(options.recommendationService?.getDependencies() ?? {})
  );
  await app.register(createAdminRoutes(options.recommendationService));
  await app.register(
    createExperimentRoutes(options.recommendationService?.getDependencies() ?? {})
  );

  return app;
}
