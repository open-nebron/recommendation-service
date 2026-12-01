import type { FastifyInstance } from 'fastify';
import swagger from '@fastify/swagger';
import swaggerUi from '@fastify/swagger-ui';

export async function registerDocs(app: FastifyInstance): Promise<void> {
  await app.register(swagger, {
    openapi: {
      openapi: '3.1.0',
      info: {
        title: 'Nebron Recommendation Service API',
        description: 'ML-based personalized feed, user suggestions, and similar-content service',
        version: '1.0.0',
      },
      servers: [
        {
          url: '/',
          description: 'Current environment',
        },
      ],
      components: {
        securitySchemes: {
          bearerAuth: {
            type: 'http',
            scheme: 'bearer',
            bearerFormat: 'JWT',
            description: 'RS256 JWT issued by auth-service',
          },
          internalToken: {
            type: 'apiKey',
            in: 'header',
            name: 'x-internal-token',
            description: 'Shared INTERNAL_TOKEN for admin and service-to-service operations',
          },
        },
      },
      tags: [
        { name: 'Health', description: 'Service readiness, dependencies, and embeddings status' },
        { name: 'Recommendations', description: 'Personalized feed, user suggestions, and similar content' },
        { name: 'Admin', description: 'Internal tuning config, stats, cache, and batch job controls' },
      ],
    },
  });

  await app.register(swaggerUi, {
    routePrefix: '/docs',
    uiConfig: {
      docExpansion: 'list',
      deepLinking: true,
    },
    staticCSP: true,
  });
}
