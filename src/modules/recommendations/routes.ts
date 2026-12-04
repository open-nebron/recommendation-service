import type { FastifyInstance, FastifyPluginAsync } from 'fastify';
import { z } from 'zod';
import { authenticateJwt } from '../../plugins/jwt.js';
import { defaultRecommendationService, RecommendationService } from './service.js';

const feedQuerySchema = z.object({
  limit: z.coerce.number().int().min(1).max(50).default(20),
  before: z.string().optional(),
});

const usersQuerySchema = z.object({
  limit: z.coerce.number().int().min(1).max(50).default(10),
});

const similarQuerySchema = z.object({
  contentType: z.enum(['post', 'reel']),
  contentId: z.string().min(1),
  limit: z.coerce.number().int().min(1).max(50).default(10),
});

export function createRecommendationRoutes(
  service: RecommendationService = defaultRecommendationService
): FastifyPluginAsync {
  return async (app: FastifyInstance) => {
    app.addHook('preHandler', authenticateJwt);

    app.get(
      '/recommendations/feed',
      {
        schema: {
          description:
            'Get personalized ML-blended feed (following, embedding similarity, trending, discovery) with cold-start trending fallback',
          tags: ['Recommendations'],
          security: [{ bearerAuth: [] }],
          querystring: {
            type: 'object',
            properties: {
              limit: { type: 'integer', minimum: 1, maximum: 50, default: 20 },
              before: { type: 'string', description: 'Opaque base64 cursor from previous response' },
            },
          },
          response: {
            200: {
              type: 'object',
              properties: {
                data: { type: 'array', items: { type: 'object', additionalProperties: true } },
                hasMore: { type: 'boolean' },
                cursor: { type: 'string', nullable: true },
                isColdStart: { type: 'boolean' },
              },
            },
            503: {
              type: 'object',
              properties: {
                error: {
                  type: 'object',
                  properties: {
                    code: { type: 'string' },
                    message: { type: 'string' },
                  },
                },
              },
            },
          },
        },
      },
      async (request, reply) => {
        const query = feedQuerySchema.parse(request.query ?? {});
        const meta = await service.getFeedWithMeta(request.user!.userId, query.limit, query.before);
        reply.header('Cache-Control', 'private, max-age=60, stale-while-revalidate=300');
        reply.header('X-Rec-Variant', meta.variant);
        if (request.user?.isAdmin) {
          reply.header('X-Rec-Cache', meta.cacheHit ? 'hit' : 'miss');
          reply.header('X-Rec-Debug', 'admin');
        }
        return meta.response;
      }
    );

    app.get(
      '/recommendations/users',
      {
        schema: {
          description:
            'Get personalized user suggestions blended from friends-of-friends, similar interests, and popular creators',
          tags: ['Recommendations'],
          security: [{ bearerAuth: [] }],
          querystring: {
            type: 'object',
            properties: {
              limit: { type: 'integer', minimum: 1, maximum: 50, default: 10 },
            },
          },
          response: {
            200: {
              type: 'object',
              properties: {
                users: {
                  type: 'array',
                  items: {
                    type: 'object',
                    properties: {
                      userId: { type: 'string' },
                      username: { type: 'string' },
                      name: { type: 'string', nullable: true },
                      avatarUrl: { type: 'string', nullable: true },
                      verified: { type: 'boolean' },
                      followerCount: { type: 'integer' },
                      reason: {
                        type: 'string',
                        enum: ['followed_by_friends', 'similar_interests', 'popular'],
                      },
                      mutualFollowers: { type: 'integer' },
                    },
                  },
                },
              },
            },
          },
        },
      },
      async (request) => {
        const query = usersQuerySchema.parse(request.query ?? {});
        return service.getUserSuggestions(request.user!.userId, query.limit);
      }
    );

    app.get(
      '/recommendations/similar-content',
      {
        schema: {
          description: 'Find semantically similar posts or reels using content embeddings cosine similarity',
          tags: ['Recommendations'],
          security: [{ bearerAuth: [] }],
          querystring: {
            type: 'object',
            required: ['contentType', 'contentId'],
            properties: {
              contentType: { type: 'string', enum: ['post', 'reel'] },
              contentId: { type: 'string' },
              limit: { type: 'integer', minimum: 1, maximum: 50, default: 10 },
            },
          },
          response: {
            200: {
              type: 'object',
              properties: {
                data: {
                  type: 'array',
                  items: {
                    type: 'object',
                    properties: {
                      contentType: { type: 'string', enum: ['post', 'reel'] },
                      content: { type: 'object', additionalProperties: true },
                      similarity: { type: 'number' },
                    },
                  },
                },
              },
            },
          },
        },
      },
      async (request) => {
        const query = similarQuerySchema.parse(request.query ?? {});
        return service.getSimilarContent(
          request.user!.userId,
          query.contentType,
          query.contentId,
          query.limit
        );
      }
    );
  };
}

export const recommendationRoutes = createRecommendationRoutes();
